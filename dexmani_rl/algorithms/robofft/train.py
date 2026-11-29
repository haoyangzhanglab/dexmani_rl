"""RoboFFT-F online finetuning; one iteration collects and updates one rollout."""
import json
from contextlib import closing

import numpy as np
import torch

from dexmani_rl.envs.dexmani_sim import make_flowmatch_env, training_episodes
from dexmani_rl.policies.flowmatch.adapter import FlowMatchAdapter

from ..common.cli import training_inputs, training_parser
from ..common.experiment import load_experiment, open_output
from ..common.torch_checkpoint import capture_rng, restore_rng, save
from .algorithm import RoboFFT, RoboFFTActor


def main():
    parser = training_parser()
    args = parser.parse_args()
    cfg, checkpoint, weights, saved = training_inputs(parser, args, 'robofft')
    if type(cfg['rollout_steps']) is not int or cfg['rollout_steps'] < 2:
        raise ValueError('rollout_steps must be at least two')

    output = args.output
    policy, policy_cfg, rng, excluded, metadata = load_experiment(
        'robofft', args, cfg, checkpoint, weights, saved)
    with make_flowmatch_env(policy, policy_cfg) as env:
        base = FlowMatchAdapter(policy, policy_cfg, env.env.robot.qlimits)
    actor = RoboFFTActor.from_policy(policy, policy_cfg, cfg)
    agent = RoboFFT(base.state_dim, actor, cfg, base.device)
    iteration = steps = chunks = actor_updates = 0
    if saved is not None:
        agent.load_state_dict(saved['model'])
        for name, optimizer in agent.optimizers.items():
            optimizer.load_state_dict(saved['optimizers'][name])
        agent.actor_scheduler.load_state_dict(saved['schedulers']['actor'])
        agent.reward_scaler.load_state_dict(saved['reward_scaler'])
        iteration, steps, chunks, actor_updates = (
            saved[k] for k in ('iteration', 'steps', 'chunks', 'actor_updates'))
        restore_rng(saved, rng, base.device)
        del saved
    open_output(args, metadata, policy_cfg)

    def snapshot():
        return dict(metadata, **capture_rng(rng, base.device), model=agent.state_dict(),
                    optimizers={k: v.state_dict() for k, v in agent.optimizers.items()},
                    schedulers={'actor': agent.actor_scheduler.state_dict()},
                    reward_scaler=agent.reward_scaler.state_dict(), iteration=iteration,
                    steps=steps, chunks=chunks, actor_updates=actor_updates)

    with (output / 'metrics.jsonl').open('x', buffering=1) as log, closing(
            training_episodes(policy, policy_cfg, rng, excluded, log)) as episodes:
        needs_reset = True
        while iteration < cfg['iterations']:
            transitions: list[dict[str, torch.Tensor]] = []
            normalized_clips, physical_clips = [], []
            while len(transitions) < cfg['rollout_steps']:
                first = needs_reset
                if needs_reset:
                    env, seed, obs = next(episodes)
                    context, state = base.encode(obs)
                    episode_steps, episode_reward = 0, 0.
                    needs_reset = False
                with torch.no_grad():
                    action, normalized_clip = agent.actor.sample(context)
                    eps, t = agent.actor.draw_matching(action)
                    old_log_prob = agent.actor.log_prob(context, action, eps, t)
                    value = agent.value(state)
                    physical, physical_clip = base.physical_execution_window(action)
                obs, reward, terminated, truncated, info = env.step(physical[0].cpu().numpy())
                next_context, next_state = base.encode(obs)
                with torch.no_grad():
                    next_value = agent.value(next_state)
                row = {'context': context[0], 'state': state[0], 'action': action[0], 'eps': eps[0],
                       't': t[0], 'old_log_prob': old_log_prob[0], 'value': value[0], 'next_value': next_value[0]}
                row = {key: value.detach().cpu() for key, value in row.items()}
                row.update(reward=torch.tensor([reward]), terminated=torch.tensor([bool(terminated)]),
                           truncated=torch.tensor([bool(truncated)]), first=torch.tensor([first]))
                transitions.append(row)
                normalized_clips.append(float(normalized_clip))
                physical_clips.append(float(physical_clip))
                steps += info['steps']
                chunks += 1
                episode_steps += info['steps']
                episode_reward += reward
                context, state = next_context, next_state
                needs_reset = terminated or truncated
                if needs_reset:
                    log.write(json.dumps({'episode_seed': seed, 'success': bool(info['success']),
                                          'episode_steps': episode_steps, 'episode_reward': episode_reward, 'steps': steps}) + '\n')
            batch = {key: torch.stack([row[key] for row in transitions]) for key in transitions[0]}
            metrics = agent.update(batch, iteration)
            actor_updates += int(metrics['actor_steps'])
            log.write(json.dumps(dict(iteration=iteration, steps=steps, chunks=chunks, updates=iteration + 1,
                rollout_chunks=len(transitions), normalized_clip_fraction=float(np.mean(normalized_clips)),
                physical_clip_fraction=float(np.mean(physical_clips)), **metrics)) + '\n')
            del batch, transitions
            agent.finish_iteration(iteration)
            iteration += 1
            if iteration < cfg['iterations']:
                save(output / 'resume.pt', snapshot())

    save(output / 'last.pt', {**metadata, 'actor': agent.actor.state_dict(),
                             'iteration': iteration - 1, 'actor_updates': actor_updates})
    save(output / 'resume.pt', snapshot())
    print(output / 'last.pt')


if __name__ == '__main__':
    main()
