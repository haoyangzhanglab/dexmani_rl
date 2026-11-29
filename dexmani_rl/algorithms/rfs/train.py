import json
from contextlib import closing

import torch

from dexmani_rl.envs.dexmani_sim import make_flowmatch_env, training_episodes
from dexmani_rl.policies.flowmatch.adapter import FlowMatchAdapter

from ..common.cli import training_inputs, training_parser
from ..common.experiment import load_experiment, open_output
from ..common.torch_checkpoint import capture_rng, restore_rng, save
from .algorithm import RFS


def main():
    parser = training_parser()
    args = parser.parse_args()
    cfg, checkpoint, weights, saved = training_inputs(parser, args, 'rfs')
    if (type(cfg['total_steps']) is not int or cfg['total_steps'] < 1 or
            type(cfg['rollout_steps']) is not int or cfg['rollout_steps'] < 2):
        raise ValueError('Invalid RFS collection settings')
    output = args.output
    policy, policy_cfg, rng, excluded, metadata = load_experiment(
        'rfs', args, cfg, checkpoint, weights, saved)
    with make_flowmatch_env(policy, policy_cfg) as env:
        base = FlowMatchAdapter(policy, policy_cfg, env.env.robot.qlimits)
        agent = RFS(base.state_dim, base.noise_dim, base.action_dim, cfg, base.device)
    steps = chunks = updates = 0
    if saved is not None:
        agent.load_state_dict(saved['model'])
        agent.optimizer.load_state_dict(saved['optimizer'])
        steps, chunks, updates = saved['steps'], saved['chunks'], saved['updates']
        restore_rng(saved, rng, base.device)
        del saved
    open_output(args, metadata, policy_cfg)

    def snapshot():
        return dict(metadata, **capture_rng(rng, base.device), model=agent.state_dict(), optimizer=agent.optimizer.state_dict(),
            steps=steps, chunks=chunks, updates=updates)

    with (output / 'metrics.jsonl').open('x', buffering=1) as log, closing(
            training_episodes(policy, policy_cfg, rng, excluded, log)) as episodes:
        needs_reset = True
        while steps < cfg['total_steps']:
            transitions: list[dict[str, torch.Tensor]] = []
            clip_fractions = []
            while len(transitions) < cfg['rollout_steps'] and steps < cfg['total_steps']:
                if needs_reset:
                    env, seed, obs = next(episodes)
                    context, state = base.encode(obs)
                    episode_steps, episode_reward = 0, 0.
                    needs_reset = False
                with torch.no_grad():
                    joint, log_prob = agent.actor.sample(state)
                    noise, residual = agent.actor.split(joint)
                    value = agent.value(state)
                    requested_rad, targets_rad = base.decode_joint_targets(context, noise, residual)
                    clip_fraction = (requested_rad != targets_rad).float().mean()
                obs, reward, terminated, truncated, info = env.step(targets_rad[0].cpu().numpy())
                next_context, next_state = base.encode(obs)
                with torch.no_grad():
                    next_value = agent.value(next_state)
                transitions.append({'state': state[0], 'joint': joint[0], 'log_prob': log_prob[0],
                                    'value': value[0], 'next_value': next_value[0],
                                    'reward': torch.tensor([reward], device=base.device),
                                    'terminated': torch.tensor([bool(terminated)], device=base.device),
                                    'truncated': torch.tensor([bool(truncated)], device=base.device)})
                clip_fractions.append(clip_fraction)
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
            metrics = agent.update(batch)
            updates += 1
            log.write(json.dumps(dict(steps=steps, chunks=chunks, updates=updates,
                rollout_chunks=len(transitions), action_clip_fraction=torch.stack(clip_fractions).mean().item(),
                **metrics)) + '\n')
            if steps < cfg['total_steps']:
                save(output / 'resume.pt', snapshot())
    save(output / 'last.pt', {**metadata, 'actor': agent.actor.state_dict()})
    save(output / 'resume.pt', snapshot())
    print(output / 'last.pt')


if __name__ == '__main__':
    main()
