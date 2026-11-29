import json
from contextlib import closing

import torch

from dexmani_rl.envs.dexmani_sim import make_flowmatch_env, training_episodes
from dexmani_rl.policies.flowmatch.adapter import FlowMatchAdapter

from ..common.cli import training_inputs, training_parser
from ..common.experiment import load_experiment, open_output
from ..common.torch_checkpoint import capture_rng, restore_rng, save
from .algorithm import DSRL
from .replay import Replay


def main():
    parser = training_parser()
    args = parser.parse_args()
    cfg, checkpoint, weights, saved = training_inputs(parser, args, 'dsrl')
    counts = ('total_steps', 'replay_capacity', 'decode_batch')
    if (any(type(cfg[key]) is not int or cfg[key] <= 0 for key in counts)
            or type(cfg['warmup_steps']) is not int
            or not 0 <= cfg['warmup_steps'] <= cfg['total_steps']):
        raise ValueError('Invalid DSRL collection settings')
    output = args.output
    policy, policy_cfg, rng, excluded, metadata = load_experiment(
        'dsrl', args, cfg, checkpoint, weights, saved)
    replay = Replay(cfg['replay_capacity'])
    steps = chunks = 0
    with make_flowmatch_env(policy, policy_cfg) as env:
        base = FlowMatchAdapter(policy, policy_cfg, env.env.robot.qlimits, cfg['decode_batch'])
        agent = DSRL(base, cfg)
    if saved is not None:
        agent.load_state_dict(saved['model'])
        for name, optimizer in agent.optimizers.items():
            optimizer.load_state_dict(saved['optimizers'][name])
        replay.load_state_dict(saved['replay'])
        steps, chunks = saved['steps'], saved['chunks']
        restore_rng(saved, rng, base.device)
        del saved
    open_output(args, metadata, policy_cfg)

    def snapshot():
        return dict(metadata, **capture_rng(rng, base.device), model=agent.state_dict(),
            optimizers={name: optimizer.state_dict() for name, optimizer in agent.optimizers.items()}, replay=replay.state_dict(),
            steps=steps, chunks=chunks)

    with (output / 'metrics.jsonl').open('x', buffering=1) as log, closing(
            training_episodes(policy, policy_cfg, rng, excluded, log)) as episodes:
        episode_count = 0
        while steps < cfg['total_steps']:
            env, seed, obs = next(episodes)
            context, state = base.encode(obs)
            while steps < cfg['total_steps']:
                with torch.no_grad():
                    w = (torch.randn(1, base.noise_dim, device=base.device) if steps < cfg['warmup_steps']
                         else agent.actor.sample(state)[0] * cfg['noise_magnitude'])
                    _, targets_rad = base.decode_joint_targets(context, w)
                    critic_action = agent.critic_action(targets_rad)
                obs, reward, done, truncated, info = env.step(targets_rad[0].cpu().numpy())
                next_context, next_state = base.encode(obs)
                replay.add(context=context[0], state=state[0], action=critic_action[0],
                    next_context=next_context[0], next_state=next_state[0], reward=[reward],
                    terminated=[float(done)])
                steps += info['steps']
                chunks += 1
                metrics = {}
                if steps >= cfg['warmup_steps']:
                    metrics = agent.update(replay)
                log.write(json.dumps(dict(steps=steps, chunks=chunks, seed=seed, reward=reward, **metrics)) + '\n')
                context, state = next_context, next_state
                if done or truncated:
                    break
            episode_count += 1
            if episode_count % 25 == 0 and steps < cfg['total_steps']:
                save(output / 'resume.pt', snapshot())
    save(output / 'last.pt', {**metadata, 'actor': agent.actor.state_dict()})
    save(output / 'resume.pt', snapshot())
    print(output / 'last.pt')


if __name__ == '__main__':
    main()
