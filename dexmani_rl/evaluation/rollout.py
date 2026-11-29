"""Paired FlowMatch evaluation in independent simulation scenes."""

import torch

from dexmani_rl.envs.dexmani_sim import make_flowmatch_env
from dexmani_rl.policies.flowmatch.adapter import FlowMatchAdapter


def bc_action(base, obs, generator):
    return base.predict(obs, generator=generator), {}


@torch.no_grad()
def paired_rollouts(policy, cfg, seeds, candidates):
    results: dict[str, list[dict[str, float | int | bool]]] = {name: [] for name in candidates}
    for seed in seeds:
        for name, sample_action in candidates.items():
            # PhysX retains scene history across resets.
            with make_flowmatch_env(policy, cfg) as env:
                base = FlowMatchAdapter(policy, cfg, env.env.robot.qlimits)
                obs = env.reset(seed)
                generator = torch.Generator(device=base.device).manual_seed(seed)
                reward_sum = 0.
                steps = chunks = 0
                totals: dict[str, float] = {}
                while True:
                    actions, diagnostics = sample_action(base, obs, generator)
                    obs, reward, terminated, truncated, info = env.step(actions[0].cpu().numpy())
                    steps += info['steps']
                    chunks += 1
                    reward_sum += reward
                    for key, value in diagnostics.items():
                        totals[key] = totals.get(key, 0.) + float(value)
                    if terminated or truncated:
                        episode = dict(seed=seed, success=bool(info['success']), steps=steps, reward=reward_sum)
                        episode.update({key: value / chunks for key, value in totals.items()})
                        results[name].append(episode)
                        break
    return results
