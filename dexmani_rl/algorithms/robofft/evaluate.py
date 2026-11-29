from copy import deepcopy
from functools import partial

from dexmani_rl.evaluation.metrics import compare, evaluation_report
from dexmani_rl.evaluation.rollout import bc_action, paired_rollouts
from dexmani_rl.policies.flowmatch.loader import load_flowmatch_policy

from ..common.cli import evaluation_inputs, evaluation_seeds, write_evaluation
from .algorithm import RoboFFTActor


def sample_action(actor, base, obs, generator):
    context, _ = base.encode(obs)
    sample, fraction = actor.sample(context, generator, eval_mode=True)
    physical, physical_fraction = base.physical_execution_window(sample)
    return physical, dict(normalized_clip_fraction=fraction, physical_clip_fraction=physical_fraction)


def main():
    args, checkpoint, weights, saved = evaluation_inputs('robofft')
    policy, cfg, weights = load_flowmatch_policy(checkpoint, args.device, weights)
    seeds = evaluation_seeds(saved, cfg, args.episodes)
    policies = {'baseline': bc_action}
    if saved is not None:
        actor_cfg = saved['config']
        actor = RoboFFTActor.from_policy(policy, cfg, actor_cfg)
        policies['sampler_baseline'] = partial(sample_action, deepcopy(actor))
        actor.load_state_dict(saved['actor'])
        actor.eval()
        policies['steered'] = partial(sample_action, actor)
    results = paired_rollouts(policy, cfg, seeds, policies)
    report = evaluation_report(results, seeds)
    if saved is not None:
        report['comparison_vs_sampler'] = compare(results['sampler_baseline'], results['steered'])
        report.update(iteration=saved['iteration'], actor_updates=saved['actor_updates'])
    write_evaluation(args, checkpoint, weights, saved, report)


if __name__ == '__main__':
    main()
