from copy import deepcopy
from functools import partial

from dexmani_rl.evaluation.metrics import compare, evaluation_report
from dexmani_rl.evaluation.rollout import bc_action, paired_rollouts
from dexmani_rl.policies.flowmatch.loader import load_flowmatch_policy

from ..common.cli import evaluation_inputs, evaluation_seeds, write_evaluation
from .algorithm import BORAActor


def sample_action(actor, base, obs, generator, *, stage):
    window = actor.normalized_actions(obs, generator=generator, stage=stage)
    return base.bounded_physical(window), {}


def main():
    args, checkpoint, weights, saved = evaluation_inputs('bora')
    policy, cfg, weights = load_flowmatch_policy(checkpoint, args.device, weights)
    seeds = evaluation_seeds(saved, cfg, args.episodes)
    policies = {'baseline': bc_action}
    if saved is not None:
        bora = BORAActor(deepcopy(policy), cfg, saved['config'])
        bora.load_state_dict(saved['actor'])
        bora.eval()
        round_number = int(bora.round_number)
        if round_number:
            policies['offline'] = partial(sample_action, bora, stage=0)
        policies['steered'] = partial(sample_action, bora, stage=round_number)
    results = paired_rollouts(policy, cfg, seeds, policies)
    report = evaluation_report(results, seeds)
    if saved is not None:
        report['round'] = round_number
        if round_number:
            report['comparison_offline_vs_bc'] = compare(results['baseline'], results['offline'])
            report['comparison_vs_offline'] = compare(results['offline'], results['steered'])
    write_evaluation(args, checkpoint, weights, saved, report)


if __name__ == '__main__':
    main()
