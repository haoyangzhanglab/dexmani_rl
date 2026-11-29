from functools import partial

from dexmani_rl.evaluation.metrics import evaluation_report
from dexmani_rl.evaluation.rollout import bc_action, paired_rollouts
from dexmani_rl.policies.flowmatch.loader import load_flowmatch_policy
from dexmani_rl.policies.flowmatch.adapter import policy_dimensions

from ..common.cli import evaluation_inputs, evaluation_seeds, write_evaluation
from .algorithm import Actor


def sample_action(actor, base, obs, generator):
    context, state = base.encode(obs)
    noise, residual = actor.split(actor.sample(state, generator)[0])
    _, targets_rad = base.decode_joint_targets(context, noise, residual)
    return targets_rad, {}


def main():
    args, checkpoint, weights, saved = evaluation_inputs('rfs')
    policy, cfg, weights = load_flowmatch_policy(checkpoint, args.device, weights)
    seeds = evaluation_seeds(saved, cfg, args.episodes)
    policies = {'baseline': bc_action}
    if saved is not None:
        actor_cfg = saved['config']
        state_dim, noise_dim, action_dim = policy_dimensions(policy)
        actor = Actor(state_dim, noise_dim, action_dim,
                      actor_cfg['hidden_dims'], actor_cfg['residual_scale'])
        actor.to(args.device)
        actor.load_state_dict(saved['actor'])
        actor.eval()
        policies['steered'] = partial(sample_action, actor)
    results = paired_rollouts(policy, cfg, seeds, policies)
    report = evaluation_report(results, seeds)
    write_evaluation(args, checkpoint, weights, saved, report)


if __name__ == '__main__':
    main()
