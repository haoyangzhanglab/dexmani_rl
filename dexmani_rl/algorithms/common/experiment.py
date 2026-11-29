"""Record the BC source, configuration and held-out seeds for an experiment."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from dexmani_rl.envs.dexmani_sim import seed_split
from dexmani_rl.policies.flowmatch.loader import load_flowmatch_policy


def load_experiment(algorithm, args, cfg, checkpoint, weights, saved):
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    policy, policy_cfg, weights = load_flowmatch_policy(checkpoint, args.device, weights)
    if saved is None:
        test, excluded = seed_split(policy_cfg['env_runner']['task_name'])
    else:
        test, excluded = saved['test_seeds'], set(saved['excluded_seeds'])
    revision = None
    if shutil.which('git'):
        revision = subprocess.run(
            ['git', 'describe', '--always', '--dirty', '--abbrev=40'],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
        ).stdout.strip() or None
    metadata = dict(algorithm=algorithm, config=cfg, base_checkpoint=checkpoint, weights=weights,
                    test_seeds=test, excluded_seeds=sorted(excluded), git_revision=revision,
                    torch=str(torch.__version__))
    return policy, policy_cfg, rng, excluded, metadata


def open_output(args, metadata, policy_cfg):
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(metadata, policy_config=policy_cfg, resumed_from=args.resume,
                  command=sys.orig_argv, output=str(args.output.resolve()))
    (args.output / 'config.json').write_text(json.dumps(record, indent=2))
