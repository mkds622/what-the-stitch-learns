#!/usr/bin/env python3
"""Train the linear connector for case 3 and case 4 configurations.

Takes the same ``--config`` and ``--set`` as ``scripts/grid.py``, so the
overrides a grid was run with give the connector its runs are judged against.
A connector already stored for these settings is reported and left as it is.
Runs of case 3 and case 4 train their connector themselves when it is missing;
this trains it without training a coder.

Several configurations given together, with the same overrides, are trained in
one execution, so cases 3 and 4 at one depth share one image cache.

    python scripts/train_baseline.py \\
        --config configs/case3_main.yaml configs/case4_main.yaml \\
        --set 'activations.layers=["A@add_12", "B@add_12"]' --set train.lr=5e-4
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch                                                          # noqa: E402

from baselines.linear import connector_for, run_dir                   # noqa: E402
from stitch.activations import execution_cache_scope                  # noqa: E402
from stitch.config import load_config                                 # noqa: E402
from stitch.run import prepare_through_b                              # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override one setting, repeatable")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    configs = [load_config(path, args.overrides) for path in args.config]
    for cfg in configs:
        if cfg.objective not in ("case3", "case4"):
            raise SystemExit(f"a linear connector belongs to case 3 or case 4, "
                             f"not {cfg.objective}")
        if not torch.cuda.is_available() and cfg.train.device.startswith("cuda"):
            raise SystemExit("train.device asks for cuda, which is not available here")

    results = []
    with execution_cache_scope() as scope:
        for cfg in configs:
            folder = run_dir(cfg)
            print(f"linear connector for {cfg.objective}, {cfg.activations.layers}: {folder}")
            parts = prepare_through_b(cfg)
            dataset, per_image, step_inputs = parts.training_data(scope)
            results.append((cfg, connector_for(parts, dataset, per_image, step_inputs)))

    for cfg, summary in results:
        print(f"{cfg.objective} {cfg.activations.layers}: top-1 {summary['linear_top1']:.4f}, "
              f"task loss {summary['linear_task_loss']:.5f}, best at "
              f"{summary['best_tokens']:,} tokens of {summary['tokens']:,} trained")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())