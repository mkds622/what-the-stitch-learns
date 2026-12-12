#!/usr/bin/env python3
"""Add the linear connector's reading to case 3 and case 4 runs that already finished.

For every run in a grid, ``linear_top1``, ``linear_ratio`` (the run's held-out
top-1 over the connector's) and ``gate_reconstructs`` are added, and
``gate_passed`` is taken again over every gate. Both the grid file and each
run's ``summary.json`` are updated. Nothing is retrained or remeasured.

Takes the ``--config`` and ``--set`` the grid was run with, which name the
connector its runs are judged against. The connector has to be trained first,
with ``scripts/train_baseline.py`` and the same arguments.

    python scripts/backfill_linear_gate.py --config configs/case3_main.yaml \\
        --set 'activations.layers=["A@add_12", "B@add_12"]' --set train.lr=5e-4 \\
        --results grids/main4_case3_add_12.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.linear import linear_metrics, load, run_dir            # noqa: E402
from stitch.config import load_config                                 # noqa: E402

log = logging.getLogger("backfill")


def with_linear_gate(record: dict, connector: dict, fit_fraction: float) -> dict:
    """The record with the connector's reading and the gates taken again."""
    reading = linear_metrics(record["substituted_top1"], connector)
    reading["gate_reconstructs"] = float(reading["linear_ratio"] >= fit_fraction)

    updated = {**record, **reading}
    gates = [key for key in updated if key.startswith("gate_") and key != "gate_passed"]
    updated["gate_passed"] = float(all(updated[key] for key in gates))
    return updated


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override one setting, repeatable")
    parser.add_argument("--results", type=Path, required=True, help="the grid file")
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config, args.overrides)
    folder = run_dir(cfg)
    connector = load(folder)
    if connector is None:
        raise SystemExit(f"no linear connector at {folder}; train it first with "
                         f"scripts/train_baseline.py and the same --config and --set")

    records = json.loads(args.results.read_text())
    updated_count = 0
    for index, record in enumerate(records):
        if "error" in record or "substituted_top1" not in record:
            log.warning("%s: record %d has no result, skipping",
                        args.results.name, index)
            continue

        updated = with_linear_gate(record, connector, cfg.eval.fit_fraction)
        records[index] = updated
        updated_count += 1

        summary_path = args.run_root / record["run_name"] / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            summary.update({key: updated[key] for key in
                            ("linear_top1", "linear_ratio", "gate_reconstructs", "gate_passed")})
            summary_path.write_text(json.dumps(summary, indent=2))
        else:
            log.warning("%s has no summary.json, only the grid is updated", record["run_name"])

        log.info("%s: top-1 %.4f over %.4f, ratio %.3f, reconstructs %s, passed %s",
                 record["run_name"], record["substituted_top1"], updated["linear_top1"],
                 updated["linear_ratio"], bool(updated["gate_reconstructs"]),
                 bool(updated["gate_passed"]))

    args.results.write_text(json.dumps(records, indent=2))
    print(f"\n{updated_count} of {len(records)} runs updated in {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())