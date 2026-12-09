#!/usr/bin/env python3
"""Every pair of objectives at every depth, drawn as one picture per measure.

Reads the comparisons ``scripts/compare.py`` wrote with more than two
objectives, one directory per depth holding one file per pair of objectives,
and writes the results: for each way of comparing and each reading, where
every pair sits between random dictionaries (0) and two seeds of one objective
(1), at every depth.

    python scripts/compare_summary.py --comparisons comparisons/main3/pairs \
        --out figures/main3/results

    comparisons/main3/pairs/
        add_4/   case1_case2.json  case1_case3.json  ...
        add_12/  ...

writes

    figures/main3/results/
        encoder_one_to_one.png      one band per pair of objectives, across depths
        ...
        matrices/
            encoder_one_to_one.png  one matrix of objectives per depth
            ...
        positions.txt               every position, as a table
        positions.json              the same, for anything that reads it

A measure is drawn wherever it was measured: the decoder only for the pairs of
objectives that write into the same layer.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stitch.compare import (                                          # noqa: E402
    MEASURES, depth_order, position_rows, short_labels,
)

log = logging.getLogger("compare_summary")


def file_name(key: str) -> str:
    """The image a measure is drawn into: reading, then way of comparing."""
    for measure, reading, method in MEASURES:
        if measure == key:
            return f"{reading}_{method.lower().replace(' ', '_').replace('-', '_')}.png"
    raise KeyError(key)


def read(directory: Path) -> dict[str, dict[str, dict]]:
    """Depth to pair to summary, from a directory of comparisons."""
    out: dict[str, dict[str, dict]] = {}
    for depth in sorted((path for path in Path(directory).iterdir() if path.is_dir()),
                        key=lambda path: depth_order(path.name)):
        pairs = {path.stem: json.loads(path.read_text())["summary"]
                 for path in sorted(depth.glob("*.json"))}
        if pairs:
            out[depth.name] = pairs
    if not out:
        raise SystemExit(f"no comparisons found under {directory}")
    return out


def objective_names(comparisons: dict[str, dict[str, dict]]) -> dict[str, str]:
    """Every objective's full name, as the summaries carry it, to its short one."""
    full: list[str] = []
    for pairs in comparisons.values():
        for summary in pairs.values():
            for key, _, _ in MEASURES:
                chain = summary if key == "decoder" else summary.get(key)
                if isinstance(chain, dict):
                    full.extend(name for name in (chain.get("within") or {})
                                if name not in full)
    return short_labels(full)


def table(rows: list[dict], depths: list[str]) -> str:
    """Every position, by measure, depth and pair."""
    from stitch.plots import measure_title

    lines = []
    for key, _, _ in MEASURES:
        mine = [row for row in rows if row["measure"] == key]
        if not mine:
            continue
        lines.append(f"\n{measure_title(key)}")
        lines.append(f"{'depth':<10}{'pair':<16}{'ceiling of':<14}{'position':>10}"
                     f"{'across':>10}{'ceiling':>10}{'floor':>10}")
        for depth in depths:
            for row in mine:
                if row["depth"] != depth:
                    continue
                floor = "" if row["floor"] is None else f"{row['floor']:.4f}"
                lines.append(f"{depth:<10}{row['pair']:<16}{row['ceiling_of']:<14}"
                             f"{row['position']:>10.3f}{row['across']:>10.4f}"
                             f"{row['ceiling']:>10.4f}{floor:>10}")
    return "\n".join(lines).lstrip("\n") + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparisons", type=Path, required=True,
                        help="one directory per depth, each holding one "
                             "comparison file per pair of objectives")
    parser.add_argument("--out", type=Path, required=True,
                        help="where the results go")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from stitch.plots import measure_title, plot_position_matrices, plot_positions_by_depth

    comparisons = read(args.comparisons)
    depths = list(comparisons)
    names = objective_names(comparisons)
    objectives = sorted(set(names.values()))
    rows = position_rows(comparisons, names)

    args.out.mkdir(parents=True, exist_ok=True)
    for key, _, _ in MEASURES:
        mine = [row for row in rows if row["measure"] == key]
        if not mine:
            continue
        plot_positions_by_depth(mine, depths, args.out / file_name(key),
                                title=measure_title(key))
        plot_position_matrices(mine, objectives, depths,
                               args.out / "matrices" / file_name(key),
                               title=measure_title(key))

    (args.out / "positions.txt").write_text(table(rows, depths))
    (args.out / "positions.json").write_text(json.dumps(rows, indent=2))
    print(f"results for {len(objectives)} objectives at {len(depths)} depths "
          f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())