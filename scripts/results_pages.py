#!/usr/bin/env python3
"""Write browsable results pages from a list of figure folders.

The list is a YAML file naming the runs of each case and the comparisons to
show; every name and tag in it is what the pages display. Images are linked,
not copied, so the pages stay in step with the figures they point at; run it
again after the figures or the list change. Before writing, it asks whether to
delete everything already under ``out``, so pages for entries removed from the
list do not linger; answering no leaves them and writes nothing.

    python scripts/results_pages.py --spec configs/results_pages.yaml

The file::

    title: All four cases
    out: docs/results

    runs:                           # per case, one entry per folder of
      case1:                        # by-depth figures
        - name: main
          folder: figures/main3/case1

    comparisons:                    # one entry per pair of cases
      - cases: [case1, case3]
        tags: [main, main4]
        folder: figures/main4/comparison_pairs
        pair: case1-main_case3-main4

    summaries:                      # figures across pairs and layers
      - name: every pair across layers
        folder: figures/main4/results

writes

    docs/results/
        index.md                            runs, comparisons and summaries
        run_results/case1-main.md           one page per run entry
        comparisons/case1-main_case3-main4/
            index.md                        the layers of one comparison
            add_4.md                        every figure at one layer
            ...
        summaries/every-pair-across-layers.md

``folder`` under ``comparisons`` holds one directory per layer, each holding
the ``pair`` directory written by ``scripts/compare.py --figures``. ``runs``,
``comparisons`` and ``summaries`` are each optional.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

#: Ways of comparing, in the order they are shown, with their headings.
METHODS = {
    "one_to_one": "One-to-one pairing",
    "best_match": "Best match",
    "soft_matching": "Soft matching",
    "linear_cka": "Linear CKA",
}

#: Readings, in the order they are shown, with their headings.
READINGS = {
    "encoder": "Encoder direction",
    "decoder": "Decoder direction",
    "firing": "Firing pattern",
    "firing_along_encoder_pairing": "Firing, along the encoder pairing",
}

#: Figures within a reading, in the order they are shown, with a caption each.
FIGURES = {
    "summary": "Nearest-match similarity for random dictionaries, two seeds of "
               "one case, and the two cases, with where the comparison sits "
               "between them.",
    "position": "Where the comparison sits between random dictionaries (0) and "
                "two seeds of one case (1).",
    "distributions": "The three similarity distributions, one per panel.",
    "shares": "Share of features matched, partly matched and unmatched.",
    "pairs": "Every pair of runs, by kind, with each kind's mean.",
    "frequency_bands": "Matched similarity split by how often a feature fires.",
    "pairing": "Which feature was paired with which, each dictionary ordered by "
               "how often its features fire.",
    "matrix": "Every drawn feature against every drawn feature, with the "
              "pairing on the diagonal.",
    "dictionary_sampled": "One square per feature, shaded by how well it "
                          "matched, from an even sample of the dictionary.",
    "dictionary_full": "Every feature of the dictionary, shaded by how well it "
                       "matched.",
}


def depth_key(name: str) -> tuple[int, str]:
    """Sort ``add_4`` before ``add_12``."""
    match = re.search(r"(\d+)$", name)
    return (int(match.group(1)) if match else 0, name)


def case_title(case: str) -> str:
    """``case3`` as ``Case 3``."""
    match = re.fullmatch(r"case(\d+)", case)
    return f"Case {match.group(1)}" if match else case


def slug(text: str) -> str:
    """A file name from a display name."""
    return re.sub(r"[^a-z0-9_]+", "-", text.lower()).strip("-")


def link(page: Path, target: Path) -> str:
    """``target`` relative to the directory ``page`` sits in, with forward slashes."""
    return Path(os.path.relpath(target, page.parent)).as_posix()


def image(page: Path, path: Path, title: str, caption: str | None = None,
          heading: bool = True) -> list[str]:
    """One figure: a heading, the image, and a caption when there is one."""
    lines = [f"**{title}**", ""] if heading else []
    lines += [f"![{title}]({link(page, path)})", ""]
    if caption:
        lines += [caption, ""]
    return lines


def fold(summary: str, body: list[str]) -> list[str]:
    """A collapsible section, closed by default."""
    return [f"<details><summary>{summary}</summary>", "", *body, "</details>", ""]


def write(page: Path, lines: list[str]) -> None:
    """Write a page, creating its directory."""
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("\n".join(lines))


def ordered(directory: Path, order: dict[str, str]) -> list[Path]:
    """Subdirectories in the given order, then any others by name."""
    present = {path.name: path for path in directory.iterdir() if path.is_dir()}
    known = [present[name] for name in order if name in present]
    rest = sorted(path for name, path in present.items() if name not in order)
    return known + rest


def reading_body(page: Path, directory: Path) -> list[str]:
    """Every figure in one reading's directory, in the order of ``FIGURES``."""
    images = {path.stem: path for path in directory.glob("*.png")}
    body: list[str] = []
    for stem, caption in FIGURES.items():
        if stem in images:
            body += image(page, images[stem], stem.replace("_", " ").capitalize(), caption)
    for stem in sorted(set(images) - set(FIGURES)):
        body += image(page, images[stem], stem.replace("_", " ").capitalize())
    return body


# ----------------------------------------------------------------------
# runs
# ----------------------------------------------------------------------

def run_page(page: Path, folder: Path, title: str, index: Path) -> None:
    """Every by-depth figure in one run folder, and its tables."""
    lines = [f"# {title}", "", f"[Back to all results]({link(page, index)})", ""]
    for path in sorted(folder.glob("*.png")):
        name = path.stem.removeprefix("by_depth_")
        lines += fold(f"<code>{name}</code>", image(page, path, name, heading=False))
    tables = sorted(folder.glob("*.txt"))
    if tables:
        lines += ["## Tables", ""]
        lines += [f"- [{path.name}]({link(page, path)})" for path in tables] + [""]
    write(page, lines)


def runs_section(spec: dict, out: Path, index: Path) -> list[str]:
    """One line per case, linking each of its run entries."""
    lines = ["## Runs", ""]
    for case, entries in spec.items():
        items = []
        for entry in entries:
            folder = Path(entry["folder"])
            if not folder.is_dir():
                print(f"skipping {folder}, not found", file=sys.stderr)
                continue
            title = f"{case_title(case)} ({entry['name']})"
            page = out / "run_results" / f"{case}-{slug(entry['name'])}.md"
            run_page(page, folder, title, index)
            items.append(f"[{entry['name']}]({link(index, page)})")
        if items:
            lines.append(f"- **{case_title(case)}**: " + ", ".join(items))
    return lines + [""]


# ----------------------------------------------------------------------
# comparisons
# ----------------------------------------------------------------------

def comparison_title(entry: dict) -> str:
    """``Case 1 (main) and case 3 (main4)``."""
    (a, b), (ta, tb) = entry["cases"], entry["tags"]
    return f"{case_title(a)} ({ta}) and {case_title(b).lower()} ({tb})"


def layer_page(page: Path, directory: Path, title: str, layer: str,
               back: Path) -> None:
    """Every figure for one pair at one layer, folded by method, then reading."""
    lines = [f"# {title}, `{layer}`", "", f"[Back to the layers]({link(page, back)})", ""]
    for method in ordered(directory, METHODS):
        readings = []
        for reading in ordered(method, READINGS):
            body = reading_body(page, reading)
            if body:
                readings += fold(READINGS.get(reading.name, reading.name), body)
        if readings:
            lines += [f"## {METHODS.get(method.name, method.name)}", "", *readings]
    write(page, lines)


def comparisons_section(spec: list, out: Path, index: Path) -> list[str]:
    """One line per comparison, linking a page that lists its layers."""
    lines = ["## Comparisons", ""]
    for entry in spec:
        root = Path(entry["folder"])
        if not root.is_dir():
            print(f"skipping {root}, not found", file=sys.stderr)
            continue
        title = comparison_title(entry)
        (a, b), (ta, tb) = entry["cases"], entry["tags"]
        base = out / "comparisons" / f"{a}-{slug(ta)}_{b}-{slug(tb)}"
        page = base / "index.md"
        layers = sorted((path for path in root.iterdir()
                         if (path / entry["pair"]).is_dir()),
                        key=lambda path: depth_key(path.name))
        body = [f"# {title}", "", f"[Back to all results]({link(page, index)})", ""]
        for layer in layers:
            target = base / f"{layer.name}.md"
            layer_page(target, layer / entry["pair"], title, layer.name, page)
            body.append(f"- [`{layer.name}`]({link(page, target)})")
        write(page, body + [""])
        lines.append(f"- [{title}]({link(index, page)})")
    return lines + [""]


# ----------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------

def summary_title(stem: str) -> str:
    """``encoder_one_to_one`` as ``Encoder direction, one-to-one pairing``."""
    for reading, reading_name in sorted(READINGS.items(), key=lambda item: -len(item[0])):
        if stem.startswith(reading + "_"):
            method = stem[len(reading) + 1:]
            method_name = METHODS.get(method, method.replace("_", " "))
            return f"{reading_name}, {method_name[0].lower() + method_name[1:]}"
    return stem.replace("_", " ")


def summary_order(path: Path) -> tuple[int, int, str]:
    """Readings, then ways of comparing, in the orders of ``READINGS`` and ``METHODS``."""
    for r, reading in sorted(enumerate(READINGS), key=lambda item: -len(item[1])):
        if path.stem.startswith(reading + "_"):
            method = path.stem[len(reading) + 1:]
            m = list(METHODS).index(method) if method in METHODS else len(METHODS)
            return (r, m, path.stem)
    return (len(READINGS), 0, path.stem)


def summary_page(page: Path, folder: Path, title: str, index: Path) -> None:
    """Every pair across layers, one figure per reading and way of comparing."""
    lines = [f"# {title}", "", f"[Back to all results]({link(page, index)})", "",
             "Where each pair of cases sits between random dictionaries (0) and "
             "two seeds of one case (1), at every layer.", ""]
    for path in sorted(folder.glob("*.png"), key=summary_order):
        name = summary_title(path.stem)
        lines += fold(name, image(page, path, name, heading=False))
    matrices = folder / "matrices"
    if matrices.is_dir():
        body: list[str] = []
        for path in sorted(matrices.glob("*.png"), key=summary_order):
            body += image(page, path, summary_title(path.stem))
        if body:
            lines += ["## As matrices of cases, one per layer", "",
                      *fold("All matrices", body)]
    write(page, lines)


def summaries_section(spec: list, out: Path, index: Path) -> list[str]:
    """One line per summary folder, linking its page."""
    lines = ["## Summaries", ""]
    for entry in spec:
        folder = Path(entry["folder"])
        if not folder.is_dir():
            print(f"skipping {folder}, not found", file=sys.stderr)
            continue
        title = entry["name"][0].upper() + entry["name"][1:]
        page = out / "summaries" / f"{slug(entry['name'])}.md"
        summary_page(page, folder, title, index)
        lines.append(f"- [{title}]({link(index, page)})")
    return lines + [""]


def clear(out: Path) -> bool:
    """Ask, then delete everything under ``out``. False if the answer is no."""
    if not out.exists():
        return True
    resolved, cwd = out.resolve(), Path.cwd().resolve()
    if resolved == cwd or resolved in cwd.parents:
        sys.exit(f"refusing to delete {out}: it holds the working directory")
    files = [path for path in out.rglob("*") if path.is_file()]
    answer = input(f"Delete {out} and the {len(files)} files under it? [y/N] ")
    if answer.strip().lower() not in ("y", "yes"):
        return False
    shutil.rmtree(out)
    print(f"deleted {out}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", type=Path, required=True,
                        help="YAML file listing the runs, comparisons and summaries")
    args = parser.parse_args(argv)

    spec = yaml.safe_load(args.spec.read_text()) or {}
    out = Path(spec.get("out", "docs/results"))
    index = out / "index.md"
    if not clear(out):
        print("nothing written")
        return 1

    lines = ["# Results", ""]
    if spec.get("title"):
        lines += [spec["title"], ""]
    if spec.get("runs"):
        lines += runs_section(spec["runs"], out, index)
    if spec.get("comparisons"):
        lines += comparisons_section(spec["comparisons"], out, index)
    if spec.get("summaries"):
        lines += summaries_section(spec["summaries"], out, index)

    write(index, lines)
    print(f"wrote {index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())