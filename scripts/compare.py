#!/usr/bin/env python3
"""Compare what a set of trained dictionaries learned.

Every pair of the runs given is compared, so a set of seed repeats of one
objective gives the ceiling, a set spanning two objectives gives the
comparison, and a set containing both gives all three numbers at once.

    # the ceiling, from the seed repeats of one grid
    python scripts/compare.py --from-grid grids/noise_control_200M_c5e-3_x16.json \
        --out comparisons/control_seeds.json

    # the comparison, one depth, both objectives, every seed
    python scripts/compare.py --from-grid grids/main_case1_add_12.json \
                                          grids/main_case2_add_12.json \
        --out comparisons/main_add_12.json --figure figures/comparison_add_12.png

    # the same, with the whole set of figures rather than the one
    python scripts/compare.py --from-grid grids/main_case1_add_12.json \
                                          grids/main_case2_add_12.json \
        --out comparisons/main_add_12.json --reading encoder \
        --figures figures/add_12 --title "block 12"

    # also comparing what the features respond to, not only what they look for
    python scripts/compare.py --from-grid grids/main_case1_add_12.json \
                                          grids/main_case2_add_12.json \
        --out comparisons/main_add_12.json --reading encoder \
        --firing --config configs/case1_main.yaml --device cuda

Soft matching is measured alongside the other readings unless --no-soft is
given: the soft matching score of Khosla and Williams (2024), an exact linear
program over the whole matrix, on the decoder, the encoder and, with --firing,
the firing. It gets its own floor, ceilings and across number.

With --firing, linear CKA between the two coders' codes is measured in the same
pass unless --no-cka is given, with the library's estimator after Song et al.
(2007), its floor from the same shuffled token order the firing floor uses.

--figures draws every figure into one directory per way of comparing, each
holding one directory per reading it applies to:

    best_match/     <reading>/  firing/
    one_to_one/     <reading>/  firing/  firing_along_encoder_pairing/
    soft_matching/  <reading>/  firing/
    linear_cka/     firing/

where <reading> is the weight reading --reading names; the firing directories
appear with --firing.

Four of the one-to-one figures draw individual features, which for the weights
means reading them back out of the checkpoints of one pair of runs of each
kind. Nothing about them is written to the comparison file, so those can only
be drawn while the checkpoints are still there. Everything else is drawn from
the comparison file and keeps working after the runs are archived.

--firing is a different kind of cost. Everything else here reads weights off
disk; that one runs both coders over real tokens, so it needs the backbone, the
dataset, and a GPU to be reasonable. It is what answers whether two coders
respond to the same inputs, which no reading of the weights can, because under
TopK a feature's direction does not decide whether it fires.

A run directory name carries the objective, the tag, the expansion, the
sparsity mode, the seed and a hash, but not the coefficient, the budget or the
depth. So a pattern over names cannot separate one grid's runs from another's,
and --from-grid is the reliable form. --runs remains for the cases where a
pattern genuinely is unambiguous.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stitch.compare import (                                          # noqa: E402
    by_kind, compare_firing, compare_runs, detail, from_grids, group_of,
    load_dictionary, pair_values, random_baseline, representatives,
    same_configuration, shares, source_layer, summarise, write_comparison,
)

log = logging.getLogger("compare")

#: What each figure is called inside the directory it is drawn into.
FIGURES = {
    "dictionary_sampled": "dictionary_sampled.png",
    "dictionary_full": "dictionary_full.png",
    "pairing": "pairing.png",
    "matrix": "matrix.png",
    "distributions": "distributions.png",
    "shares": "shares.png",
    "position": "position.png",
    "summary": "summary.png",
    "bands": "frequency_bands.png",
    "pairs": "pairs.png",
}

#: The directories ``--figures`` is organised into, one per way of comparing,
#: each holding one directory per reading it applies to.
MECHANISMS = {
    "best": "best_match",
    "assigned": "one_to_one",
    "soft": "soft_matching",
    "cka": "linear_cka",
}

#: Where the firing read along the encoder's one-to-one pairing goes, inside
#: the one-to-one directory, since that is the pairing it is read along.
ALONG = "firing_along_encoder_pairing"


def expand(patterns: list[str]) -> list[Path]:
    """Every run directory the patterns name, deduplicated and sorted."""
    found: list[Path] = []
    for pattern in patterns:
        found.extend(Path(path) for path in glob.glob(pattern))

    directories = sorted({path for path in found if path.is_dir()})
    if not directories:
        raise SystemExit(f"no run directories matched {patterns}")
    return directories


def _assigned(baseline: dict | None) -> dict | None:
    """The random floor under its one-to-one names, read as ``summarise`` wants it.

    ``summarise`` looks for ``mean`` and ``histogram`` whatever reading it is
    summarising, so the one-to-one floor is handed over under those names
    rather than its own.
    """
    if baseline is None or "assigned_mean" not in baseline:
        return None
    out = {"mean": baseline["assigned_mean"]}
    if "assigned_histogram" in baseline:
        out["histogram"] = baseline["assigned_histogram"]
    return out


def _soft(baseline: dict | None) -> dict | None:
    """The random floor under its soft matching names, read as ``summarise`` wants it."""
    if baseline is None or "soft_mean" not in baseline:
        return None
    out = {"mean": baseline["soft_mean"]}
    if "soft_histogram" in baseline:
        out["histogram"] = baseline["soft_histogram"]
    return out


def _activations(config: Path, layer: str, device: str):
    """The evaluation stream every coder is fed from, unscaled, at one layer.

    Built once and handed to every pair, because the backbone is the expensive
    part and it is the same backbone every time: every objective here reads the
    same layer of the same model, so one stream serves them all.

    The depth comes from the runs, not from the configuration. A training
    configuration names one depth and the grid overrides it per run, so the
    file on disk says nothing reliable about which depth a given set of runs
    was trained at. The configuration is read for the dataset and the backbone,
    and its layer is replaced in memory with the one the runs recorded. Nothing
    is written. This also loads one backbone where the configuration names two.

    It hands out raw activations, not scaled ones. A stream has one set of
    scalars and the coders do not: they were measured from the opening tokens
    of a shuffled training loader whose shuffle is seeded, so two runs
    differing only by seed can have recorded different ones. Scaling here would
    mean picking one run's units and silently giving every other coder tokens
    it was not trained on. Each coder's own scalar is applied where it is
    encoded.

    Args:
        config: the configuration the runs were trained under, for the dataset
            and the backbone.
        layer: the layer to extract, from :func:`stitch.compare.source_layer`.
        device: where the backbone runs.

    Returns:
        The stream.
    """
    from stitch.activations import build_source
    from stitch.config import load_config
    from stitch.data import build_dataset, build_loader, normalizer_for, shared_transform
    from stitch.run import load_models

    cfg = load_config(config)
    cfg.train.device = device
    cfg.activations.layers = [layer]
    models, backbones = load_models(cfg)

    loader = build_loader(
        cfg, build_dataset(cfg, cfg.dataset.eval_split, shared_transform(backbones)),
        cfg.activations.extraction_batch_size, shuffle=False)

    normalizers = {label: normalizer_for(backbone) for label, backbone in backbones.items()}
    source = build_source(cfg, models, loader, normalizers)
    source.set_scales({layer: 1.0})
    return source


def _firing_floor(records: list[dict], key: str = "firing_null_assigned_mean",
                  shape: str = "firing_null_assigned_histogram") -> dict | None:
    """The firing floor, averaged over the pairs that measured one.

    Measured per pair rather than once, because how well two unrelated
    dictionaries correlate depends on how many features they have and how often
    each one fires, and those differ between runs. Averaged here for the same
    reason the other numbers are.
    """
    floors = [record[key] for record in records if key in record]
    if not floors:
        return None

    out = {"mean": sum(floors) / len(floors)}
    shapes = [record[shape] for record in records if shape in record]
    if shapes:
        out["histogram"] = [sum(column) / len(shapes) for column in zip(*shapes)]
    return out


def _weights(summary: dict, reading: str, mechanism: str) -> dict | None:
    """One weight reading's chain under one way of comparing, if it was measured."""
    names = {"best": ("weights", "encoder"),
             "assigned": ("assigned", "encoder_assigned"),
             "soft": ("soft", "encoder_soft")}
    decoder, encoder = names[mechanism]
    if reading == "decoder":
        return summary if decoder == "weights" else summary.get(decoder)
    return summary.get(encoder)


def _has_shapes(chain: dict | None) -> bool:
    return bool(chain) and any(key.endswith("_shape") and value
                               for key, value in chain.items())


def _draw_chain(directory: Path, chain: dict | None, bands: dict | None,
                close: float, title: str | None) -> None:
    """The figures a floor, ceilings and across number make, from one chain.

    Every one of them reads the comparison's own numbers and distributions,
    so they can be drawn from a comparison file long after the runs are gone.
    The summary, position and shares place across between the floor and a
    ceiling, so they need a floor; a chain without one draws its distributions,
    and its frequency bands when there are any.
    """
    if not _has_shapes(chain):
        return

    from stitch.plots import (
        plot_comparison, plot_distributions, plot_frequency_bands,
        plot_match_shares, plot_position,
    )

    directory = Path(directory)
    plot_distributions(chain, directory / FIGURES["distributions"], title=title)
    if bands:
        plot_frequency_bands(bands, directory / FIGURES["bands"], title=title)

    floor = chain.get("random")
    if floor is None:
        return

    plot_comparison(chain, directory / FIGURES["summary"], title=title)
    plot_position(chain, directory / FIGURES["position"], title=title)

    # Read off whatever distributions the summary carries. There is one per
    # objective and the names come from the runs, so naming them here would
    # drop any objective the list did not anticipate.
    drawn = {key[: -len("_shape")]: shares(value, floor, close)
             for key, value in chain.items()
             if key.endswith("_shape") and value}
    if drawn:
        plot_match_shares(drawn, directory / FIGURES["shares"], title=title)


def _draw_features(directory: Path, detailed: dict | None, close: float,
                   title: str | None) -> None:
    """The four figures that draw individual features of the one-to-one pairing.

    They need the per-feature material, which is never written to disk, and
    they are drawn only for the one-to-one pairing, the only one in which a
    feature has a single counterpart to draw.
    """
    if not detailed:
        return

    from stitch.plots import (
        plot_feature_squares, plot_feature_squares_full, plot_match_matrix,
        plot_pairing,
    )

    directory = Path(directory)
    plot_feature_squares({kind: value["squares"] for kind, value in detailed.items()},
                         directory / FIGURES["dictionary_sampled"], title=title,
                         whole={kind: value["full"] for kind, value in detailed.items()},
                         close=close)
    plot_feature_squares_full({kind: value["full"] for kind, value in detailed.items()},
                              directory / FIGURES["dictionary_full"], title=title,
                              close=close)
    plot_pairing({kind: value["pairs"] for kind, value in detailed.items()},
                 directory / FIGURES["pairing"], title=title)
    plot_match_matrix({kind: value["block"] for kind, value in detailed.items()},
                      directory / FIGURES["matrix"], title=title)


def _draw_cka(directory: Path, chain: dict | None, records: list[dict],
              title: str | None) -> None:
    """The two CKA figures.

    CKA is one number per pair with no distribution behind it, so of the
    figures the other chains draw only the position applies. The second figure
    shows every pair's value, which is the spread the position's means stand
    for. Each is drawn only when there is something to put in it.
    """
    if not chain:
        return

    from stitch.plots import plot_pair_values, plot_position

    directory = Path(directory)
    heading = f"{title}, CKA" if title else "CKA"
    floor = chain.get("random")
    ceilings = [entry for entry in (chain.get("within") or {}).values()
                if isinstance(entry, dict) and entry.get("n")]
    if floor is not None and ceilings and (chain.get("across") or {}).get("n"):
        plot_position(chain, directory / FIGURES["position"], title=heading)

    values = pair_values(records, "firing_cka")
    if values:
        plot_pair_values(values, directory / FIGURES["pairs"], floor=floor,
                         label="CKA", title=heading)


def _figures(directory: Path, summary: dict, records: list[dict],
             pairs: list[tuple[Path, Path]], reading: str, assigning: bool,
             close: float, title: str | None,
             firing_detail: dict | None = None) -> None:
    """Draw every figure, one directory per way of comparing.

        best_match/     <reading>/  firing/
        one_to_one/     <reading>/  firing/  firing_along_encoder_pairing/
        soft_matching/  <reading>/  firing/
        linear_cka/     firing/

    ``<reading>`` is the weight reading ``--reading`` names. Only one is drawn:
    between the two objectives the decoders write into different models'
    spaces, so only the encoder means anything there, and the decoder is for
    comparisons within one objective. A way of comparing or a reading that was
    not measured gets no directory.

    Each directory holds the figures that apply to it. The chain figures,
    distributions, summary, position and shares, are drawn wherever there is a
    chain; summary, position and shares need a floor, which the reading along
    the encoder pairing does not have. Frequency bands exist for the
    one-to-one pairing only. The four figures that draw individual features
    are drawn for the one-to-one pairing only, the only pairing in which a
    feature has one counterpart. Linear CKA pairs nothing and needs shared
    inputs, so it has the firing only, and draws its position and every pair's
    value.

    The weight readings' feature figures read the checkpoints of one pair of
    runs of each kind, so they stop being drawable once the checkpoints are
    deleted. The firing's were taken out of the correlation matrix while it
    was still in hand, during the pass that was happening anyway.
    """
    directory = Path(directory)
    firing = "firing" in summary

    best = directory / MECHANISMS["best"]
    _draw_chain(best / reading, _weights(summary, reading, "best"), None, close, title)
    if firing:
        _draw_chain(best / "firing", summary["firing"], None, close, title)

    if assigning:
        paired = directory / MECHANISMS["assigned"]

        chosen = representatives(pairs, records)
        detailed = {}
        for kind, (path_a, path_b) in chosen.items():
            log.info("reading features for the %s panels from %s and %s",
                     kind, Path(path_a).name, Path(path_b).name)
            detailed[kind] = detail(path_a, path_b, side=reading)

        weight_bands = by_kind(
            records, "assigned_by_frequency" if reading == "decoder"
            else "encoder_assigned_by_frequency")
        _draw_chain(paired / reading, _weights(summary, reading, "assigned"),
                    weight_bands, close, title)
        _draw_features(paired / reading, detailed or None, close, title)

        if firing:
            _draw_chain(paired / "firing", summary["firing_assigned"],
                        by_kind(records, "firing_assigned_by_frequency"), close, title)
            _draw_features(paired / "firing", firing_detail or None, close, title)
            _draw_chain(paired / ALONG, summary.get("firing_along_weights"), None,
                        close, title)

    soft = directory / MECHANISMS["soft"]
    _draw_chain(soft / reading, _weights(summary, reading, "soft"), None, close, title)
    if firing:
        _draw_chain(soft / "firing", summary.get("firing_soft"), None, close, title)

    _draw_cka(directory / MECHANISMS["cka"] / "firing", summary.get("firing_cka"),
              records, title)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=None,
                        help="run directories, or patterns matching them")
    parser.add_argument("--from-grid", nargs="+", type=Path, default=None,
                        dest="from_grid", metavar="GRID",
                        help="take the runs from these grid result files, which "
                             "is the only reliable way to pick out one grid's runs")
    parser.add_argument("--run-root", type=Path, default=Path("runs"),
                        help="where run directories live, with --from-grid")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--close", type=float, default=0.9,
                        help="cosine above which two features count as the same")
    parser.add_argument("--keep-dead", action="store_true",
                        help="include features that never fired")
    parser.add_argument("--no-baseline", action="store_true",
                        help="skip the random reference, which costs a minute")
    parser.add_argument("--no-assignment", action="store_true",
                        help="skip the one-to-one pairing and its frequency "
                             "bands, leaving only the best match. The pairing "
                             "is the slow half, so this is for looking at a "
                             "large set of comparisons roughly")
    parser.add_argument("--no-soft", action="store_true", dest="no_soft",
                        help="skip the soft matching. Each solve is an exact "
                             "linear program over the whole matrix, the "
                             "slowest step of the comparison")
    parser.add_argument("--firing", action="store_true",
                        help="also compare what the features respond to, by "
                             "running both coders over the evaluation split "
                             "and correlating their firing. Needs --config, "
                             "the checkpoints, the dataset and the backbone, "
                             "and is the slowest part of the comparison")
    parser.add_argument("--no-cka", action="store_true", dest="no_cka",
                        help="with --firing, skip linear CKA between the two "
                             "coders' codes")
    parser.add_argument("--config", type=Path, default=None,
                        help="the configuration the runs were trained under, "
                             "for the dataset and the backbone. The depth is "
                             "taken from the runs themselves, so this does not "
                             "have to name the one they were trained at")
    # Unset, the firing comparison reads the evaluation split once, every token
    # exactly once, and stops. A number caps it below that, for a quick look.
    parser.add_argument("--firing-tokens", type=int, default=None,
                        dest="firing_tokens",
                        help="cap on the evaluation tokens the firing comparison "
                             "reads. Unset reads the whole evaluation split once")
    parser.add_argument("--firing-binary", action="store_true",
                        dest="firing_binary",
                        help="compare whether features fired rather than how "
                             "hard. Answers only whether two features respond "
                             "to the same inputs, and is blind to a feature "
                             "that fires on the same tokens but weakly")
    parser.add_argument("--no-firing-null", action="store_true",
                        dest="no_firing_null",
                        help="skip the shuffled floor the firing numbers are "
                             "read against, which costs a second matrix")
    parser.add_argument("--device", default="cpu",
                        help="where the firing comparison runs the backbone "
                             "and the coders")
    parser.add_argument("--bands", type=int, default=4,
                        help="how many firing-frequency bands to split the "
                             "one-to-one scores into, rarest first")
    parser.add_argument("--figure", type=Path, default=None,
                        help="also draw the combined comparison figure here")
    parser.add_argument("--figures", type=Path, default=None, metavar="DIR",
                        help="also draw every figure into this directory, one "
                             "directory per way of comparing and one per "
                             "reading inside it. The one-to-one weight figures "
                             "that draw individual features read them back out "
                             "of the checkpoints of one pair of runs of each "
                             "kind, so they can only be drawn while those "
                             "checkpoints are still on disk")
    parser.add_argument("--title", default=None,
                        help="heading for the figure, usually which depth this is")
    parser.add_argument("--reading", choices=("decoder", "encoder"), default="decoder",
                        help="which reading the figure draws. Both are always "
                             "measured and written out; this picks the one the "
                             "picture is of. Use encoder for any comparison "
                             "between the two objectives, where the decoders "
                             "live in different models' spaces and their "
                             "similarity means nothing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.runs and not args.from_grid:
        raise SystemExit("give either --runs or --from-grid")

    if args.firing and args.config is None:
        raise SystemExit(
            "--firing runs both coders over real tokens, so it needs --config "
            "to know which dataset and which backbone")

    directories = (from_grids(args.from_grid, args.run_root) if args.from_grid
                   else expand(args.runs))
    log.info("comparing %d runs, %d pairs",
             len(directories), len(directories) * (len(directories) - 1) // 2)

    drawing = args.figure is not None or args.figures is not None

    assigning = not args.no_assignment
    softening = not args.no_soft

    # Kept alongside the records, in the same order, because the figures that
    # draw features need the run directories back and a record carries only
    # the names.
    pairs = list(itertools.combinations(directories, 2))

    source = source_key = None
    if args.firing:
        # The depth these runs trained at, taken from the runs. Every layer in
        # the model is the same width, so a comparison pointed at the wrong
        # depth would run and produce numbers that look like an answer.
        source_key = source_layer(directories)

        # Built once. The backbone is the expensive part of this and it is the
        # same backbone for every pair, since every run here reads the same
        # layer of the same model.
        source = _activations(args.config, source_key, args.device)
        log.info("firing comparison reads %s over %s on %s", source_key,
                 "the whole evaluation split" if args.firing_tokens is None
                 else f"{args.firing_tokens} tokens", args.device)

    # The per-feature firing figures draw one pair of each kind. Which pair
    # that is is decided here, as the loop reaches it, so the material can be
    # taken out of the correlation matrix while it is still in hand rather
    # than by running the whole pass again later.
    firing_detail: dict[str, dict] = {}

    records = []
    for a, b in pairs:
        record = compare_runs(a, b, args.close, drop_dead=not args.keep_dead,
                              keep_distribution=drawing, assign=assigning,
                              bands=args.bands, with_pairing=args.firing,
                              soft=softening)

        if args.firing:
            # Keyed the same way the weight figures are, so each objective's
            # own seed pair gets a panel. Keyed on two kinds it would draw
            # whichever objective sorts first and never the other.
            kind = (group_of(record["a"]) if same_configuration(record)
                    else "across")
            wanted = drawing and assigning and kind not in firing_detail
            # Fed the pairing the encoders just produced, so the firing
            # reading can also say whether the features matched by direction
            # behave alike, which is the one thing the weights cannot check
            # about themselves.
            pairing = None
            if assigning and "encoder_assigned_rows" in record:
                pairing = (record["encoder_assigned_rows"],
                           record["encoder_assigned_columns"])
            record.update(compare_firing(
                a, b, source.single_pass(), source_key, args.firing_tokens,
                close=args.close, binary=args.firing_binary, bands=args.bands,
                keep_distribution=drawing, assign=assigning,
                null=not args.no_firing_null, device=args.device,
                pairing=pairing, keep_detail=wanted, soft=softening,
                cka=not args.no_cka))

            if wanted:
                log.info("keeping the firing panel for %s from %s and %s",
                         kind, Path(a).name, Path(b).name)
                firing_detail[kind] = record.pop("firing_detail")

        records.append(record)
        if assigning:
            log.info("%s vs %s: decoder %.4f best / %.4f paired, "
                     "encoder %.4f best / %.4f paired",
                     record["a"], record["b"], record["mean"],
                     record["assigned_mean"], record["encoder_mean"],
                     record["encoder_assigned_mean"])
        else:
            log.info("%s vs %s: decoder %.4f, encoder %.4f", record["a"], record["b"],
                     record["mean"], record["encoder_mean"])

    baseline = encoder_baseline = None
    if not args.no_baseline:
        # Measured at the size the comparisons actually used, which is the live
        # count rather than the configured one. The floor rises with dictionary
        # size, so taking it over the full dictionary would compare the runs
        # against a floor belonging to a larger problem. Averaged over the runs
        # being compared, since their live counts differ.
        directions, info = load_dictionary(directories[0], drop_dead=not args.keep_dead)
        kept = sorted(record[side] for record in records for side in ("a_kept", "b_kept"))
        features = kept[len(kept) // 2] if kept else info["kept"]

        baseline = random_baseline(directions.shape[0], features,
                                   keep_distribution=drawing, assign=assigning,
                                   soft=softening)
        log.info("random dictionaries of %d live features: %.4f",
                 features, baseline["mean"])

        # The floor depends on the space and the number of directions in it,
        # not on which side of the coder they came from, so it is the same
        # number wherever the two widths agree. Measured separately anyway,
        # because the two widths are only guaranteed to agree when a coder
        # reproduces its own input.
        encoder_width = records[0]["encoder_width"] if records else directions.shape[0]
        encoder_baseline = (baseline if encoder_width == directions.shape[0]
                            else random_baseline(encoder_width, features,
                                                 keep_distribution=drawing,
                                                 assign=assigning, soft=softening))

    summary = summarise(records, baseline)
    summary["encoder"] = summarise(records, encoder_baseline, key="encoder_mean",
                                   shape_key="encoder_histogram")
    if args.firing:
        # The same chain again, read off what the features responded to rather
        # than off what they look for. Its floor is its own: a cosine floor
        # between random directions says nothing about how well two unrelated
        # firing patterns correlate.
        summary["firing"] = summarise(
            records, _firing_floor(records, "firing_null_mean",
                                   "firing_null_histogram"),
            key="firing_mean", shape_key="firing_histogram")
        if assigning:
            summary["firing_assigned"] = summarise(
                records, _firing_floor(records),
                key="firing_assigned_mean",
                shape_key="firing_assigned_histogram")
            summary["firing_along_weights"] = summarise(
                records, None, key="firing_along_weights",
                shape_key="firing_along_weights_histogram")
        if softening:
            summary["firing_soft"] = summarise(
                records, _firing_floor(records, "firing_null_soft_mean",
                                       "firing_null_soft_histogram"),
                key="firing_soft_mean", shape_key="firing_soft_histogram")
        if not args.no_cka:
            # Its own chain: floor, ceilings and across number are all CKA.
            # One number per pair, so there is no distribution to average.
            summary["firing_cka"] = summarise(
                records, _firing_floor(records, "firing_null_cka",
                                       "firing_null_cka_histogram"),
                key="firing_cka", shape_key="firing_cka_histogram")

    if assigning:
        # The same three-number chain, read off the one-to-one pairing. Kept
        # as its own entry rather than folded in, because a floor, a ceiling
        # and an across number only sit on one scale when all three come from
        # the same pairing.
        summary["assigned"] = summarise(
            records, _assigned(baseline), key="assigned_mean",
            shape_key="assigned_histogram")
        summary["encoder_assigned"] = summarise(
            records, _assigned(encoder_baseline), key="encoder_assigned_mean",
            shape_key="encoder_assigned_histogram")

    if softening:
        # Soft matching, its own chain for the same reason: its floor, ceilings
        # and across number are all soft matching scores.
        summary["soft"] = summarise(records, _soft(baseline), key="soft_mean",
                                    shape_key="soft_histogram")
        summary["encoder_soft"] = summarise(
            records, _soft(encoder_baseline), key="encoder_soft_mean",
            shape_key="encoder_soft_histogram")
    write_comparison(records, summary, args.out)

    def report(heading: str, chain: dict) -> None:
        print(f"\n{heading}")

        floor = chain.get("random")
        if isinstance(floor, float):
            print(f"{'random':>20}  {floor:.4f}")

        # One ceiling per objective. How alike two dictionaries are when
        # nothing about the task changed belongs to that objective, and the
        # two do not agree on it, so there is no single ceiling to report.
        for name, entry in (chain.get("within") or {}).items():
            if isinstance(entry, dict) and entry.get("n"):
                print(f"{name:>20}  {entry['mean']:.4f}  "
                      f"+/- {entry['std']:.4f}  over {entry['n']} pairs")

        across = chain.get("across")
        if isinstance(across, dict) and across.get("n"):
            print(f"{'across':>20}  {across['mean']:.4f}  "
                  f"+/- {across['std']:.4f}  over {across['n']} pairs")

        for name, entry in (chain.get("within") or {}).items():
            if isinstance(entry, dict) and "position" in entry:
                print(f"across sits {entry['position']:.0%} of the way from "
                      f"random to a seed repeat of {name}")

    report("decoder, what a feature writes out", summary)
    report("encoder, what a feature looks for", summary["encoder"])

    if assigning:
        report("decoder, one-to-one pairing", summary["assigned"])
        report("encoder, one-to-one pairing", summary["encoder_assigned"])

        bands = by_kind(records, "encoder_assigned_by_frequency")
        if bands:
            print("\nencoder, one-to-one, by firing frequency (rarest band first)")
            for name, values in bands.items():
                print(f"{name:>20}  "
                      + "  ".join(f"{value:.4f}" for value in values))
            print("A gap present in every band is a difference in what was "
                  "learned.\nA gap only in the rare bands is a difference in "
                  "how heavily the\ndictionary was used.")

    if softening:
        report("decoder, soft matching", summary["soft"])
        report("encoder, soft matching", summary["encoder_soft"])

    if args.firing:
        report("firing, what a feature responds to", summary["firing"])
        if assigning:
            report("firing, one-to-one pairing", summary["firing_assigned"])
            along = summary["firing_along_weights"]
            print("\nfiring along the encoder pairing")
            # Read the same way every other reading is read: the ceilings sit
            # under "within", one per objective, and only the comparison is a
            # single number. Treating "within" as one entry prints nothing for
            # it, since a dictionary of objectives carries no count of its own.
            for name, entry in (along.get("within") or {}).items():
                if isinstance(entry, dict) and entry.get("n"):
                    print(f"{name:>20}  {entry['mean']:.4f}  "
                          f"+/- {entry['std']:.4f}  over {entry['n']} pairs")
            across = along.get("across")
            if isinstance(across, dict) and across.get("n"):
                print(f"{'across':>20}  {across['mean']:.4f}  "
                      f"+/- {across['std']:.4f}  over {across['n']} pairs")
            print("How alike the features paired by direction actually behave.\n"
                  "Far below the firing pairing's own number means the\n"
                  "directions paired features that do not fire together.")
        if softening:
            report("firing, soft matching", summary["firing_soft"])
        if not args.no_cka:
            report("firing, linear CKA", summary["firing_cka"])

    print("\nOnly the encoder reading is comparable across the two objectives:\n"
          "the decoders write into different models' spaces.\n"
          "The firing reading is comparable either way: it describes what a\n"
          "coder did, not the space it did it in.")

    if args.figure is not None:
        from stitch.plots import plot_comparison
        drawn = summary if args.reading == "decoder" else summary["encoder"]
        plot_comparison(drawn, args.figure, title=args.title)
        print(f"figure written to {args.figure}, drawn from the {args.reading}")

    if args.figures is not None:
        _figures(args.figures, summary, records, pairs, args.reading, assigning,
                 args.close, args.title, firing_detail)
        print(f"figures written to {args.figures}, one directory per way of "
              f"comparing, the weights drawn from the {args.reading}"
              + (" and the firing beside them" if args.firing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())