"""Tests for comparing two dictionaries.

The measure is checked against cases whose answer is known by construction: a
dictionary against itself, a dictionary against its own shuffle, a dictionary
against an unrelated one, and one contained inside a larger one.

    python -m pytest tests/test_compare.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stitch.compare import (                                          # noqa: E402
    best_match, compare_runs, group_of, latest_checkpoint, load_dictionary,
    load_sides, random_baseline, same_configuration, similarity, summarise,
    write_comparison,
)


def unit(width: int, features: int, seed: int = 0) -> torch.Tensor:
    """A dictionary of random unit directions."""
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(width, features, generator=generator)
    return weight / weight.norm(dim=0, keepdim=True)


def write_run(directory: Path, weight: torch.Tensor, step: int = 100,
              silence: torch.Tensor | None = None,
              encoder: torch.Tensor | None = None) -> Path:
    """A run directory holding one checkpoint, as training would leave it.

    Args:
        weight: the decoder, ``(width out, features)``, one column per feature.
        encoder: the encoder, ``(features, width in)``, one ROW per feature,
            which is how the layer stores it. Left out, it is the decoder
            transposed, which is what initialisation gives a coder
            reconstructing its own input, so a run written without saying
            otherwise has two sides that agree.
    """
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if silence is None:
        silence = torch.zeros(weight.shape[1], dtype=torch.long)
    if encoder is None:
        encoder = weight.T.clone()
    torch.save({"step": step, "tokens": step * 4096,
                "coder": {"decoder.weight": weight, "encoder.weight": encoder},
                "tracker": {"steps_since_fired": silence}},
               checkpoints / f"step_{step:09d}.pt")
    return directory


# ----------------------------------------------------------------------
# the measure
# ----------------------------------------------------------------------

def test_a_dictionary_matches_itself_perfectly():
    a = unit(16, 32)
    assert best_match(a, a).min() == pytest.approx(1.0, abs=1e-5)


def test_order_does_not_matter():
    """Nothing fixes which column a feature occupies."""
    a = unit(16, 32)
    shuffled = a[:, torch.randperm(32, generator=torch.Generator().manual_seed(1))]
    assert similarity(a, shuffled)["mean"] == pytest.approx(1.0, abs=1e-5)


def test_sign_is_not_ignored():
    """Features are non-negative, so a flipped direction is a different feature."""
    a = unit(16, 32)
    assert similarity(a, -a)["mean"] < 0.5


def test_unrelated_dictionaries_score_low():
    a, b = unit(64, 128, seed=0), unit(64, 128, seed=1)
    assert similarity(a, b)["mean"] < 0.6


def test_the_two_directions_differ_when_one_contains_the_other():
    """Half a dictionary is fully contained, but contains only half."""
    a = unit(32, 64)
    half = a[:, :32]
    scores = similarity(a, half)
    assert scores["mean_b_to_a"] == pytest.approx(1.0, abs=1e-5)
    assert scores["mean_a_to_b"] < 0.9


def test_matched_fraction_counts_features_above_the_threshold():
    a = unit(32, 64)
    mixed = torch.cat([a[:, :16], unit(32, 48, seed=5)], dim=1)
    assert similarity(a, mixed, close=0.99)["matched_b_to_a"] == pytest.approx(0.25, abs=0.1)


def test_mismatched_widths_raise():
    with pytest.raises(ValueError, match="different widths"):
        best_match(unit(16, 8), unit(32, 8))


def test_an_empty_dictionary_raises():
    with pytest.raises(ValueError, match="empty"):
        best_match(unit(16, 8), torch.zeros(16, 0))


def test_chunking_does_not_change_the_answer():
    a, b = unit(32, 70, seed=0), unit(32, 70, seed=1)
    assert torch.allclose(best_match(a, b, chunk=7), best_match(a, b, chunk=1000))


# ----------------------------------------------------------------------
# the one-to-one pairing
#
# Taking each feature's closest counterpart lets several features name the same
# counterpart. The pairing forbids that, so the two readings differ exactly
# when the best matches collide, and the gap between them is how much of the
# best-match score came from crowding.
# ----------------------------------------------------------------------

def test_a_dictionary_pairs_with_itself_perfectly():
    from stitch.compare import assigned_similarity
    a = unit(16, 32)
    assert assigned_similarity(a, a)["assigned_mean"] == pytest.approx(1.0, abs=1e-5)


def test_the_pairing_recovers_a_shuffle():
    """Nothing fixes which column a feature occupies, so the pairing has to
    find the permutation rather than be given it."""
    from stitch.compare import assignment
    a = unit(16, 32)
    order = torch.randperm(32, generator=torch.Generator().manual_seed(1))
    rows, columns, scores = assignment(a, a[:, order])

    assert scores.min() == pytest.approx(1.0, abs=1e-5)
    assert torch.equal(order[columns], rows)


def test_every_counterpart_is_used_once():
    from stitch.compare import assignment
    _, columns, _ = assignment(unit(32, 40, seed=0), unit(32, 40, seed=1))
    assert len(set(columns.tolist())) == 40


def test_the_pairing_is_symmetric():
    """No forward and backward, unlike the best match."""
    from stitch.compare import assigned_similarity
    a, b = unit(32, 48, seed=0), unit(32, 48, seed=1)
    assert (assigned_similarity(a, b)["assigned_mean"]
            == pytest.approx(assigned_similarity(b, a)["assigned_mean"], abs=1e-5))


def test_the_pairing_never_scores_above_the_best_match():
    """Each feature's best counterpart is an upper bound on the one it is
    assigned, so the pairing can only be lower."""
    from stitch.compare import assigned_similarity
    a, b = unit(32, 64, seed=0), unit(32, 64, seed=1)
    assert assigned_similarity(a, b)["assigned_mean"] <= similarity(a, b)["mean_a_to_b"]


def test_crowding_separates_the_two_readings():
    """The case the pairing exists for: a dictionary whose features all point
    at one direction scores well on best match and badly when paired."""
    from stitch.compare import assigned_similarity
    target = unit(32, 64, seed=0)
    crowded = target[:, :1].repeat(1, 64)          # every feature the same one

    assert similarity(crowded, target)["mean_a_to_b"] == pytest.approx(1.0, abs=1e-5)
    assert assigned_similarity(crowded, target)["assigned_mean"] < 0.5


def test_the_pairing_is_as_long_as_the_smaller_dictionary():
    from stitch.compare import assigned_similarity
    scores = assigned_similarity(unit(32, 64, seed=0), unit(32, 20, seed=1))
    assert scores["assigned_pairs"] == 20


def test_mismatched_widths_raise_for_the_pairing():
    from stitch.compare import assignment
    with pytest.raises(ValueError, match="different widths"):
        assignment(unit(16, 8), unit(32, 8))


def test_an_empty_dictionary_raises_for_the_pairing():
    from stitch.compare import assignment
    with pytest.raises(ValueError, match="empty"):
        assignment(unit(16, 8), torch.zeros(16, 0))


# ----------------------------------------------------------------------
# firing frequency
#
# Features that fire often are easier to match than features that fire rarely,
# so two dictionaries that use their features with different evenness differ in
# matched score without differing in what they contain. The bands are what
# tells those two apart.
# ----------------------------------------------------------------------

def write_frequencies(directory: Path, values: torch.Tensor) -> Path:
    """The firing rates, as the evaluation leaves them."""
    import json
    artifacts = directory / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "feature_frequencies.json").write_text(
        json.dumps({"frequencies": values.tolist()}))
    return directory


def test_frequencies_are_read_from_the_run(tmp_path):
    from stitch.compare import load_frequencies
    run = write_run(tmp_path / "run", unit(8, 6))
    write_frequencies(run, torch.arange(6, dtype=torch.float32))
    assert torch.equal(load_frequencies(run), torch.arange(6, dtype=torch.float32))


def test_frequencies_are_read_from_a_checkpoint_path(tmp_path):
    """compare_runs may be given either, so both have to resolve to the run."""
    from stitch.compare import latest_checkpoint, load_frequencies
    run = write_run(tmp_path / "run", unit(8, 6))
    write_frequencies(run, torch.ones(6))
    assert load_frequencies(latest_checkpoint(run)) is not None


def test_a_run_without_frequencies_gives_none(tmp_path):
    from stitch.compare import load_frequencies
    run = write_run(tmp_path / "run", unit(8, 6))
    assert load_frequencies(run) is None


def test_frequencies_are_cut_down_to_the_live_features(tmp_path):
    """They are recorded over the whole dictionary and the comparison drops
    the dead ones, so they would not line up otherwise."""
    from stitch.compare import load_dictionary, load_frequencies
    silence = torch.zeros(6, dtype=torch.long)
    silence[:2] = 100
    run = write_run(tmp_path / "run", unit(8, 6), step=100, silence=silence)
    write_frequencies(run, torch.arange(6, dtype=torch.float32))

    _, info = load_dictionary(run)
    assert torch.equal(load_frequencies(run, info["alive"]),
                       torch.tensor([2.0, 3.0, 4.0, 5.0]))


def test_bands_split_at_quantiles_so_none_is_empty():
    from stitch.compare import by_frequency
    scores = torch.ones(40)
    # Nearly all of them share one rate, which fixed-width bands would put in
    # a single band and leave the rest empty.
    frequencies = torch.cat([torch.full((38,), 0.001), torch.tensor([0.5, 0.9])])
    assert len(by_frequency(scores, frequencies, bands=4)) == 4


def test_bands_run_from_rarest_to_most_frequent():
    from stitch.compare import by_frequency
    frequencies = torch.arange(40, dtype=torch.float32)
    bands = by_frequency(frequencies, frequencies, bands=4)
    assert bands == sorted(bands)


def test_bands_are_absent_without_frequencies():
    from stitch.compare import by_frequency
    assert by_frequency(torch.ones(8), None) is None


def test_bands_are_absent_when_the_counts_disagree():
    """A frequency file from a different dictionary size would otherwise be
    silently zipped against the wrong features."""
    from stitch.compare import by_frequency
    assert by_frequency(torch.ones(8), torch.ones(12)) is None


def test_a_comparison_carries_the_pairing_and_the_bands(tmp_path):
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    write_frequencies(a, torch.rand(32))

    record = compare_runs(a, b)
    assert record["assigned_mean"] <= record["mean_a_to_b"]
    assert record["encoder_assigned_pairs"] == 32
    assert len(record["assigned_by_frequency"]) == 4
    assert len(record["encoder_assigned_by_frequency"]) == 4


def test_the_pairing_can_be_skipped(tmp_path):
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    record = compare_runs(a, b, assign=False)
    assert "assigned_mean" not in record and "mean" in record


def test_a_comparison_without_frequencies_still_pairs(tmp_path):
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    record = compare_runs(a, b)
    assert "assigned_mean" in record and "assigned_by_frequency" not in record


def test_the_random_floor_can_be_measured_under_the_pairing():
    """The one-to-one reading needs its own floor: a pairing cannot reuse a
    counterpart, so random dictionaries score lower under it."""
    scores = random_baseline(32, 64, trials=1, assign=True)
    assert scores["assigned_mean"] < scores["mean"]


def test_the_random_floor_leaves_the_pairing_out_by_default():
    assert "assigned_mean" not in random_baseline(32, 64, trials=1)


def test_the_pairing_distributions_are_not_written_out(tmp_path):
    import json
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    records = [compare_runs(a, b, keep_distribution=True)]

    out = tmp_path / "comparison.json"
    write_comparison(records, summarise(records), out)
    written = json.loads(out.read_text())["pairs"][0]
    assert "assigned_histogram" not in written
    assert "encoder_assigned_histogram" not in written
    assert "assigned_mean" in written


def test_the_summary_can_be_read_off_the_pairing():
    records = [
        {"a": "case1-main-x16-l1-s0-a", "b": "case1-main-x16-l1-s1-b",
         "assigned_mean": 0.80},
        {"a": "case1-main-x16-l1-s0-a", "b": "case2-main-x16-l1-s0-c",
         "assigned_mean": 0.40},
    ]
    summary = summarise(records, baseline={"mean": 0.20}, key="assigned_mean",
                        shape_key="assigned_histogram")
    ceiling = summary["within"]["case1-main-x16-l1"]
    assert ceiling["mean"] == pytest.approx(0.80)
    assert summary["across"]["mean"] == pytest.approx(0.40)
    assert ceiling["position"] == pytest.approx(1.0 / 3.0)


# ----------------------------------------------------------------------
# the random reference
# ----------------------------------------------------------------------

def test_random_dictionaries_do_not_score_zero():
    """The closest of many random directions is not close, but it is not zero."""
    assert 0.0 < random_baseline(64, 128, trials=1)["mean"] < 0.7


def test_a_bigger_dictionary_matches_random_better():
    """More directions means the nearest one is nearer, by chance alone.

    Which is why the floor has to be measured at the number of features the
    comparison actually used. Dead features are dropped before two coders are
    compared, so a floor taken over the configured dictionary belongs to a
    larger problem than the one being solved.
    """
    small = random_baseline(64, 64, trials=1)["mean"]
    large = random_baseline(64, 512, trials=1)["mean"]
    assert large > small


def test_the_baseline_is_reproducible():
    assert (random_baseline(32, 64, trials=1, seed=3)
            == random_baseline(32, 64, trials=1, seed=3))


# ----------------------------------------------------------------------
# reading runs
# ----------------------------------------------------------------------

def test_the_newest_checkpoint_is_the_one_read(tmp_path):
    run = write_run(tmp_path / "run", unit(8, 4), step=100)
    write_run(run, unit(8, 4), step=2000)
    assert latest_checkpoint(run).name == "step_000002000.pt"


def test_checkpoints_sort_by_number_not_by_name(tmp_path):
    """step_9 is newer than step_10 only if the names are compared as text."""
    run = write_run(tmp_path / "run", unit(8, 4), step=9)
    write_run(run, unit(8, 4), step=10)
    assert latest_checkpoint(run).name == "step_000000010.pt"


def test_a_run_without_checkpoints_raises(tmp_path):
    (tmp_path / "empty" / "checkpoints").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        latest_checkpoint(tmp_path / "empty")


def test_columns_come_back_at_unit_length(tmp_path):
    run = write_run(tmp_path / "run", unit(8, 6) * 3.0)
    directions, _ = load_dictionary(run)
    assert torch.allclose(directions.norm(dim=0), torch.ones(6), atol=1e-5)


def test_dead_features_are_dropped(tmp_path):
    silence = torch.zeros(6, dtype=torch.long)
    silence[:2] = 100                       # never fired in a run of 100 steps
    run = write_run(tmp_path / "run", unit(8, 6), step=100, silence=silence)

    _, info = load_dictionary(run)
    assert (info["kept"], info["dropped"]) == (4, 2)


def test_dead_features_are_kept_when_asked(tmp_path):
    silence = torch.full((6,), 100, dtype=torch.long)
    run = write_run(tmp_path / "run", unit(8, 6), step=100, silence=silence)
    _, info = load_dictionary(run, drop_dead=False)
    assert info["kept"] == 6


def test_a_fully_dead_dictionary_is_kept_rather_than_emptied(tmp_path):
    """Nothing can be compared against nothing, so it is loaded and reported."""
    silence = torch.full((6,), 100, dtype=torch.long)
    run = write_run(tmp_path / "run", unit(8, 6), step=100, silence=silence)
    directions, info = load_dictionary(run, drop_dead=True)
    assert directions.shape[1] == 6 and info["dropped"] == 0


def test_two_runs_compare(tmp_path):
    a = write_run(tmp_path / "case1-main-x16-l1-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-l1-s1-bbbbbb", unit(16, 32, seed=1))
    record = compare_runs(a, b)
    assert record["width"] == 16 and 0.0 < record["mean"] < 1.0


# ----------------------------------------------------------------------
# the two sides of a coder
#
# The decoder holds what a feature writes out, the encoder what it looks for.
# Across the two objectives only the encoder is comparable, because the two
# decoders write into two independently trained models whose coordinates were
# never aligned. The cosine between them does not fail, it returns a number
# with no content, which is the reason these exist.
# ----------------------------------------------------------------------

def test_the_encoder_is_read_as_one_direction_per_feature(tmp_path):
    """Stored one row per feature, returned as unit columns like the decoder."""
    decoder = unit(16, 32, seed=0)
    encoder = torch.randn(32, 16)                      # (features, width in)
    run = write_run(tmp_path / "r", decoder, encoder=encoder)

    directions, _ = load_dictionary(run, side="encoder")
    assert directions.shape == (16, 32)
    assert torch.allclose(directions.norm(dim=0), torch.ones(32), atol=1e-6)


def test_the_two_sides_are_different_readings_of_one_run(tmp_path):
    decoder = unit(16, 32, seed=0)
    encoder = torch.randn(32, 16)
    run = write_run(tmp_path / "r", decoder, encoder=encoder)

    assert not torch.allclose(load_dictionary(run, side="decoder")[0],
                              load_dictionary(run, side="encoder")[0])


def test_an_unknown_side_raises(tmp_path):
    run = write_run(tmp_path / "r", unit(16, 32))
    with pytest.raises(ValueError, match="side must be"):
        load_dictionary(run, side="latents")


def test_both_sides_come_back_from_one_read(tmp_path):
    run = write_run(tmp_path / "r", unit(16, 32, seed=0), encoder=torch.randn(32, 16))
    sides = load_sides(run)
    assert set(sides) == {"decoder", "encoder"}
    assert sides["decoder"][0].shape == sides["encoder"][0].shape


def test_the_same_dead_features_are_dropped_from_both_sides(tmp_path):
    """They are one dictionary. A feature dead on one side is dead on both."""
    silence = torch.zeros(32, dtype=torch.long)
    silence[:12] = 100                                  # never fired
    run = write_run(tmp_path / "r", unit(16, 32), silence=silence,
                    encoder=torch.randn(32, 16))

    sides = load_sides(run)
    assert sides["decoder"][1]["kept"] == 20
    assert sides["encoder"][1]["kept"] == 20
    assert sides["decoder"][0].shape[1] == sides["encoder"][0].shape[1]


def test_a_comparison_carries_both_readings(tmp_path):
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    record = compare_runs(a, b)
    assert 0.0 < record["mean"] < 1.0
    assert 0.0 < record["encoder_mean"] < 1.0
    assert record["width"] == record["encoder_width"] == 16


def test_the_encoder_sees_agreement_the_decoder_cannot(tmp_path):
    """The case the reading was added for, in its purest form.

    Two coders that look for exactly the same directions in the activation
    they both read, and write out into unrelated spaces. That is the shape of
    a single-model coder against a cross-model one: same input, different
    output space. The decoder reading calls them strangers, which is not a
    finding about what they learned, and the encoder reading sees the identity
    that is actually there.
    """
    shared = torch.randn(32, 16)                        # one encoder, two runs
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa",
                  unit(16, 32, seed=0), encoder=shared)
    b = write_run(tmp_path / "case2-main-x16-topk-s0-bbbbbb",
                  unit(16, 32, seed=1), encoder=shared.clone())

    record = compare_runs(a, b)
    assert record["encoder_mean"] == pytest.approx(1.0, abs=1e-5)
    assert record["mean"] < 0.9


def test_the_summary_can_be_read_in_either_measure(tmp_path):
    """A floor, a ceiling and an across number only sit on one scale if all
    three are the same reading, so the summary takes which one."""
    shared = torch.randn(32, 16)
    records = [
        compare_runs(
            write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa",
                      unit(16, 32, seed=0), encoder=shared),
            write_run(tmp_path / "case2-main-x16-topk-s0-bbbbbb",
                      unit(16, 32, seed=1), encoder=shared.clone())),
    ]
    decoder = summarise(records)
    encoder = summarise(records, key="encoder_mean", shape_key="encoder_histogram")

    assert decoder["across"]["mean"] == records[0]["mean"]
    assert encoder["across"]["mean"] == records[0]["encoder_mean"]
    assert encoder["across"]["mean"] > decoder["across"]["mean"]


def test_the_distributions_do_not_cross_between_readings(tmp_path):
    """Each reading pools its own histogram, so a figure drawn from one is
    not quietly averaging the other in."""
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa",
                  unit(16, 32, seed=0), encoder=torch.randn(32, 16))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb",
                  unit(16, 32, seed=1), encoder=torch.randn(32, 16))
    records = [compare_runs(a, b, keep_distribution=True)]

    decoder = summarise(records)
    encoder = summarise(records, key="encoder_mean", shape_key="encoder_histogram")
    key = f"{group_of(records[0]['a'])}_shape"
    assert decoder[key] == records[0]["histogram"]
    assert encoder[key] == records[0]["encoder_histogram"]


def test_neither_distribution_is_written_out(tmp_path):
    """Both are two hundred numbers per pair and the summary holds their
    averages, which is what anything downstream reads."""
    import json
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    records = [compare_runs(a, b, keep_distribution=True)]

    out = tmp_path / "comparison.json"
    write_comparison(records, summarise(records), out)
    written = json.loads(out.read_text())["pairs"][0]
    assert "histogram" not in written and "encoder_histogram" not in written
    assert "encoder_mean" in written


# ----------------------------------------------------------------------
# grouping and the summary
# ----------------------------------------------------------------------

def test_runs_differing_only_by_seed_are_one_group():
    assert (group_of("case1-main-x16-l1-s0-abc123")
            == group_of("case1-main-x16-l1-s4-def456"))


def test_runs_of_different_objectives_are_different_groups():
    assert (group_of("case1-main-x16-l1-s0-abc123")
            != group_of("case2-main-x16-l1-s0-abc123"))


def test_a_tag_beginning_with_the_seed_letter_survives():
    """The seed is dropped by matching the letter and digits, not the letter
    alone, or a tag like 'smoke' would vanish and merge two configurations."""
    assert (group_of("case1-smoke-x16-l1-s0-abc123")
            != group_of("case1-stable-x16-l1-s0-abc123"))


# ----------------------------------------------------------------------
# grouping from what a run recorded, not from its name
#
# A run's directory name carries the objective, the tag, the expansion, the
# sparsity mode, the seed and a hash. It does not carry the depth. In the main
# grid the depths are separate configurations differing only in which layers
# they read, so two depths share a name shape, and a ceiling measured over them
# would be measuring depth rather than seed.
# ----------------------------------------------------------------------

def write_params(directory: Path, layers: list[str], seed: int, **extra) -> Path:
    """A run's resolved settings, as the logger writes them."""
    import json
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "params.json").write_text(json.dumps(
        {"objective": "case1", "activations.layers": layers,
         "coder.expansion": 32, "train.seed": seed, **extra}))
    return directory


def test_two_seeds_at_one_depth_are_one_group(tmp_path):
    a = write_params(tmp_path / "case1-main-x32-topk-s0-aaa", ["A@add_4"], 0)
    b = write_params(tmp_path / "case1-main-x32-topk-s1-bbb", ["A@add_4"], 1)
    assert group_of(a) == group_of(b)


def test_two_depths_are_not_a_seed_repeat(tmp_path):
    """The defect this exists to prevent: the names are indistinguishable."""
    from stitch.compare import _group_from_name

    shallow = write_params(tmp_path / "case1-main-x32-topk-s0-aaa", ["A@add_4"], 0)
    deep = write_params(tmp_path / "case1-main-x32-topk-s0-ccc", ["A@add_12"], 0)

    assert group_of(shallow) != group_of(deep)
    assert _group_from_name(shallow.name) == _group_from_name(deep.name)


def test_two_sparsity_settings_are_not_a_seed_repeat(tmp_path):
    """The name carries the mode but not the value, so these look alike too."""
    loose = write_params(tmp_path / "case1-main-x32-topk-s0-aaa", ["A@add_4"], 0,
                         **{"coder.sparsity.k_frac": 0.153})
    tight = write_params(tmp_path / "case1-main-x32-topk-s0-bbb", ["A@add_4"], 0,
                         **{"coder.sparsity.k_frac": 0.04})
    assert group_of(loose) != group_of(tight)


def test_a_run_without_parameters_falls_back_to_its_name(tmp_path):
    run = tmp_path / "case1-main-x32-topk-s0-aaa"
    run.mkdir()
    assert group_of(run) == group_of("case1-main-x32-topk-s3-bbb")


def test_a_comparison_records_which_configuration_each_side_was(tmp_path):
    """Resolved where both directories are in hand, so nothing downstream has
    to go back to the names."""
    a = write_run(tmp_path / "case1-main-x32-topk-s0-aaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x32-topk-s1-bbb", unit(16, 32, seed=1))
    write_params(a, ["A@add_4"], 0)
    write_params(b, ["A@add_4"], 1)

    record = compare_runs(a, b)
    assert record["a_group"] == record["b_group"]
    assert same_configuration(record)


def test_the_recorded_groups_win_over_the_names():
    """Two runs at different depths, whose names say they are a seed repeat."""
    record = {"a": "case1-main-x32-topk-s0-aaa", "b": "case1-main-x32-topk-s1-bbb",
              "a_group": "shallow", "b_group": "deep", "mean": 0.5}
    assert not same_configuration(record)


def test_a_record_without_groups_still_reads():
    """Comparisons written before the groups were carried."""
    assert same_configuration({"a": "case1-x16-l1-s0-a", "b": "case1-x16-l1-s1-b"})


def test_the_summary_uses_the_recorded_groups():
    records = [
        {"a": "case1-main-x32-topk-s0-a", "b": "case1-main-x32-topk-s1-b",
         "a_group": "shallow", "b_group": "deep", "mean": 0.90},
        {"a": "case1-main-x32-topk-s0-a", "b": "case1-main-x32-topk-s2-c",
         "a_group": "shallow", "b_group": "shallow", "mean": 0.50},
    ]
    summary = summarise(records)
    # By name both pairs are seed repeats. By what the runs recorded, the
    # first is a comparison across depths and the second is the repeat.
    assert summary["within"]["case1-main-x32-topk"]["mean"] == pytest.approx(0.50)
    assert summary["across"]["mean"] == pytest.approx(0.90)


def test_the_summary_separates_seed_repeats_from_the_comparison():
    records = [
        {"a": "case1-main-x16-l1-s0-a", "b": "case1-main-x16-l1-s1-b", "mean": 0.90},
        {"a": "case1-main-x16-l1-s0-a", "b": "case2-main-x16-l1-s0-c", "mean": 0.50},
    ]
    summary = summarise(records)
    assert summary["within"]["case1-main-x16-l1"]["mean"] == pytest.approx(0.90)
    assert summary["across"]["mean"] == pytest.approx(0.50)


def test_position_reports_where_across_falls_between_the_references():
    records = [
        {"a": "case1-main-x16-l1-s0-a", "b": "case1-main-x16-l1-s1-b", "mean": 0.90},
        {"a": "case1-main-x16-l1-s0-a", "b": "case2-main-x16-l1-s0-c", "mean": 0.50},
    ]
    summary = summarise(records, baseline={"mean": 0.10})
    assert summary["within"]["case1-main-x16-l1"]["position"] == pytest.approx(0.5)


def test_an_objective_that_changed_nothing_sits_at_the_ceiling():
    records = [
        {"a": "case1-main-x16-l1-s0-a", "b": "case1-main-x16-l1-s1-b", "mean": 0.80},
        {"a": "case1-main-x16-l1-s0-a", "b": "case2-main-x16-l1-s0-c", "mean": 0.80},
    ]
    summary = summarise(records, baseline={"mean": 0.20})
    assert summary["within"]["case1-main-x16-l1"]["position"] == pytest.approx(1.0)


def test_a_summary_without_pairs_does_not_raise():
    assert summarise([])["within"] == {}


def test_the_comparison_is_written(tmp_path):
    records = [{"a": "x-s0-a", "b": "x-s1-b", "mean": 0.5}]
    path = tmp_path / "out" / "comparison.json"
    write_comparison(records, summarise(records), path)
    assert path.exists() and "pairs" in path.read_text()


# ----------------------------------------------------------------------
# the distribution the figure draws
# ----------------------------------------------------------------------

def test_a_histogram_sums_to_one():
    from stitch.compare import histogram
    assert sum(histogram(torch.rand(500))) == pytest.approx(1.0, abs=1e-5)


def test_an_empty_histogram_does_not_divide_by_zero():
    from stitch.compare import histogram
    assert sum(histogram(torch.zeros(0))) == 0.0


def test_bin_centres_span_the_cosine_range():
    from stitch.compare import bin_centres
    centres = bin_centres(4)
    assert centres[0] == pytest.approx(-0.75) and centres[-1] == pytest.approx(0.75)


def test_a_perfect_match_lands_in_the_top_bin():
    from stitch.compare import BINS, similarity
    a = unit(16, 32)
    shape = similarity(a, a, keep_distribution=True)["histogram"]
    assert shape[-1] == pytest.approx(1.0, abs=1e-5)
    assert sum(shape[:BINS - 1]) == pytest.approx(0.0, abs=1e-5)


def test_the_distribution_is_absent_unless_asked_for():
    assert "histogram" not in similarity(unit(16, 8), unit(16, 8))


def test_pooled_shapes_keep_each_objective_apart():
    """A seed pair's distribution belongs to its own objective. Averaging the
    two objectives into one curve draws a shape neither of them has."""
    from stitch.compare import pooled_shapes
    records = [
        {"a": "case1-x-s0-a", "b": "case1-x-s1-b", "histogram": [1.0, 0.0]},
        {"a": "case2-x-s0-c", "b": "case2-x-s1-d", "histogram": [0.0, 1.0]},
        {"a": "case1-x-s0-a", "b": "case2-x-s0-c", "histogram": [0.5, 0.5]},
    ]
    shapes = pooled_shapes(records)
    assert shapes[f"{group_of('case1-x-s0-a')}_shape"] == [1.0, 0.0]
    assert shapes[f"{group_of('case2-x-s0-c')}_shape"] == [0.0, 1.0]
    assert shapes["across_shape"] == [0.5, 0.5]
    assert "within_shape" not in shapes


def test_pooled_shapes_are_absent_without_distributions():
    from stitch.compare import pooled_shapes
    assert pooled_shapes([{"a": "x-s0-a", "b": "x-s1-b", "mean": 0.5}]) == {}


def test_the_written_file_leaves_out_the_distributions(tmp_path):
    records = [{"a": "x-s0-a", "b": "x-s1-b", "mean": 0.5, "histogram": [0.5, 0.5]}]
    path = tmp_path / "comparison.json"
    write_comparison(records, {}, path)
    assert "histogram" not in path.read_text()


def test_the_random_baseline_can_carry_its_distribution():
    from stitch.compare import random_baseline as baseline
    shape = baseline(16, 32, trials=2, keep_distribution=True)["histogram"]
    assert sum(shape) == pytest.approx(1.0, abs=1e-5)


# ----------------------------------------------------------------------
# picking out one grid's runs
# ----------------------------------------------------------------------

def write_grid(path: Path, names: list[str]) -> Path:
    """A grid result file, shaped the way the grid writes one."""
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        [{"point": {"train.seed": index}, "run_name": name}
         for index, name in enumerate(names)]))
    return path


def test_runs_come_from_the_grid_that_produced_them(tmp_path):
    """A name pattern cannot do this: the hash is the only thing that differs."""
    from stitch.compare import from_grids
    names = ["case1-control-x16-l1-s0-aaa111", "case1-control-x16-l1-s1-bbb222"]
    for name in names:
        write_run(tmp_path / "runs" / name, unit(8, 4))
    write_run(tmp_path / "runs" / "case1-control-x16-l1-s0-ccc333", unit(8, 4))

    grid = write_grid(tmp_path / "grids" / "noise.json", names)
    found = from_grids([grid], tmp_path / "runs")
    assert [path.name for path in found] == names


def test_several_grids_combine_in_order(tmp_path):
    from stitch.compare import from_grids
    for name in ("case1-main-x16-l1-s0-a", "case2-main-x16-l1-s0-b"):
        write_run(tmp_path / "runs" / name, unit(8, 4))
    one = write_grid(tmp_path / "g1.json", ["case1-main-x16-l1-s0-a"])
    two = write_grid(tmp_path / "g2.json", ["case2-main-x16-l1-s0-b"])
    assert len(from_grids([one, two], tmp_path / "runs")) == 2


def test_a_run_named_but_missing_is_skipped(tmp_path):
    from stitch.compare import from_grids
    write_run(tmp_path / "runs" / "case1-main-x16-l1-s0-a", unit(8, 4))
    grid = write_grid(tmp_path / "g.json",
                      ["case1-main-x16-l1-s0-a", "case1-main-x16-l1-s1-gone"])
    assert len(from_grids([grid], tmp_path / "runs")) == 1


def test_a_grid_naming_nothing_on_disk_raises(tmp_path):
    from stitch.compare import from_grids
    grid = write_grid(tmp_path / "g.json", ["case1-main-x16-l1-s0-gone"])
    with pytest.raises(SystemExit, match="no runs found"):
        from_grids([grid], tmp_path / "runs")


def test_a_failed_point_without_a_run_name_is_skipped(tmp_path):
    """A point that raised is recorded with its error and no run."""
    import json
    from stitch.compare import from_grids
    write_run(tmp_path / "runs" / "case1-main-x16-l1-s0-a", unit(8, 4))
    grid = tmp_path / "g.json"
    grid.write_text(json.dumps([
        {"point": {"train.seed": 0}, "run_name": "case1-main-x16-l1-s0-a"},
        {"point": {"train.seed": 1}, "error": "RuntimeError: out of memory"},
    ]))
    assert len(from_grids([grid], tmp_path / "runs")) == 1

# ----------------------------------------------------------------------
# what the figures need
#
# The numbers average over every pair. A figure that draws features one at a
# time cannot: feature seventeen of one run is not feature seventeen of
# another, so there is nothing to average. These produce the per-feature
# material for one pair, and the shapes the rest of the figures read.
# ----------------------------------------------------------------------

def test_ranks_order_by_firing_rate_most_active_first():
    from stitch.compare import _ranks
    places = _ranks(torch.tensor([0.1, 0.9, 0.5]), 3)
    assert places.tolist() == [1.0, 0.0, 0.5]


def test_ranks_fall_back_to_index_order_without_frequencies():
    """A run that died before its evaluation still draws, saying less."""
    from stitch.compare import _ranks
    assert _ranks(None, 3).tolist() == [0.0, 0.5, 1.0]


def test_ranks_fall_back_when_the_counts_disagree():
    from stitch.compare import _ranks
    assert _ranks(torch.tensor([0.1, 0.2]), 3).tolist() == [0.0, 0.5, 1.0]


def test_ranks_of_one_feature_do_not_divide_by_zero():
    from stitch.compare import _ranks
    assert _ranks(torch.tensor([0.5]), 1).tolist() == [0.0]


def test_detail_returns_one_score_per_feature(tmp_path):
    from stitch.compare import detail
    a = write_run(tmp_path / "a", unit(16, 24, seed=0))
    b = write_run(tmp_path / "b", unit(16, 24, seed=1))
    out = detail(a, b, side="decoder")
    assert out["features"] == 24
    assert len(out["squares"]) == 24


def test_detail_carries_every_feature_in_its_own_order(tmp_path):
    """The full figure draws this list, so it holds every live feature, in
    the dictionary's own order, each with the score of its own pair."""
    from stitch.compare import assignment, detail, load_dictionary
    a = write_run(tmp_path / "a", unit(16, 24, seed=0))
    b = write_run(tmp_path / "b", unit(16, 24, seed=1))
    out = detail(a, b, side="decoder")
    rows, _, scores = assignment(load_dictionary(a)[0], load_dictionary(b)[0])
    wanted = torch.full((24,), float("nan"))
    wanted[rows] = scores.float()
    assert len(out["full"]) == 24
    assert torch.equal(torch.tensor(out["full"]), wanted)


def test_detail_samples_evenly_across_the_dictionary(tmp_path):
    """The sampled figure takes its features from the whole dictionary,
    first and last included, not from the front."""
    from stitch.compare import detail
    a = write_run(tmp_path / "a", unit(16, 40, seed=0))
    b = write_run(tmp_path / "b", unit(16, 40, seed=1))
    out = detail(a, b, side="decoder", squares=10)
    taken = torch.linspace(0, 39, 10).round().long()
    assert out["squares"] == [out["full"][index] for index in taken.tolist()]
    assert taken[0] == 0 and taken[-1] == 39


def test_a_feature_without_a_counterpart_has_no_score(tmp_path):
    """When the other dictionary is smaller, the features the pairing leaves
    out are kept in the full list, as having no score."""
    import math
    from stitch.compare import detail
    a = write_run(tmp_path / "a", unit(16, 30, seed=0))
    b = write_run(tmp_path / "b", unit(16, 24, seed=1))
    out = detail(a, b, side="decoder")
    assert len(out["full"]) == 30
    assert sum(math.isnan(value) for value in out["full"]) == 6
    assert out["features"] == 24


def test_the_dictionary_figures_state_the_comparison_s_own_numbers(tmp_path):
    """The mean and matched share each dictionary panel states are the
    pair's ``assigned_mean`` and ``assigned_matched`` in the comparison file,
    worked out from every feature."""
    pytest.importorskip("matplotlib")
    from stitch.compare import detail
    from stitch.plots import match_summary
    a = write_run(tmp_path / "a", unit(16, 40, seed=0))
    b = write_run(tmp_path / "b", unit(16, 40, seed=1))
    record = compare_runs(a, b, close=0.3)
    stated = match_summary(detail(a, b, side="decoder")["full"], close=0.3)
    # The comparison takes both in single precision, so they agree to that.
    assert stated["mean"] == pytest.approx(record["assigned_mean"], abs=1e-6)
    assert stated["matched"] == pytest.approx(record["assigned_matched"], abs=1e-6)
    assert stated["paired"] == 40 and stated["unpaired"] == 0


def test_detail_scores_a_dictionary_against_itself_at_one(tmp_path):
    from stitch.compare import detail
    weight = unit(16, 20, seed=0)
    a = write_run(tmp_path / "a", weight)
    b = write_run(tmp_path / "b", weight.clone())
    out = detail(a, b, side="decoder")
    assert min(out["squares"]) == pytest.approx(1.0, abs=1e-5)


def test_detail_puts_the_pairing_on_the_diagonal(tmp_path):
    """What the matrix figure relies on: the block is ordered so that a pair
    sits at the same row and column, and a shuffle of one dictionary must not
    change that."""
    from stitch.compare import detail
    weight = unit(16, 20, seed=0)
    order = torch.randperm(20, generator=torch.Generator().manual_seed(3))
    a = write_run(tmp_path / "a", weight)
    b = write_run(tmp_path / "b", weight[:, order].clone())

    block = torch.tensor(detail(a, b, side="decoder", block=20)["block"])
    assert torch.allclose(block.diagonal(), torch.ones(20), atol=1e-5)


def test_detail_caps_what_it_returns(tmp_path):
    from stitch.compare import detail
    a = write_run(tmp_path / "a", unit(16, 40, seed=0))
    b = write_run(tmp_path / "b", unit(16, 40, seed=1))
    out = detail(a, b, side="decoder", squares=10, ribbons=5, block=6)
    assert len(out["squares"]) == 10
    assert len(out["pairs"]) == 5
    assert len(out["block"]) == 6 and len(out["block"][0]) == 6


def test_detail_asks_for_more_than_there_is(tmp_path):
    """A small dictionary gives what it has rather than raising."""
    from stitch.compare import detail
    a = write_run(tmp_path / "a", unit(8, 6, seed=0))
    b = write_run(tmp_path / "b", unit(8, 6, seed=1))
    out = detail(a, b, side="decoder", squares=500, ribbons=500, block=500)
    assert len(out["squares"]) == 6
    assert len(out["pairs"]) == 6
    assert len(out["block"]) == 6


def test_detail_pairs_carry_positions_and_a_score(tmp_path):
    from stitch.compare import detail
    a = write_run(tmp_path / "a", unit(16, 20, seed=0))
    b = write_run(tmp_path / "b", unit(16, 20, seed=1))
    for left, right, score in detail(a, b, side="decoder")["pairs"]:
        assert 0.0 <= left <= 1.0 and 0.0 <= right <= 1.0
        assert -1.0 <= score <= 1.0


def test_detail_places_pairs_by_firing_rate(tmp_path):
    """The feature that fires most sits at the left-hand end, whatever slot it
    occupies, because the slot numbering is arbitrary and the figure would
    otherwise show a perfect pairing as a tangle."""
    from stitch.compare import detail
    weight = unit(16, 4, seed=0)
    a = write_frequencies(write_run(tmp_path / "a", weight),
                          torch.tensor([0.1, 0.9, 0.2, 0.3]))
    b = write_frequencies(write_run(tmp_path / "b", weight.clone()),
                          torch.tensor([0.1, 0.9, 0.2, 0.3]))

    pairs = detail(a, b, side="decoder")["pairs"]
    assert pairs[1][0] == pytest.approx(0.0)
    assert pairs[1][1] == pytest.approx(0.0)


def test_detail_reads_the_side_it_is_asked_for(tmp_path):
    """The encoder reading is the only one that means anything across the two
    objectives, so a figure drawn from the wrong side would be drawn from
    nothing."""
    from stitch.compare import detail
    decoder = unit(16, 12, seed=0)
    a = write_run(tmp_path / "a", decoder, encoder=unit(12, 16, seed=5))
    b = write_run(tmp_path / "b", decoder.clone(), encoder=unit(12, 16, seed=6))

    assert min(detail(a, b, side="decoder")["squares"]) == pytest.approx(1.0, abs=1e-5)
    assert max(detail(a, b, side="encoder")["squares"]) < 0.99


# ----------------------------------------------------------------------
# three shares instead of a shape
# ----------------------------------------------------------------------

def spike(centre: float, bins: int = 200) -> list[float]:
    """A distribution with all of its weight in one bin."""
    out = [0.0] * bins
    out[min(int((centre + 1.0) / 2.0 * bins), bins - 1)] = 1.0
    return out


def test_everything_above_the_threshold_is_strong():
    from stitch.compare import shares
    assert shares(spike(0.95), floor=0.2, close=0.9)["strong"] == pytest.approx(1.0)


def test_everything_below_the_floor_is_absent():
    from stitch.compare import shares
    assert shares(spike(0.05), floor=0.2, close=0.9)["absent"] == pytest.approx(1.0)


def test_between_the_two_is_partial():
    from stitch.compare import shares
    assert shares(spike(0.5), floor=0.2, close=0.9)["partial"] == pytest.approx(1.0)


def test_the_three_shares_account_for_everything():
    from stitch.compare import histogram, shares
    values = torch.linspace(-0.5, 1.0, 400)
    out = shares(histogram(values), floor=0.2, close=0.9)
    assert sum(out.values()) == pytest.approx(1.0)


def test_an_empty_distribution_raises():
    from stitch.compare import shares
    with pytest.raises(ValueError, match="empty distribution"):
        shares([], floor=0.2, close=0.9)


def test_a_floor_above_the_threshold_raises():
    """The bands would overlap and a feature would be counted twice."""
    from stitch.compare import shares
    with pytest.raises(ValueError, match="not below"):
        shares(spike(0.5), floor=0.95, close=0.9)


# ----------------------------------------------------------------------
# averaging the bands, and choosing what to draw
# ----------------------------------------------------------------------

def banded(a: str, b: str, values: list[float]) -> dict:
    """A record carrying per-band means and the groups that place it.

    The groups are the run name with its seed and hash removed, which is what
    makes two runs of one objective a seed pair.
    """
    return {"a": a, "b": b,
            "a_group": group_of(a), "b_group": group_of(b),
            "encoder_assigned_by_frequency": values}


def test_each_objective_gets_its_own_band_curve():
    """The bands are the features of the side being scored, grouped by that
    side's firing rates. A case 1 seed pair groups by a case 1 run and a case
    2 seed pair by a case 2 run, so averaging the two builds one row out of
    two different groupings."""
    from stitch.compare import by_kind
    records = [banded("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b",
                      [0.7, 0.9]),
               banded("case2-main-x16-topk-s0-c", "case2-main-x16-topk-s1-d",
                      [0.5, 0.6]),
               banded("case1-main-x16-topk-s0-a", "case2-main-x16-topk-s0-c",
                      [0.3, 0.5])]
    out = by_kind(records, "encoder_assigned_by_frequency")
    assert out["case1-main-x16-topk"] == [0.7, 0.9]
    assert out["case2-main-x16-topk"] == [0.5, 0.6]
    assert out["across"] == [0.3, 0.5]


def test_the_two_objectives_are_not_averaged_together():
    from stitch.compare import by_kind
    records = [banded("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b",
                      [0.7]),
               banded("case2-main-x16-topk-s0-c", "case2-main-x16-topk-s1-d",
                      [0.5])]
    out = by_kind(records, "encoder_assigned_by_frequency")
    assert "within" not in out
    assert len(out) == 2


def test_the_pairs_of_one_objective_are_averaged():
    from stitch.compare import by_kind
    records = [banded("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b",
                      [0.6, 0.8]),
               banded("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s2-c",
                      [0.8, 1.0])]
    out = by_kind(records, "encoder_assigned_by_frequency")
    assert out["case1-main-x16-topk"] == [0.7, 0.9]


def test_a_kind_with_no_pairs_is_left_out():
    from stitch.compare import by_kind
    out = by_kind([banded("case1-main-x16-topk-s0-a",
                          "case1-main-x16-topk-s1-b", [0.7])],
                  "encoder_assigned_by_frequency")
    assert "across" not in out


def test_records_without_the_bands_are_left_out():
    from stitch.compare import by_kind
    records = [banded("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b",
                      [0.6]),
               {"a": "case1-main-x16-topk-s0-a", "b": "case1-main-x16-topk-s3-d",
                "a_group": "g1", "b_group": "g1"}]
    out = by_kind(records, "encoder_assigned_by_frequency")
    assert out["case1-main-x16-topk"] == [0.6]


def test_no_records_give_no_curves():
    from stitch.compare import by_kind
    assert by_kind([], "encoder_assigned_by_frequency") == {}


def named_pair(a: str, b: str, group_a: str, group_b: str) -> dict:
    """A record whose names carry an objective and whose groups decide the kind."""
    return {"a": a, "b": b, "a_group": group_a, "b_group": group_b}


def test_each_objective_gets_its_own_panel():
    """Not one within panel. The objectives differ on how alike their own
    seeds are, so each one's seed pair is drawn."""
    from stitch.compare import representatives
    pairs = [(Path("one"), Path("two")), (Path("three"), Path("four")),
             (Path("one"), Path("three"))]
    chosen = representatives(pairs, [
        named_pair("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b", "g1", "g1"),
        named_pair("case2-main-x16-topk-s0-c", "case2-main-x16-topk-s1-d", "g2", "g2"),
        named_pair("case1-main-x16-topk-s0-a", "case2-main-x16-topk-s0-c", "g1", "g2")])

    assert chosen["case1-main-x16-topk"] == (Path("one"), Path("two"))
    assert chosen["case2-main-x16-topk"] == (Path("three"), Path("four"))
    assert chosen["across"] == (Path("one"), Path("three"))


def test_the_second_objective_is_no_longer_dropped():
    """What this exists to prevent. Sorted, one objective always came first,
    so keeping only the first seed pair drew the same arm every time."""
    from stitch.compare import representatives
    pairs = [(Path("a"), Path("b")), (Path("c"), Path("d"))]
    chosen = representatives(pairs, [
        named_pair("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b", "g1", "g1"),
        named_pair("case2-main-x16-topk-s0-c", "case2-main-x16-topk-s1-d", "g2", "g2")])
    assert len(chosen) == 2


def test_the_first_pair_of_an_objective_is_the_one_chosen():
    from stitch.compare import representatives
    pairs = [(Path("a"), Path("b")), (Path("a"), Path("c"))]
    chosen = representatives(pairs, [
        named_pair("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b", "g1", "g1"),
        named_pair("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s2-c", "g1", "g1")])
    assert chosen["case1-main-x16-topk"] == (Path("a"), Path("b"))


def test_a_kind_that_was_never_compared_is_left_out():
    from stitch.compare import representatives
    chosen = representatives([(Path("a"), Path("b"))],
                             [banded("case1-main-x16-topk-s0-a",
                                     "case1-main-x16-topk-s1-b", [0.7])])
    assert "across" not in chosen


def test_nothing_compared_chooses_nothing():
    from stitch.compare import representatives
    assert representatives([], []) == {}


# ----------------------------------------------------------------------
# what the features respond to
#
# The weight readings compare what each feature looks for. Under TopK that does
# not decide whether it fires, because only k of the dictionary get through on
# any token and which ones win is settled across the whole dictionary at once.
# These pin the reading that sees that, against coders whose firing is known by
# construction rather than trained.
# ----------------------------------------------------------------------

def params(directory: Path, **overrides) -> Path:
    """The run parameters, as the logger writes them, flat and dotted."""
    import json
    recorded = {"coder.sparsity.mode": "topk", "coder.sparsity.k": 1,
                "coder.sparsity.k_frac": 0.1,
                "coder.sparsity.normalize_decoder": True}
    recorded.update(overrides)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "params.json").write_text(json.dumps(recorded))
    return directory


def runnable(directory: Path, width: int = 8, features: int = 16,
             k: int = 2, seed: int = 0) -> Path:
    """A run whose coder can be rebuilt and run, not only read."""
    from stitch.coder import SparseCoder
    torch.manual_seed(seed)
    coder = SparseCoder(d_in=width, d_out=width, expansion=features // width,
                        sparsity="topk", k=k)
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 100, "tokens": 400,
                "coder": coder.state_dict(),
                "tracker": {"steps_since_fired": torch.zeros(features,
                                                             dtype=torch.long)}},
               checkpoints / "step_000000100.pt")

    # Every real run records the scalars its activations were divided by, and
    # anything that feeds a trained coder reads them back, so a run without
    # them is not a run.
    import json
    artifacts = directory / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "scales.json").write_text(json.dumps({"A@add_12": 1.0}))

    return params(directory, **{"coder.sparsity.k": k})


def activation_stream(width=8, batches=20, size=64, seed=0):
    """A finite stream of the shape an activation source yields."""
    generator = torch.Generator().manual_seed(seed)
    for _ in range(batches):
        yield {"A@add_12": torch.randn(size, width, generator=generator)}


class Fires(torch.nn.Module):
    """A coder whose firing is decided by the token, not by training.

    ``which`` maps a token to the feature that fires on it, so two of these
    with the same rule fire together perfectly and two with different rules do
    not. It carries only what the correlation needs.
    """

    def __init__(self, features=16, width=8, rule=0, live=None):
        super().__init__()
        self.d_latent = features
        self.d_in = width
        self.rule = rule
        self.live = features if live is None else live

    def encode(self, x):
        count = x.shape[0]
        latents = torch.zeros(count, self.d_latent)
        chosen = (torch.arange(count) + self.rule) % self.live
        latents[torch.arange(count), chosen] = 1.0 + 0.5 * (x[:, 0] > 0).float()
        return latents


def test_a_coder_is_rebuilt_at_the_size_it_was_trained(tmp_path):
    from stitch.compare import load_coder
    coder = load_coder(runnable(tmp_path / "a", width=8, features=16, k=2))
    assert (coder.d_in, coder.d_latent, coder.k) == (8, 16, 2)


def test_a_rebuilt_coder_carries_its_trained_weights(tmp_path):
    from stitch.compare import load_coder, load_dictionary
    run = runnable(tmp_path / "a")
    coder = load_coder(run)
    directions, _ = load_dictionary(run, drop_dead=False)
    rebuilt = coder.decoder.weight / coder.decoder.weight.norm(dim=0, keepdim=True)
    assert torch.allclose(rebuilt, directions, atol=1e-5)


def test_a_run_without_parameters_cannot_be_rebuilt(tmp_path):
    from stitch.compare import load_coder
    run = runnable(tmp_path / "a")
    (run / "params.json").unlink()
    with pytest.raises(FileNotFoundError, match="params.json"):
        load_coder(run)


def test_k_is_derived_when_only_the_fraction_was_recorded(tmp_path):
    """Older runs recorded the fraction and left k null, as the config does."""
    from stitch.compare import load_coder
    run = runnable(tmp_path / "a", width=8, features=16, k=2)
    params(run, **{"coder.sparsity.k": None, "coder.sparsity.k_frac": 0.25})
    assert load_coder(run).k == 2


# ----------------------------------------------------------------------
# the correlation itself
# ----------------------------------------------------------------------

def test_a_coder_correlates_perfectly_with_itself():
    from stitch.compare import firing_correlation
    coder = Fires()
    out = firing_correlation(coder, coder, activation_stream(), "A@add_12",
                             tokens=640)
    live = out["rate_a"] > 0
    assert torch.allclose(out["correlation"].diagonal()[live],
                          torch.ones(int(live.sum())), atol=1e-4)


def test_a_shifted_coder_correlates_off_the_diagonal():
    """Feature i of one is feature i+1 of the other, which the weights cannot
    see because nothing about the directions moved."""
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(rule=0), Fires(rule=1), activation_stream(),
                             "A@add_12", tokens=640)
    scores = out["correlation"]
    assert scores.diagonal().max() < 0.5
    assert scores[0, 1] == pytest.approx(1.0, abs=1e-4)


def test_the_rates_are_shares_of_the_tokens_read():
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                             tokens=640)
    assert out["tokens"] == 640
    assert float(out["rate_a"].sum()) == pytest.approx(1.0, abs=1e-5)


def test_the_pass_stops_at_its_token_count():
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(batches=99),
                             "A@add_12", tokens=128)
    assert out["tokens"] == 128


def test_a_stream_shorter_than_the_request_is_used_in_full():
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(batches=2),
                             "A@add_12", tokens=10_000)
    assert out["tokens"] == 128


def test_an_empty_stream_raises_for_the_correlation():
    from stitch.compare import firing_correlation
    with pytest.raises(ValueError, match="no batches"):
        firing_correlation(Fires(), Fires(), iter([]), "A@add_12", tokens=100)


def test_coders_reading_different_widths_cannot_be_fed_together():
    """They would need different tokens, and the whole reading is that both saw
    the same ones."""
    from stitch.compare import firing_correlation
    with pytest.raises(ValueError, match="different widths"):
        firing_correlation(Fires(width=8), Fires(width=16),
                           activation_stream(), "A@add_12", tokens=128)


def test_a_feature_that_never_fires_correlates_with_nothing():
    """Zero rather than a division by its own absent variance."""
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(features=32, live=16),
                             Fires(features=32, live=16),
                             activation_stream(), "A@add_12", tokens=640)
    silent = out["rate_a"] == 0
    assert silent.any()
    assert float(out["correlation"][silent].abs().max()) == 0.0


def test_the_binary_reading_ignores_how_hard_a_feature_fired():
    """The values reading sees the strength, the binary one only the fact."""
    from stitch.compare import firing_correlation
    shared = dict(batches=20, size=64)
    values = firing_correlation(Fires(), Fires(rule=1),
                                activation_stream(**shared), "A@add_12",
                                tokens=640)["correlation"]
    binary = firing_correlation(Fires(), Fires(rule=1),
                                activation_stream(**shared), "A@add_12",
                                tokens=640, binary=True)["correlation"]
    assert not torch.allclose(values, binary, atol=1e-6)
    assert binary[0, 1] == pytest.approx(1.0, abs=1e-4)


def test_the_floor_destroys_the_correspondence_and_keeps_the_rates():
    """Shuffling one side within the batch removes which token each firing
    belonged to and nothing else, so a perfect match collapses."""
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                             tokens=640, null=True)
    assert out["correlation"].diagonal().max() > 0.99
    assert out["null"].diagonal().max() < 0.5


def test_the_floor_is_measured_in_the_same_pass():
    """One traversal, so the backbone runs once rather than twice."""
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                             tokens=640, null=True)
    assert set(out) == {"correlation", "rate_a", "rate_b", "tokens", "null"}


def test_no_floor_is_measured_when_it_is_not_asked_for():
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                             tokens=640, null=False)
    assert "null" not in out


# ----------------------------------------------------------------------
# reading a matrix that is already built
# ----------------------------------------------------------------------

def test_a_score_matrix_reads_the_same_way_as_directions():
    """The firing matrix arrives built, so these take it rather than building
    one. They must agree with the weight readings on the same numbers."""
    from stitch.compare import scores_similarity, similarity
    a, b = unit(16, 24, seed=0), unit(16, 24, seed=1)
    assert scores_similarity(a.T @ b)["mean"] == pytest.approx(
        similarity(a, b)["mean"])


def test_a_score_matrix_pairs_the_same_way_as_directions():
    from stitch.compare import scores_assigned_similarity
    from stitch.compare import assigned_similarity
    a, b = unit(16, 24, seed=0), unit(16, 24, seed=1)
    assert scores_assigned_similarity(a.T @ b)["assigned_mean"] == pytest.approx(
        assigned_similarity(a, b)["assigned_mean"])


def test_an_empty_score_matrix_raises():
    from stitch.compare import scores_similarity
    with pytest.raises(ValueError, match="empty dictionary"):
        scores_similarity(torch.zeros(0, 0))


def test_a_pairing_can_be_read_in_another_matrix():
    """The question the weight pairing cannot answer about itself."""
    from stitch.compare import along_pairing
    scores = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    rows, columns = torch.tensor([0, 1]), torch.tensor([1, 0])
    assert along_pairing(scores, rows, columns).tolist() == [
        pytest.approx(0.9), pytest.approx(0.8)]


def test_the_pairing_comes_back_when_it_is_asked_for():
    """So that a second reading can use it without solving the assignment
    again, which is the slow half."""
    from stitch.compare import assigned_similarity
    a, b = unit(16, 24, seed=0), unit(16, 24, seed=1)
    out = assigned_similarity(a, b, with_pairing=True)
    assert out["assigned_rows"].numel() == 24
    assert sorted(out["assigned_columns"].tolist()) == list(range(24))


def test_the_pairing_is_absent_unless_asked_for():
    from stitch.compare import assigned_similarity
    a, b = unit(16, 24, seed=0), unit(16, 24, seed=1)
    assert "assigned_rows" not in assigned_similarity(a, b)


def test_the_pairing_is_never_written_out(tmp_path):
    """It is tensors, and twelve thousand of them per pair."""
    import json
    from stitch.compare import write_comparison
    record = {"a": "x", "b": "y", "mean": 0.5,
              "encoder_assigned_rows": torch.arange(4),
              "encoder_assigned_columns": torch.arange(4),
              "firing_histogram": [0.5, 0.5]}
    out = tmp_path / "c.json"
    write_comparison([record], {"random": 0.1}, out)
    written = json.loads(out.read_text())["pairs"][0]
    assert "encoder_assigned_rows" not in written
    assert "firing_histogram" not in written
    assert written["mean"] == 0.5


# ----------------------------------------------------------------------
# the pair-level reading
# ----------------------------------------------------------------------

def test_a_firing_comparison_carries_its_own_floor(tmp_path):
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    b = runnable(tmp_path / "b", seed=1)
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640)
    assert "firing_mean" in record
    assert "firing_null_mean" in record
    assert "firing_assigned_mean" in record
    assert record["firing_tokens"] == 640


def test_a_firing_comparison_can_skip_its_floor(tmp_path):
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    b = runnable(tmp_path / "b", seed=1)
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                            null=False)
    assert not any(key.startswith("firing_null") for key in record)


def test_a_firing_comparison_reads_a_given_pairing(tmp_path):
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    b = runnable(tmp_path / "b", seed=1)
    pairing = (torch.arange(16), torch.arange(16))
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                            pairing=pairing)
    assert "firing_along_weights" in record
    assert -1.0 <= record["firing_along_weights"] <= 1.0


def test_a_firing_comparison_without_a_pairing_says_nothing_about_one(tmp_path):
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    b = runnable(tmp_path / "b", seed=1)
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640)
    assert "firing_along_weights" not in record


def test_a_coder_compared_with_itself_fires_identically(tmp_path):
    """The ceiling the reading has to reach, since a coder and its own copy
    cannot respond to different inputs."""
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    import shutil
    shutil.copytree(a, tmp_path / "b")
    record = compare_firing(a, tmp_path / "b", activation_stream(),
                            "A@add_12", tokens=640, null=False)
    assert record["firing_mean"] > 0.99


# ----------------------------------------------------------------------
# each coder in its own units
#
# The scalars are measured from the opening tokens of a shuffled training
# loader and that shuffle is seeded, so two runs differing only by seed can
# record different ones. A shared stream has one set of scalars and the coders
# do not, so the scaling cannot happen in the stream. These pin that it
# happens per coder instead, and that nothing silently uses one run's units
# for another run's coder.
# ----------------------------------------------------------------------

def scaled_run(directory: Path, scale: float, **kwargs) -> Path:
    """A run whose recorded scale is whatever the test needs it to be."""
    import json
    run = runnable(directory, **kwargs)
    (run / "artifacts" / "scales.json").write_text(
        json.dumps({"A@add_12": scale}))
    return run


class Threshold(torch.nn.Module):
    """Fires feature zero only on tokens whose first entry clears a bar.

    Scale-sensitive on purpose: the same tokens at a different scale cross the
    bar a different number of times, so a coder handed the wrong units gives a
    visibly different answer rather than a subtly wrong one.
    """

    def __init__(self, bar=1.0, features=4, width=8):
        super().__init__()
        self.d_latent = features
        self.d_in = width
        self.bar = bar

    def encode(self, x):
        latents = torch.zeros(x.shape[0], self.d_latent)
        latents[:, 0] = (x[:, 0] > self.bar).float()
        latents[:, 1] = (x[:, 1] > self.bar).float()
        return latents


def test_the_scale_reaches_the_coder():
    """Doubling a coder's scale changes what it fires on, which is the whole
    reason the units have to be its own."""
    from stitch.compare import firing_correlation
    plain = firing_correlation(Threshold(), Threshold(), activation_stream(),
                               "A@add_12", tokens=640)
    scaled = firing_correlation(Threshold(), Threshold(), activation_stream(),
                                "A@add_12", tokens=640, scale_a=4.0, scale_b=4.0)
    assert float(plain["rate_a"][0]) != pytest.approx(float(scaled["rate_a"][0]))


def test_the_two_coders_can_be_given_different_scales():
    """Which is the case the shared stream cannot serve by scaling itself."""
    from stitch.compare import firing_correlation
    out = firing_correlation(Threshold(), Threshold(), activation_stream(),
                             "A@add_12", tokens=640, scale_a=1.0, scale_b=4.0)
    assert float(out["rate_a"][0]) != pytest.approx(float(out["rate_b"][0]))


def test_matching_scales_leave_the_two_sides_agreeing():
    from stitch.compare import firing_correlation
    out = firing_correlation(Threshold(), Threshold(), activation_stream(),
                             "A@add_12", tokens=640, scale_a=2.0, scale_b=2.0)
    assert float(out["rate_a"][0]) == pytest.approx(float(out["rate_b"][0]))


def test_each_run_supplies_its_own_scale(tmp_path):
    """The record says which scale each coder was given, so a comparison can
    be checked after the fact rather than trusted."""
    from stitch.compare import compare_firing
    a = scaled_run(tmp_path / "a", 1.5, seed=0)
    b = scaled_run(tmp_path / "b", 2.5, seed=1)
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                            null=False)
    assert record["firing_scale_a"] == pytest.approx(1.5)
    assert record["firing_scale_b"] == pytest.approx(2.5)


def test_a_run_without_recorded_scales_stops_the_comparison(tmp_path):
    """Rather than defaulting to one and comparing a coder against tokens in
    units it never saw."""
    from stitch.compare import compare_firing
    a = scaled_run(tmp_path / "a", 1.5, seed=0)
    b = runnable(tmp_path / "b", seed=1)
    (b / "artifacts" / "scales.json").unlink()
    with pytest.raises(FileNotFoundError, match="scales.json"):
        compare_firing(a, b, activation_stream(), "A@add_12", tokens=640)


# ----------------------------------------------------------------------
# the firing figures' material
#
# Taken out of the correlation matrix during the pass that built it, rather
# than by running the pass again.
# ----------------------------------------------------------------------

def test_the_detail_comes_out_of_the_matrix():
    from stitch.compare import detail_from_scores
    scores = torch.rand(20, 20)
    rows, columns = torch.arange(20), torch.arange(20)
    rates = torch.rand(20)
    out = detail_from_scores(scores, rows, columns, rates, rates,
                             squares=10, ribbons=5, block=6)
    assert len(out["squares"]) == 10
    assert len(out["pairs"]) == 5
    assert len(out["block"]) == 6 and len(out["block"][0]) == 6
    assert out["features"] == 20


def test_the_firing_detail_carries_every_feature_and_an_even_sample():
    from stitch.compare import detail_from_scores
    scores = torch.rand(30, 30, generator=torch.Generator().manual_seed(0))
    rows = torch.arange(30)
    columns = torch.randperm(30, generator=torch.Generator().manual_seed(1))
    rates = torch.rand(30)
    out = detail_from_scores(scores, rows, columns, rates, rates, squares=7)
    assert torch.equal(torch.tensor(out["full"]), scores[rows, columns])
    taken = torch.linspace(0, 29, 7).round().long().tolist()
    assert out["squares"] == [out["full"][index] for index in taken]


def test_the_detail_block_carries_the_pairing_on_its_diagonal():
    """What the matrix figure relies on, for the firing reading as for the
    weight one."""
    from stitch.compare import detail_from_scores
    scores = torch.full((12, 12), 0.1)
    order = torch.tensor([3, 7, 1, 9, 5, 0, 2, 4, 6, 8, 10, 11])
    scores[torch.arange(12), order] = 0.95
    rates = torch.linspace(1.0, 0.1, 12)
    block = torch.tensor(detail_from_scores(
        scores, torch.arange(12), order, rates, rates, block=12)["block"])
    assert torch.allclose(block.diagonal(), torch.full((12,), 0.95), atol=1e-6)


def test_the_detail_is_asked_for_rather_than_always_built(tmp_path):
    from stitch.compare import compare_firing
    a = scaled_run(tmp_path / "a", 1.0, seed=0)
    b = scaled_run(tmp_path / "b", 1.0, seed=1)
    plain = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                           null=False)
    kept = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                          null=False, keep_detail=True)
    assert "firing_detail" not in plain
    assert set(kept["firing_detail"]) == {"full", "squares", "pairs", "block", "features"}


def test_the_pairing_is_not_left_in_the_record(tmp_path):
    """It is tensors. Asking for the detail must not smuggle them through."""
    from stitch.compare import compare_firing
    a = scaled_run(tmp_path / "a", 1.0, seed=0)
    b = scaled_run(tmp_path / "b", 1.0, seed=1)
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                            null=False, keep_detail=True)
    assert "firing_assigned_rows" not in record
    assert "firing_assigned_columns" not in record


def test_the_detail_is_never_written_out(tmp_path):
    import json
    from stitch.compare import write_comparison
    record = {"a": "x", "b": "y", "firing_mean": 0.5,
              "firing_detail": {"block": [[1.0]]},
              "firing_assigned_rows": torch.arange(4)}
    out = tmp_path / "c.json"
    write_comparison([record], {"random": 0.1}, out)
    written = json.loads(out.read_text())["pairs"][0]
    assert "firing_detail" not in written
    assert "firing_assigned_rows" not in written
    assert written["firing_mean"] == 0.5


# ----------------------------------------------------------------------
# which depth is being compared
#
# A training configuration names one depth and the grid overrides it per run,
# so the file on disk says nothing reliable about where a given set of runs
# trained. Every layer in the model is the same width, so a comparison pointed
# at the wrong depth runs and produces numbers that look like an answer. The
# depth is therefore taken from the runs.
# ----------------------------------------------------------------------

def at_layer(directory: Path, *layers: str, **kwargs) -> Path:
    """A run whose recorded scales name these layers, in this order."""
    import json
    run = runnable(directory, **kwargs)
    (run / "artifacts" / "scales.json").write_text(
        json.dumps({layer: 1.0 for layer in layers}))
    return run


def test_the_layer_comes_from_the_runs(tmp_path):
    from stitch.compare import source_layer
    runs = [at_layer(tmp_path / "a", "A@add_4", seed=0),
            at_layer(tmp_path / "b", "A@add_4", seed=1)]
    assert source_layer(runs) == "A@add_4"


def test_a_cross_model_run_reads_the_first_layer_it_recorded(tmp_path):
    """It reconstructs the second and reads the first."""
    from stitch.compare import source_layer
    runs = [at_layer(tmp_path / "a", "A@add_20", seed=0),
            at_layer(tmp_path / "b", "A@add_20", "B@add_20", seed=1)]
    assert source_layer(runs) == "A@add_20"


def test_runs_from_two_depths_are_refused(tmp_path):
    """The failure this exists to prevent: it would otherwise run, because
    every depth in the model is the same width."""
    from stitch.compare import source_layer
    runs = [at_layer(tmp_path / "a", "A@add_4", seed=0),
            at_layer(tmp_path / "b", "A@add_12", seed=1)]
    with pytest.raises(ValueError, match="same layer"):
        source_layer(runs)


def test_the_refusal_says_which_depths_it_found(tmp_path):
    from stitch.compare import source_layer
    runs = [at_layer(tmp_path / "a", "A@add_4", seed=0),
            at_layer(tmp_path / "b", "A@add_12", seed=1)]
    with pytest.raises(ValueError) as caught:
        source_layer(runs)
    assert "A@add_4" in str(caught.value) and "A@add_12" in str(caught.value)


def test_no_runs_have_no_layer():
    from stitch.compare import source_layer
    with pytest.raises(ValueError, match="no runs"):
        source_layer([])


def test_a_run_with_no_recorded_scales_cannot_supply_a_layer(tmp_path):
    from stitch.compare import source_layer
    run = runnable(tmp_path / "a", seed=0)
    (run / "artifacts" / "scales.json").unlink()
    with pytest.raises(FileNotFoundError, match="scales.json"):
        source_layer([run])


def test_a_run_recording_no_layers_is_refused(tmp_path):
    from stitch.compare import source_layer
    import json
    run = runnable(tmp_path / "a", seed=0)
    (run / "artifacts" / "scales.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="no layers"):
        source_layer([run])


# ----------------------------------------------------------------------
# a ceiling per objective
#
# How alike two dictionaries are when nothing about the task changed is a
# property of one objective, and two objectives need not agree on it. Pooling
# their seed pairs gives a mean neither has, and reports the distance between
# them as though it were seed noise.
# ----------------------------------------------------------------------

def seed_pair(group: str, name: str, left: int, right: int, value: float) -> dict:
    return {"a": f"{name}-s{left}-a", "b": f"{name}-s{right}-b",
            "a_group": group, "b_group": group, "mean": value}


def test_each_objective_gets_its_own_ceiling():
    records = [seed_pair("g1", "case1-main-x16-topk", 0, 1, 0.36),
               seed_pair("g1", "case1-main-x16-topk", 0, 2, 0.38),
               seed_pair("g2", "case2-main-x16-topk", 0, 1, 0.42),
               seed_pair("g2", "case2-main-x16-topk", 0, 2, 0.44),
               {"a": "case1-main-x16-topk-s0-a", "b": "case2-main-x16-topk-s0-c",
                "a_group": "g1", "b_group": "g2", "mean": 0.20}]
    summary = summarise(records)
    assert set(summary["within"]) == {"case1-main-x16-topk", "case2-main-x16-topk"}
    assert summary["within"]["case1-main-x16-topk"]["mean"] == pytest.approx(0.37)
    assert summary["within"]["case2-main-x16-topk"]["mean"] == pytest.approx(0.43)


def test_the_ceilings_are_not_pooled_into_one():
    """The number this change exists to remove: 0.40 is a mean neither
    objective has, and its spread is the gap between them."""
    records = [seed_pair("g1", "case1-main-x16-topk", 0, 1, 0.36),
               seed_pair("g2", "case2-main-x16-topk", 0, 1, 0.44)]
    summary = summarise(records)
    assert "mean" not in summary["within"]
    assert [entry["n"] for entry in summary["within"].values()] == [1, 1]


def test_the_measurement_is_placed_against_each_ceiling():
    records = [seed_pair("g1", "case1-main-x16-topk", 0, 1, 0.50),
               seed_pair("g2", "case2-main-x16-topk", 0, 1, 0.90),
               {"a": "case1-main-x16-topk-s0-a", "b": "case2-main-x16-topk-s0-c",
                "a_group": "g1", "b_group": "g2", "mean": 0.30}]
    summary = summarise(records, baseline={"mean": 0.10})
    assert summary["within"]["case1-main-x16-topk"]["position"] == pytest.approx(0.5)
    assert summary["within"]["case2-main-x16-topk"]["position"] == pytest.approx(0.25)


def test_one_objective_alone_still_has_its_ceiling():
    """Seed repeats before there is anything to compare them against."""
    summary = summarise([seed_pair("g1", "case1-main-x16-topk", 0, 1, 0.40)])
    assert summary["within"]["case1-main-x16-topk"]["mean"] == pytest.approx(0.40)
    assert summary["across"] == {"n": 0}


def test_two_objectives_sharing_a_name_stay_apart():
    """Two depths of one objective read as one group by name, and the
    recorded groups are what keep them separate."""
    records = [seed_pair("shallow", "case1-main-x16-topk", 0, 1, 0.30),
               seed_pair("deep", "case1-main-x16-topk", 0, 1, 0.70)]
    summary = summarise(records)
    assert len(summary["within"]) == 2
    assert all("case1-main-x16-topk (" in name for name in summary["within"])

# ----------------------------------------------------------------------
# soft matching
#
# The soft matching score of Khosla and Williams: the best weighted total over
# transport plans that give every feature on each side the same share, solved
# exactly. Checked against an independent linear program solver, against the
# one-to-one pairing where the two must agree, and against cases whose answer
# is known by construction.
# ----------------------------------------------------------------------

def linear_program_score(scores):
    """The same optimum from a general linear program solver, built directly
    from the definition: a different solver reaching the same number."""
    import numpy as np
    from scipy.optimize import linprog
    matrix = scores.double().numpy()
    rows, columns = matrix.shape
    equalities, targets = [], []
    for row in range(rows):
        line = np.zeros((rows, columns))
        line[row, :] = 1
        equalities.append(line.ravel())
        targets.append(1 / rows)
    for column in range(columns):
        line = np.zeros((rows, columns))
        line[:, column] = 1
        equalities.append(line.ravel())
        targets.append(1 / columns)
    # Held to tolerances far tighter than its defaults, so it pins the optimum
    # to the precision the comparison below asks for.
    solved = linprog(-matrix.ravel(), A_eq=np.array(equalities), b_eq=targets,
                     bounds=(0, None), method="highs",
                     options={"primal_feasibility_tolerance": 1e-10,
                              "dual_feasibility_tolerance": 1e-10})
    assert solved.success
    return -solved.fun


def test_the_soft_matching_score_is_the_linear_program_optimum():
    """Both solvers are handed the same matrix, so they agree to 1e-9."""
    from stitch.compare import scores_soft_similarity
    for features_a, features_b, seed in ((12, 12, 0), (12, 9, 1), (7, 11, 2)):
        scores = unit(6, features_a, seed=seed).T @ unit(6, features_b, seed=seed + 10)
        assert scores_soft_similarity(scores)["soft_mean"] == pytest.approx(
            linear_program_score(scores), abs=1e-9)


def test_the_soft_plan_gives_every_feature_its_share():
    from stitch.compare import soft_plan
    scores = unit(6, 12, seed=0).T @ unit(6, 9, seed=1)
    rows, columns, weights = soft_plan(scores)
    out_a = torch.zeros(12, dtype=torch.float64).index_add_(0, rows, weights)
    out_b = torch.zeros(9, dtype=torch.float64).index_add_(0, columns, weights)
    assert torch.allclose(out_a, torch.full((12,), 1 / 12, dtype=torch.float64))
    assert torch.allclose(out_b, torch.full((9,), 1 / 9, dtype=torch.float64))
    assert bool((weights > 0).all())


def test_soft_matching_equals_the_one_to_one_pairing_at_equal_sizes():
    """Equal sizes: the best plan is a one-to-one pairing, so the score is
    the one-to-one pairing's mean. Not special-cased; the program finds it.
    Agreement to single precision, the precision the one-to-one mean is
    taken in."""
    from stitch.compare import assigned_similarity, soft_plan, soft_similarity
    a, b = unit(16, 40, seed=0), unit(16, 40, seed=1)
    assert soft_similarity(a, b)["soft_mean"] == pytest.approx(
        assigned_similarity(a, b)["assigned_mean"], abs=1e-6)
    rows, _, _ = soft_plan(a.T @ b)
    assert rows.numel() == 40


def test_soft_matching_differs_from_the_one_to_one_pairing_at_unequal_sizes():
    """Unequal sizes: every feature of the larger side carries weight, where
    the one-to-one pairing leaves the surplus unpaired."""
    from stitch.compare import assigned_similarity, soft_plan, soft_similarity
    a, b = unit(16, 40, seed=0), unit(16, 37, seed=1)
    rows, columns, _ = soft_plan(a.T @ b)
    assert set(rows.tolist()) == set(range(40))
    assert set(columns.tolist()) == set(range(37))
    assert soft_similarity(a, b)["soft_mean"] != pytest.approx(
        assigned_similarity(a, b)["assigned_mean"], abs=1e-6)


def test_a_dictionary_soft_matches_itself_and_its_shuffle_perfectly():
    from stitch.compare import soft_similarity
    a = unit(64, 32)
    shuffled = a[:, torch.randperm(32, generator=torch.Generator().manual_seed(3))]
    for other in (a, shuffled):
        out = soft_similarity(a, other)
        assert out["soft_mean"] == pytest.approx(1.0, abs=1e-6)
        assert out["soft_matched"] == 1.0


def test_soft_matching_is_symmetric():
    """Solved over the matrix and over its transpose, the same numbers.
    Building b.T @ a separately would round differently from a.T @ b, which
    tests the matrix product and not the matching."""
    from stitch.compare import scores_soft_similarity
    scores = unit(16, 30, seed=0).T @ unit(16, 22, seed=1)
    forward = scores_soft_similarity(scores)
    backward = scores_soft_similarity(scores.T.contiguous())
    assert forward["soft_mean"] == pytest.approx(backward["soft_mean"], abs=1e-12)
    assert forward["soft_features"] == backward["soft_features"] == 52


def test_soft_matching_does_not_depend_on_order():
    """The same scores with their columns reordered. Reordering the
    directions and rebuilding the product would round differently."""
    from stitch.compare import scores_soft_similarity
    scores = unit(16, 30, seed=0).T @ unit(16, 25, seed=1)
    order = torch.randperm(25, generator=torch.Generator().manual_seed(5))
    assert scores_soft_similarity(scores)["soft_mean"] == pytest.approx(
        scores_soft_similarity(scores[:, order].contiguous())["soft_mean"], abs=1e-12)


def test_soft_matching_never_beats_the_best_match():
    """Every feature's score is a weighted average of its scores, which is
    never above its best one."""
    from stitch.compare import soft_similarity
    a, b = unit(16, 30, seed=0), unit(16, 24, seed=1)
    best = similarity(a, b)
    assert soft_similarity(a, b)["soft_mean"] <= min(best["mean_a_to_b"],
                                                     best["mean_b_to_a"]) + 1e-9


def test_every_feature_score_averages_to_the_soft_matching_score():
    """Over either side alone the per-feature scores average to the score, so
    the distribution over both sides has the score as its mean."""
    from stitch.compare import bin_centres, soft_similarity
    a, b = unit(16, 30, seed=0), unit(16, 24, seed=1)
    out = soft_similarity(a, b, keep_distribution=True)
    centres = torch.tensor(bin_centres())
    shape = torch.tensor(out["soft_histogram"])
    assert float((centres * shape).sum()) == pytest.approx(out["soft_mean"], abs=0.01)
    assert sum(out["soft_histogram"]) == pytest.approx(1.0)


def test_a_soft_matching_that_is_not_shown_optimal_raises(monkeypatch):
    import stitch.compare as compare
    monkeypatch.setattr(compare, "SOFT_ITERATIONS", 1)
    scores = unit(16, 60, seed=0).T @ unit(16, 50, seed=1)
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="optimality"):
        compare.soft_plan(scores)


def test_the_soft_plan_leaves_the_scores_alone():
    from stitch.compare import soft_plan
    for dtype in (torch.float32, torch.float64):
        scores = (unit(16, 20, seed=0).T @ unit(16, 18, seed=1)).to(dtype)
        kept = scores.clone()
        soft_plan(scores)
        assert torch.equal(scores, kept)


def test_an_empty_dictionary_raises_for_soft_matching():
    from stitch.compare import scores_soft_similarity, soft_similarity
    with pytest.raises(ValueError, match="empty"):
        scores_soft_similarity(torch.empty(0, 4))
    with pytest.raises(ValueError, match="empty"):
        soft_similarity(unit(8, 4), torch.empty(8, 0))


def test_mismatched_widths_raise_for_soft_matching():
    from stitch.compare import soft_similarity
    with pytest.raises(ValueError, match="different widths"):
        soft_similarity(unit(16, 8), unit(12, 8))


def test_the_random_floor_carries_soft_matching_when_asked():
    out = random_baseline(32, 40, trials=2, soft=True, keep_distribution=True)
    assert 0.0 < out["soft_mean"] < out["mean"]
    assert sum(out["soft_histogram"]) == pytest.approx(1.0)
    assert not any(key.startswith("soft_") for key in random_baseline(32, 40, trials=1))


def test_the_soft_floor_leaves_every_other_floor_number_alone():
    plain = random_baseline(32, 40, trials=2, assign=True, keep_distribution=True)
    soft = random_baseline(32, 40, trials=2, assign=True, keep_distribution=True,
                           soft=True)
    for key, value in plain.items():
        assert soft[key] == value


def test_the_soft_floor_at_equal_sizes_is_the_one_to_one_floor():
    out = random_baseline(32, 40, trials=2, assign=True, soft=True)
    assert out["soft_mean"] == pytest.approx(out["assigned_mean"], abs=1e-6)


def test_a_comparison_soft_matches_both_sides_when_asked(tmp_path):
    from stitch.compare import soft_similarity
    decoder_a, decoder_b = unit(16, 32, seed=0), unit(16, 32, seed=1)
    encoder_a, encoder_b = unit(16, 32, seed=2), unit(16, 32, seed=3)
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", decoder_a,
                  encoder=encoder_a.T.clone())
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", decoder_b,
                  encoder=encoder_b.T.clone())
    record = compare_runs(a, b, soft=True)
    # Loading normalises the directions again in single precision, so the two
    # agree to that precision.
    assert record["soft_mean"] == pytest.approx(
        soft_similarity(decoder_a, decoder_b)["soft_mean"], abs=1e-6)
    assert record["encoder_soft_mean"] == pytest.approx(
        soft_similarity(encoder_a, encoder_b)["soft_mean"], abs=1e-6)
    assert not any("soft" in key for key in compare_runs(a, b))


def test_soft_matching_drops_dead_features_first(tmp_path):
    """The weight readings compare live features only, so a run with dead
    features is soft matched at the live size, which is then unequal."""
    silence = torch.zeros(32, dtype=torch.long)
    silence[:4] = 10 ** 9
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0),
                  silence=silence)
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    record = compare_runs(a, b, soft=True)
    assert record["soft_features"] == record["a_kept"] + record["b_kept"]
    assert record["a_kept"] < record["b_kept"]


def test_the_soft_distributions_are_not_written_out(tmp_path):
    import json
    a = write_run(tmp_path / "case1-main-x16-topk-s0-aaaaaa", unit(16, 32, seed=0))
    b = write_run(tmp_path / "case1-main-x16-topk-s1-bbbbbb", unit(16, 32, seed=1))
    records = [compare_runs(a, b, keep_distribution=True, soft=True)]
    out = tmp_path / "comparison.json"
    write_comparison(records, summarise(records), out)
    written = json.loads(out.read_text())["pairs"][0]
    assert "soft_histogram" not in written and "encoder_soft_histogram" not in written
    assert "soft_mean" in written and "encoder_soft_mean" in written


def test_a_firing_comparison_soft_matches_the_correlations_and_the_floor(tmp_path):
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    b = runnable(tmp_path / "b", seed=1)
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                            soft=True)
    for key in ("firing_soft_mean", "firing_null_soft_mean"):
        assert key in record
    # Both coders keep every feature on the firing reading, so the sizes are
    # equal and the score is the one-to-one pairing's.
    assert record["firing_soft_mean"] == pytest.approx(
        record["firing_assigned_mean"], abs=1e-6)
    assert record["firing_null_soft_mean"] == pytest.approx(
        record["firing_null_assigned_mean"], abs=1e-6)
    plain = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640)
    assert not any("soft" in key for key in plain)


def test_a_coder_soft_matches_its_own_copy_perfectly_on_firing(tmp_path):
    import shutil
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    shutil.copytree(a, tmp_path / "b")
    record = compare_firing(a, tmp_path / "b", activation_stream(), "A@add_12",
                            tokens=640, null=False, soft=True)
    assert record["firing_soft_mean"] == pytest.approx(
        record["firing_assigned_mean"], abs=1e-6)


# ----------------------------------------------------------------------
# linear CKA
# ----------------------------------------------------------------------

def song_reference(x, y):
    """Song et al.'s unbiased HSIC, written out from the paper in double
    precision, independent of the library."""
    x, y = x.to(torch.float64), y.to(torch.float64)
    m = x.shape[0]
    k, l = x @ x.T, y @ y.T
    k.fill_diagonal_(0)
    l.fill_diagonal_(0)
    one = torch.ones(m, dtype=torch.float64)
    return float((torch.trace(k @ l)
                  + (one @ k @ one) * (one @ l @ one) / ((m - 1) * (m - 2))
                  - 2 / (m - 2) * (one @ k @ l @ one)) / (m * (m - 3)))


def sparse_codes(tokens, features, active, seed, shared=None, noise=0.7):
    """Codes shaped like a TopK coder's: a few non-negative features per token.
    Given ``shared``, a second dictionary's codes that partly track the first."""
    generator = torch.Generator().manual_seed(seed)
    pre = torch.randn(tokens, features, generator=generator, dtype=torch.float64)
    if shared is not None:
        pre = shared + noise * pre
    values, chosen = pre.topk(active, dim=1)
    codes = torch.zeros(tokens, features, dtype=torch.float64)
    codes.scatter_(1, chosen, values.clamp_min(0) * 3)
    return codes, pre


class Permuted(torch.nn.Module):
    """Another coder's codes with the features in a different order."""

    def __init__(self, inner, order):
        super().__init__()
        self.inner, self.order = inner, order
        self.d_latent, self.d_in = inner.d_latent, inner.d_in

    def encode(self, x):
        return self.inner.encode(x)[:, self.order]


class Silent(torch.nn.Module):
    """A coder that never fires."""

    def __init__(self, features=16, width=8):
        super().__init__()
        self.d_latent, self.d_in = features, width

    def encode(self, x):
        return torch.zeros(x.shape[0], self.d_latent)


def test_song_hsic_is_song_s_formula_exactly():
    """Small integer codes keep every single-precision product exact, so the
    library's estimate must equal the formula written out from the paper."""
    from stitch.compare import song_hsic
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(0, 4, (40, 12), generator=generator).to(torch.float64)
    y = torch.randint(0, 4, (40, 9), generator=generator).to(torch.float64)
    assert float(song_hsic(x, y)) == pytest.approx(song_reference(x, y), rel=1e-12)
    assert float(song_hsic(x, x)) == pytest.approx(song_reference(x, x), rel=1e-12)


def test_song_hsic_keeps_double_precision_on_sparse_codes():
    """Products in single precision, sums in double: the estimate agrees with
    one computed wholly in double to far beyond any difference that matters."""
    from stitch.compare import song_hsic
    a, shared = sparse_codes(512, 256, 4, seed=0)
    b, _ = sparse_codes(512, 256, 4, seed=1, shared=shared)
    assert float(song_hsic(a, b)) == pytest.approx(song_reference(a, b), rel=1e-6)


def test_song_cka_does_not_depend_on_the_number_of_tokens():
    """Unbiased in the tokens: the same two dictionaries give the same CKA
    from few tokens or many, where the plain estimate drifts."""
    from stitch.compare import song_hsic
    values = []
    for tokens in (256, 2048):
        a, shared = sparse_codes(tokens, 256, 4, seed=0)
        b, _ = sparse_codes(tokens, 256, 4, seed=1, shared=shared)
        values.append(float(song_hsic(a, b)
                            / (song_hsic(a, a) * song_hsic(b, b)).sqrt()))
    assert values[0] == pytest.approx(values[1], abs=0.02)


def test_a_coder_has_cka_one_with_itself():
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                             tokens=640, cka=True)
    assert out["cka"] == pytest.approx(1.0, abs=1e-12)


def test_cka_does_not_depend_on_the_order_of_the_features():
    """Nothing fixes the order of a dictionary, and CKA pairs nothing, so
    reordering one side's features leaves it where it was."""
    from stitch.compare import firing_correlation
    order = torch.randperm(16, generator=torch.Generator().manual_seed(0))
    plain = firing_correlation(Fires(), Fires(rule=3), activation_stream(),
                               "A@add_12", tokens=640, cka=True)["cka"]
    reordered = firing_correlation(Fires(), Permuted(Fires(rule=3), order),
                                   activation_stream(), "A@add_12", tokens=640,
                                   cka=True)["cka"]
    assert reordered == pytest.approx(plain, abs=1e-9)
    itself = firing_correlation(Fires(), Permuted(Fires(), order),
                                activation_stream(), "A@add_12", tokens=640,
                                cka=True)["cka"]
    assert itself == pytest.approx(1.0, abs=1e-9)


def test_cka_is_the_library_estimate_summed_over_pieces():
    """The library's streaming CKA: one estimate per piece, summed, then the
    ratio. Rebuilt here from the same codes cut the same way."""
    from stitch.compare import firing_correlation, song_hsic
    a, b = Fires(), Fires(rule=5)
    out = firing_correlation(a, b, activation_stream(batches=4, size=64),
                             "A@add_12", tokens=None, cka=True, cka_chunk=24)
    sums = torch.zeros(3, dtype=torch.float64)
    for batch in activation_stream(batches=4, size=64):
        codes_a, codes_b = a.encode(batch["A@add_12"]), b.encode(batch["A@add_12"])
        for start in range(0, 64, 24):
            piece_a, piece_b = codes_a[start:start + 24], codes_b[start:start + 24]
            sums += torch.stack([song_hsic(piece_a, piece_a),
                                 song_hsic(piece_b, piece_b),
                                 song_hsic(piece_a, piece_b)])
    assert out["cka"] == pytest.approx(float(sums[2] / (sums[0] * sums[1]).sqrt()),
                                       rel=1e-12)


def test_a_piece_too_small_for_the_estimator_is_skipped():
    """Song's estimator divides by the token count less three. A batch of 66
    cut into pieces of 32 leaves a piece of 2, which is left out."""
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(size=66),
                             "A@add_12", tokens=None, cka=True, cka_chunk=32)
    assert out["cka"] == pytest.approx(1.0, abs=1e-12)


def test_the_cka_floor_falls_when_the_correspondence_is_destroyed():
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                             tokens=640, null=True, cka=True)
    assert out["cka"] == pytest.approx(1.0, abs=1e-12)
    assert abs(out["cka_null"]) < 0.2


def test_cka_is_measured_only_when_asked_for():
    from stitch.compare import firing_correlation
    out = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                             tokens=640, null=True, cka=True)
    assert {"cka", "cka_null"} <= set(out)
    alone = firing_correlation(Fires(), Fires(), activation_stream(), "A@add_12",
                               tokens=640, null=False, cka=True)
    assert "cka" in alone and "cka_null" not in alone


def test_cka_refuses_a_coder_that_never_fires():
    from stitch.compare import firing_correlation
    with pytest.raises(ValueError, match="normalise CKA"):
        firing_correlation(Fires(), Silent(), activation_stream(), "A@add_12",
                           tokens=640, cka=True)


def test_a_firing_comparison_records_cka_and_its_floor(tmp_path):
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    b = runnable(tmp_path / "b", seed=1)
    record = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640,
                            cka=True)
    assert -1.0 <= record["firing_cka"] <= 1.0
    assert "firing_null_cka" in record
    plain = compare_firing(a, b, activation_stream(), "A@add_12", tokens=640)
    assert not any("cka" in key for key in plain)


def test_a_coder_has_cka_one_with_its_own_copy(tmp_path):
    import shutil
    from stitch.compare import compare_firing
    a = runnable(tmp_path / "a", seed=0)
    shutil.copytree(a, tmp_path / "b")
    record = compare_firing(a, tmp_path / "b", activation_stream(), "A@add_12",
                            tokens=640, null=False, cka=True)
    assert record["firing_cka"] == pytest.approx(1.0, abs=1e-12)


def test_every_pair_s_value_is_kept_by_kind():
    from stitch.compare import pair_values

    def valued(a, b, value):
        record = banded(a, b, [0.0])
        record["firing_cka"] = value
        return record

    records = [valued("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b", 0.8),
               valued("case1-main-x16-topk-s0-a", "case1-main-x16-topk-s2-c", 0.7),
               valued("case2-main-x16-topk-s0-d", "case2-main-x16-topk-s1-e", 0.6),
               valued("case1-main-x16-topk-s0-a", "case2-main-x16-topk-s0-d", 0.4),
               banded("case1-main-x16-topk-s1-b", "case2-main-x16-topk-s1-e", [0.0])]
    assert pair_values(records, "firing_cka") == {
        "across": [0.4], "case1-main-x16-topk": [0.8, 0.7],
        "case2-main-x16-topk": [0.6]}


def test_cka_reaches_the_summary_as_its_own_chain():
    from stitch.compare import summarise
    records = [{"a": "case1-main-x16-topk-s0-a", "b": "case1-main-x16-topk-s1-b",
                "firing_cka": 0.8},
               {"a": "case1-main-x16-topk-s0-a", "b": "case2-main-x16-topk-s0-c",
                "firing_cka": 0.5}]
    chain = summarise(records, {"mean": 0.1}, key="firing_cka",
                      shape_key="firing_cka_histogram")
    assert chain["across"]["mean"] == pytest.approx(0.5)
    assert chain["within"]["case1-main-x16-topk"]["position"] == pytest.approx(
        (0.5 - 0.1) / (0.8 - 0.1))


# ----------------------------------------------------------------------
# where the figures go
# ----------------------------------------------------------------------

def compare_script():
    """``scripts/compare.py``, loaded as a module."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts" / "compare.py"
    spec = importlib.util.spec_from_file_location("compare_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summary_for_figures(firing: bool = True) -> tuple[dict, list[dict]]:
    """A summary with every chain the figures read, built the way the script
    builds it, from records of two objectives with two seeds each."""
    from stitch.compare import histogram, summarise

    def spread(centre):
        return histogram(torch.linspace(centre - 0.2, centre + 0.2, 200))

    families = ["", "encoder_", "assigned_", "encoder_assigned_", "soft_",
                "encoder_soft_"]
    if firing:
        families += ["firing_", "firing_assigned_", "firing_soft_"]
    names = {"c1": ["case1-main-x16-topk-s0-a", "case1-main-x16-topk-s1-b"],
             "c2": ["case2-main-x16-topk-s0-c", "case2-main-x16-topk-s1-d"]}
    pairs = [(names["c1"][0], names["c1"][1], 0.7), (names["c2"][0], names["c2"][1], 0.6)]
    pairs += [(a, b, 0.4) for a in names["c1"] for b in names["c2"]]

    records = []
    for a, b, centre in pairs:
        record = {"a": a, "b": b}
        for family in families:
            record[f"{family}mean"] = centre
            record[f"{family}histogram"] = spread(centre)
        if firing:
            record["firing_along_weights"] = centre - 0.1
            record["firing_along_weights_histogram"] = spread(centre - 0.1)
            record["firing_cka"] = centre + 0.2
            record["firing_null_cka"] = 0.0
        records.append(record)

    floor = {"mean": 0.1, "histogram": spread(0.1)}
    summary = summarise(records, floor)
    for name, key in [("encoder", "encoder_"), ("assigned", "assigned_"),
                      ("encoder_assigned", "encoder_assigned_"), ("soft", "soft_"),
                      ("encoder_soft", "encoder_soft_")]:
        summary[name] = summarise(records, floor, key=f"{key}mean",
                                  shape_key=f"{key}histogram")
    if firing:
        for name, key in [("firing", "firing_"), ("firing_assigned", "firing_assigned_"),
                          ("firing_soft", "firing_soft_")]:
            summary[name] = summarise(records, floor, key=f"{key}mean",
                                      shape_key=f"{key}histogram")
        summary["firing_along_weights"] = summarise(
            records, None, key="firing_along_weights",
            shape_key="firing_along_weights_histogram")
        summary["firing_cka"] = summarise(records, {"mean": 0.0}, key="firing_cka",
                                          shape_key="firing_cka_histogram")
    return summary, records


def drawn(directory: Path) -> set[str]:
    return {str(path.relative_to(directory)) for path in directory.rglob("*.png")}


CHAIN = {"summary.png", "distributions.png", "position.png", "shares.png"}


def test_the_figures_are_organised_by_way_of_comparing_and_reading(tmp_path):
    pytest.importorskip("matplotlib")
    script = compare_script()
    summary, records = summary_for_figures()
    script._figures(tmp_path, summary, records, [], ["encoder"], True, 0.9, "block 12")

    expected = set()
    for mechanism in ("best_match", "one_to_one", "soft_matching"):
        for reading in ("encoder", "firing"):
            expected |= {f"{mechanism}/{reading}/{name}" for name in CHAIN}
    expected |= {"one_to_one/firing_along_encoder_pairing/distributions.png",
                 "linear_cka/firing/position.png", "linear_cka/firing/pairs.png"}
    assert drawn(tmp_path) == expected


def test_the_decoder_is_drawn_only_when_asked_for(tmp_path):
    """Between the two objectives only the encoder means anything, so the
    decoder appears only under --reading decoder, in place of the encoder."""
    pytest.importorskip("matplotlib")
    script = compare_script()
    summary, records = summary_for_figures()
    script._figures(tmp_path / "encoder", summary, records, [], ["encoder"], True, 0.9, None)
    script._figures(tmp_path / "decoder", summary, records, [], ["decoder"], True, 0.9, None)
    assert not any("decoder" in name for name in drawn(tmp_path / "encoder"))
    assert not any(name.split("/")[1] == "encoder" for name in drawn(tmp_path / "decoder"))
    assert {f"best_match/decoder/{name}" for name in CHAIN} <= drawn(tmp_path / "decoder")


def test_each_weight_folder_draws_its_own_chain(tmp_path):
    """Best match, one-to-one and soft matching each draw from their own
    numbers: the reading picks the chain, the folder names it."""
    pytest.importorskip("matplotlib")
    script = compare_script()
    summary, _ = summary_for_figures()
    assert script._weights(summary, "encoder", "best") is summary["encoder"]
    assert script._weights(summary, "encoder", "assigned") is summary["encoder_assigned"]
    assert script._weights(summary, "encoder", "soft") is summary["encoder_soft"]
    assert script._weights(summary, "decoder", "best") is summary
    assert script._weights(summary, "decoder", "assigned") is summary["assigned"]
    assert script._weights(summary, "decoder", "soft") is summary["soft"]


def test_without_the_firing_there_are_no_firing_folders(tmp_path):
    pytest.importorskip("matplotlib")
    script = compare_script()
    summary, records = summary_for_figures(firing=False)
    script._figures(tmp_path, summary, records, [], ["encoder"], True, 0.9, None)
    names = drawn(tmp_path)
    assert names and not any("firing" in name or "linear_cka" in name for name in names)


def test_without_a_pairing_there_is_no_one_to_one_folder(tmp_path):
    pytest.importorskip("matplotlib")
    script = compare_script()
    summary, records = summary_for_figures()
    script._figures(tmp_path, summary, records, [], ["encoder"], False, 0.9, None)
    assert not any(name.startswith("one_to_one/") for name in drawn(tmp_path))
    assert {f"best_match/encoder/{name}" for name in CHAIN} <= drawn(tmp_path)


def test_a_chain_with_no_floor_draws_only_its_distributions(tmp_path):
    """The reading along the encoder pairing has no floor of its own, so the
    figures that place across between a floor and a ceiling are left out."""
    pytest.importorskip("matplotlib")
    script = compare_script()
    summary, _ = summary_for_figures()
    script._draw_chain(tmp_path, summary["firing_along_weights"], None, 0.9, None)
    assert drawn(tmp_path) == {"distributions.png"}

# ----------------------------------------------------------------------
# several objectives in one comparison
# ----------------------------------------------------------------------

def objective_run(root: Path, objective: str, seed: int, writes: str) -> Path:
    """A runnable run of one objective, reading A and writing into ``writes``."""
    import json
    directory = root / f"{objective}-main-x2-topk-s{seed}-{seed:06x}"
    runnable(directory, seed=seed + 10 * int(objective[-1]))
    layers = ["A@add_12"] if writes == "A@add_12" else ["A@add_12", writes]
    (directory / "artifacts" / "scales.json").write_text(
        json.dumps({layer: 1.0 for layer in layers}))
    params(directory, **{"coder.sparsity.k": 2, "objective": objective,
                         "activations.layers": layers, "train.seed": seed})
    return directory


class StreamSource:
    """Stands in for the backbone: one pass over a fixed stream."""

    def single_pass(self):
        return activation_stream(width=8, batches=6, size=32)


def three_objectives(root: Path) -> None:
    for seed in (0, 1):
        objective_run(root, "case1", seed, "A@add_12")
        objective_run(root, "case2", seed, "B@add_12")
        objective_run(root, "case3", seed, "B@add_12")


def run_compare(monkeypatch, root: Path, pattern: str, out: Path, *extra: str):
    script = compare_script()
    monkeypatch.setattr(script, "_activations", lambda *args, **kwargs: StreamSource())
    script.main(["--runs", str(root / pattern), "--out", str(out), "--firing",
                 "--config", str(root / "unused.yaml"),
                 "--cache-dir", str(root.parent / "cache"), *extra])


def loaded(path: Path) -> dict:
    import json
    return json.loads(path.read_text())


def test_the_layer_a_coder_writes_into_is_the_last_it_recorded(tmp_path):
    from stitch.compare import decoders_comparable, target_layer
    one = objective_run(tmp_path, "case1", 0, "A@add_12")
    two = objective_run(tmp_path, "case2", 0, "B@add_12")
    three = objective_run(tmp_path, "case3", 0, "B@add_12")
    assert target_layer(one) == "A@add_12" and target_layer(two) == "B@add_12"
    assert not decoders_comparable(one, two)
    assert decoders_comparable(two, three)


def test_the_decoder_can_be_left_out_of_a_comparison(tmp_path):
    a = write_run(tmp_path / "a", unit(16, 32, seed=0))
    b = write_run(tmp_path / "b", unit(16, 32, seed=1))
    full = compare_runs(a, b, soft=True)
    encoder_only = compare_runs(a, b, soft=True, decoder=False)
    assert "mean" in full and "assigned_mean" in full and "soft_mean" in full
    assert not {"mean", "assigned_mean", "soft_mean"} & set(encoder_only)
    assert {key: value for key, value in full.items() if key.startswith("encoder_")} \
        == {key: value for key, value in encoder_only.items() if key.startswith("encoder_")}


def test_taking_the_decoder_out_keeps_everything_else(tmp_path):
    from stitch.compare import without_decoder
    a = write_run(tmp_path / "a", unit(16, 32, seed=0))
    b = write_run(tmp_path / "b", unit(16, 32, seed=1))
    full = compare_runs(a, b, soft=True)
    assert without_decoder(full) == compare_runs(a, b, soft=True, decoder=False)


def test_short_labels_drop_what_every_configuration_shares():
    from stitch.compare import short_labels
    assert short_labels(["case1-main-x16-topk", "case3-main-x16-topk"]) == \
        {"case1-main-x16-topk": "case1", "case3-main-x16-topk": "case3"}
    assert short_labels(["case3-main-x16-topk", "case3-tuned-x16-topk"]) == \
        {"case3-main-x16-topk": "main", "case3-tuned-x16-topk": "tuned"}
    assert short_labels(["case1-main-x16-topk"]) == \
        {"case1-main-x16-topk": "case1-main-x16-topk"}


def test_the_stream_reads_back_as_it_was_written(tmp_path):
    from stitch.compare import read_stream, write_stream
    written = list(activation_stream(width=8, batches=5, size=16))
    written.append({"A@add_12": torch.ones(3, 8, dtype=torch.float16)})
    assert write_stream(iter(written), tmp_path / "stream") == 6
    for before, after in zip(written, read_stream(tmp_path / "stream"), strict=True):
        assert after["A@add_12"].dtype == before["A@add_12"].dtype
        assert torch.equal(after["A@add_12"], before["A@add_12"])


def test_every_pair_of_objectives_gets_its_own_comparison(tmp_path, monkeypatch):
    three_objectives(tmp_path / "runs")
    run_compare(monkeypatch, tmp_path / "runs", "*", tmp_path / "out")

    files = {path.name for path in (tmp_path / "out").glob("*.json")}
    assert files == {"case1_case2.json", "case1_case3.json", "case2_case3.json"}

    for name, comparable in (("case1_case2.json", False), ("case1_case3.json", False),
                             ("case2_case3.json", True)):
        comparison = loaded(tmp_path / "out" / name)
        summary = comparison["summary"]
        assert summary["decoder_comparable"] is comparable
        assert ("assigned" in summary) is comparable
        assert all(("mean" in pair) is comparable for pair in comparison["pairs"])
        # Two seed pairs and four pairs across, from two seeds of each.
        assert len(comparison["pairs"]) == 1 + 1 + 4
        assert summary["encoder"]["across"]["n"] == 4
        assert summary["firing_cka"]["across"]["n"] == 4


def test_a_pair_cut_from_a_larger_comparison_matches_comparing_it_alone(tmp_path,
                                                                         monkeypatch):
    three_objectives(tmp_path / "runs")
    run_compare(monkeypatch, tmp_path / "runs", "*", tmp_path / "all")
    run_compare(monkeypatch, tmp_path / "runs", "case[23]-*", tmp_path / "alone.json")
    assert loaded(tmp_path / "all" / "case2_case3.json") == loaded(tmp_path / "alone.json")


def test_pairs_compared_side_by_side_match_pairs_compared_in_turn(tmp_path, monkeypatch):
    three_objectives(tmp_path / "runs")
    run_compare(monkeypatch, tmp_path / "runs", "*", tmp_path / "one")
    run_compare(monkeypatch, tmp_path / "runs", "*", tmp_path / "two",
                "--workers", "2", "--gpu-slots", "1")
    for path in sorted((tmp_path / "one").glob("*.json")):
        assert loaded(path) == loaded(tmp_path / "two" / path.name), path.name


def test_the_stream_is_deleted_when_the_comparison_ends(tmp_path, monkeypatch):
    three_objectives(tmp_path / "runs")
    run_compare(monkeypatch, tmp_path / "runs", "case[23]-*", tmp_path / "out.json")
    assert not any(path.is_dir() for path in (tmp_path / "cache").iterdir())


def four_objectives(root: Path) -> None:
    three_objectives(root)
    for seed in (0, 1):
        objective_run(root, "case4", seed, "B@add_12")


def summary_script():
    """``scripts/compare_summary.py``, loaded as a module."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts" / "compare_summary.py"
    spec = importlib.util.spec_from_file_location("compare_summary_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_pair_of_objectives_draws_its_own_figures(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    three_objectives(tmp_path / "runs")
    run_compare(monkeypatch, tmp_path / "runs", "*", tmp_path / "out",
                "--figures", str(tmp_path / "figures"))
    assert {path.name for path in (tmp_path / "figures").iterdir()} == \
        {"case1_case2", "case1_case3", "case2_case3"}
    without = drawn(tmp_path / "figures" / "case1_case2")
    with_decoder = drawn(tmp_path / "figures" / "case2_case3")
    assert not any("/decoder/" in name for name in without)
    assert "one_to_one/encoder/position.png" in without
    assert "one_to_one/decoder/position.png" in with_decoder
    assert "one_to_one/encoder/position.png" in with_decoder
    assert "linear_cka/firing/pairs.png" in with_decoder


def test_the_results_hold_every_measure_at_every_depth(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    four_objectives(tmp_path / "runs")
    for depth in ("add_4", "add_12"):
        run_compare(monkeypatch, tmp_path / "runs", "*", tmp_path / "pairs" / depth)
    assert len(list((tmp_path / "pairs" / "add_4").glob("*.json"))) == 6

    summary_script().main(["--comparisons", str(tmp_path / "pairs"),
                           "--out", str(tmp_path / "results")])

    import json
    rows = json.loads((tmp_path / "results" / "positions.json").read_text())
    assert rows and {row["depth"] for row in rows} == {"add_4", "add_12"}
    decoder_pairs = {row["pair"] for row in rows
                     if row["measure"] in ("decoder", "assigned", "soft")}
    assert decoder_pairs <= {"case2_case3", "case2_case4", "case3_case4"}

    script = summary_script()
    for key in {row["measure"] for row in rows}:
        assert (tmp_path / "results" / script.file_name(key)).is_file()
        assert (tmp_path / "results" / "matrices" / script.file_name(key)).is_file()
    assert (tmp_path / "results" / "positions.txt").read_text().strip()