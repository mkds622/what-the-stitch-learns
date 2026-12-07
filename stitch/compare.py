"""Comparing what two trained dictionaries learned.

Every other measurement in this project describes a single coder: how much it
reconstructs, how many features it uses, how many are dead. None of them
compares one coder against another, and the question being asked is a
comparison: does a dictionary trained to reproduce one target differ from a
dictionary trained to reproduce another?

What is compared
----------------

A feature is read three ways: by its decoder direction, the column of the
decoder it writes; by its encoder direction, the row of the encoder that
selects it; and by its firing, the tokens it is active on. The decoder is
compared only between coders that write into the same layer, so not between
case 1, which writes into A, and the cases that write into B (cases 2, 3 and
4). Two coders have learned the same feature when some feature of one points
the same way as some feature of the other, whatever position it occupies in
either dictionary, since nothing fixes the order.

So for each feature in one dictionary, find its closest counterpart in the
other by cosine, and look at the distribution of those similarities. A
dictionary whose features all have close counterparts has learned the same
things; one whose features have no counterparts has learned something else.

The measure is one-sided and the two sides differ, so both are reported. A
small dictionary contained inside a large one scores high read one way and low
read the other.

Three ways of pairing features
------------------------------

Taking each feature's closest counterpart lets several features in one
dictionary all name the same feature in the other. A dictionary that collapsed
onto a handful of directions would then score well, because every one of its
features found something close, and nothing in the number would say that they
all found the same thing.

The one-to-one pairing does not allow that. Every feature is assigned exactly
one counterpart and no counterpart is used twice, chosen so that the total
similarity over all pairs is as large as it can be. It is symmetric, so there
is one number rather than two.

Both are reported, because the gap between them is itself a reading: it is how
much of the best-match score came from features crowding onto the same
counterpart. They coincide exactly when the best matches already happen to form
a one-to-one pairing.

Soft matching is the third. Every feature carries the same total weight, and
the weight is moved between the two dictionaries so that the weighted total
similarity is as large as it can be, solved exactly. The weight may divide, so
a feature can be paired with more than one counterpart. When the two
dictionaries are the same size the best plan is a one-to-one pairing and the
score equals the one-to-one pairing's; when they differ it accounts for every
feature on both sides, where the one-to-one pairing leaves the surplus of the
larger one unpaired.

CKA
---

Every reading above pairs features. Linear CKA pairs nothing: it compares the
two coders' codes over the same tokens as whole representations, and is
unchanged by any rotation of either one, so it says how alike the two
representations are without asking which feature is which. It needs shared
inputs, so it exists only on the firing reading.

Firing frequency
----------------

Features that fire often are easier to match than features that fire rarely,
for the same reason that a well-sampled quantity is estimated more precisely
than a poorly sampled one. Two dictionaries that use their features with
different evenness will therefore differ in matched score even if they contain
the same features.

So the matched scores are also reported split into bands of firing frequency,
least frequent band first. A difference that is present in every band is a
difference in what was learned. A difference that appears only in the rare
bands is a difference in how heavily the dictionary was used.

Why three numbers and not one
-----------------------------

A similarity of 0.6 means nothing on its own. It has to be read against two
references:

``random``
    two dictionaries of random directions. In high dimensions the closest of
    many random vectors is not close, but it is not zero either, and the value
    grows with dictionary size, so it is computed rather than assumed.

``within``
    two coders trained on the same objective, differing only by seed. This is
    the ceiling: no comparison between objectives can be expected to exceed
    what the same objective reproduces of itself.

``across``
    the comparison the project is about.

The claim the project can make is about where ``across`` falls between the
other two. Close to ``within`` means the objective did not matter. Close to
``random`` means it entirely determined what was learned.

Dead features
-------------

A feature that never fired is an initialisation that was never trained, and
its direction is noise. Including dead features would drag any comparison
toward the random baseline in proportion to how many there are, which would
make a coder look more objective-dependent simply for having wasted capacity.
They are therefore excluded, and the count that remains is reported alongside.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
from pathlib import Path

import torch
from torch import Tensor

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# reading a dictionary off disk
# ----------------------------------------------------------------------

#: Where the training loop puts them, relative to a run directory.
CHECKPOINTS = "checkpoints"


def latest_checkpoint(run_dir: Path) -> Path:
    """The last checkpoint a run wrote.

    Args:
        run_dir: a run directory, or the checkpoint directory inside one.

    Returns:
        Path to the newest ``step_*.pt``, by step number rather than by name.

    Raises:
        FileNotFoundError: if the run holds no checkpoint, which means it died
            before the first one or they were pruned away.
    """
    run_dir = Path(run_dir)
    directory = run_dir if run_dir.name == CHECKPOINTS else run_dir / CHECKPOINTS
    found = sorted(directory.glob("step_*.pt"),
                   key=lambda path: int(path.stem.split("_")[1]))
    if not found:
        raise FileNotFoundError(f"no checkpoint under {directory}")
    return found[-1]


#: Which side of a coder a reading describes. The decoder holds what a feature
#: writes out, the encoder what it looks for. They are the same features either
#: way, so the same live mask applies to both.
SIDES = ("decoder", "encoder")


def _directions(state: dict, side: str, drop_dead: bool,
                path: Path) -> tuple[Tensor, dict]:
    """One side of a loaded checkpoint, as unit column vectors.

    The decoder is stored as ``(width out, features)``, so its columns are
    already the directions. The encoder is stored as ``(features, width in)``,
    one row per feature, so it is transposed into the same shape and
    everything downstream is indifferent to which side it was given.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")

    weight = state["coder"][f"{side}.weight"].float()
    if side == "encoder":
        weight = weight.T                                  # (width in, features)

    total = weight.shape[1]
    dropped = 0
    # Which columns survived, so anything recorded per feature elsewhere, such
    # as the firing frequencies, can be cut down the same way.
    alive_mask = torch.ones(total, dtype=torch.bool)
    if drop_dead:
        silence = state.get("tracker", {}).get("steps_since_fired")
        if silence is not None:
            # The window is not stored, so a feature counts as dead only if it
            # never fired at all, which is the conservative reading.
            alive = silence < state["step"]
            if alive.any():
                weight = weight[:, alive]
                dropped = int((~alive).sum())
                alive_mask = alive
            else:
                log.warning("%s has no live features, keeping all of them", path)

    norms = weight.norm(dim=0, keepdim=True)
    norms = torch.where(norms > 0, norms, torch.ones_like(norms))

    return weight / norms, {
        "checkpoint": str(path),
        "step": int(state.get("step", 0)),
        "features": total,
        "dropped": dropped,
        "kept": weight.shape[1],
        "alive": alive_mask,
    }


def load_dictionary(path: Path, drop_dead: bool = True,
                    side: str = "decoder") -> tuple[Tensor, dict]:
    """One side of a coder from a checkpoint, as unit column vectors.

    Args:
        path: a checkpoint file, or a run directory, in which case its last
            checkpoint is used.
        drop_dead: leave out features that never fired.
        side: ``decoder`` for the directions a feature writes out, ``encoder``
            for the directions it reads. Which one is meaningful depends on
            what is being compared; see :func:`compare_runs`.

    Returns:
        ``(directions, info)``. ``directions`` is ``(width, features)`` with
        every column at unit length. ``info`` carries the step, the dictionary
        size before dropping, and how many were dropped.
    """
    path = Path(path)
    if path.is_dir():
        path = latest_checkpoint(path)

    state = torch.load(path, map_location="cpu", weights_only=False)
    return _directions(state, side, drop_dead, path)


def load_sides(path: Path, drop_dead: bool = True) -> dict[str, tuple[Tensor, dict]]:
    """Both sides of a coder, from one read of the checkpoint."""
    path = Path(path)
    if path.is_dir():
        path = latest_checkpoint(path)

    state = torch.load(path, map_location="cpu", weights_only=False)
    return {side: _directions(state, side, drop_dead, path) for side in SIDES}


#: Where the evaluation writes the per-feature firing rates, relative to a run.
FREQUENCIES = Path("artifacts") / "feature_frequencies.json"

#: Where the run writes the scalar each layer was divided by, relative to a run.
SCALES = Path("artifacts") / "scales.json"


def run_directory(path: Path) -> Path:
    """The run a path points into, given a run, its checkpoints or a checkpoint."""
    path = Path(path)
    if path.is_dir():
        return path.parent if path.name == CHECKPOINTS else path
    return path.parent.parent


def load_frequencies(path: Path, alive: Tensor | None = None) -> Tensor | None:
    """How often each feature fired over the evaluation set.

    Written by the evaluation as one number per feature, in dictionary order,
    over the whole dictionary including the features that never fired.

    Args:
        path: a run directory or a checkpoint inside one.
        alive: the mask :func:`load_dictionary` kept, so the frequencies are
            cut down to the same features in the same order.

    Returns:
        ``(features,)``, or ``None`` if the run recorded no frequencies, which
        is the case for a run that died before its evaluation.
    """
    file = run_directory(path) / FREQUENCIES
    if not file.is_file():
        return None

    values = torch.tensor(json.loads(file.read_text())["frequencies"],
                          dtype=torch.float32)
    if alive is not None and alive.numel() == values.numel():
        values = values[alive]
    return values


# ----------------------------------------------------------------------
# the measure
# ----------------------------------------------------------------------

def load_scales(path: Path) -> dict[str, float]:
    """The scalar each layer was divided by during a run.

    Needed by anything that feeds a trained coder new activations. The coder
    was trained in scaled units, the scalars were fixed once at the start of
    the run from the training split, and a stream that measured its own would
    hand the coder tokens in units it has never seen.

    Args:
        path: a run directory or a checkpoint inside one.

    Returns:
        Layer key to scalar.

    Raises:
        FileNotFoundError: if the run recorded none, which means its coder
            cannot be fed anything.
    """
    file = run_directory(path) / SCALES
    if not file.is_file():
        raise FileNotFoundError(
            f"{file} is missing, so the units this coder was trained in are "
            f"unknown and it cannot be given tokens")
    return {key: float(value) for key, value in json.loads(file.read_text()).items()}


def source_layer(paths: list[Path]) -> str:
    """The layer every one of these runs read, from the runs themselves.

    The depth a run trained at is recorded with it, in the scales it wrote. So
    a comparison does not have to be told which depth it is looking at, and
    cannot be told the wrong one: every layer in this model is the same width,
    so a comparison pointed at the wrong depth would run and produce numbers
    that look like an answer.

    The layer a coder reads is the first one its run recorded. A run
    reconstructing another model's activation records two, in the order the
    configuration named them, and reads the first.

    Args:
        paths: the run directories being compared.

    Returns:
        The layer key they all read.

    Raises:
        ValueError: if they do not all read the same one, which means they are
            not comparable and nothing below this would notice.
        FileNotFoundError: if a run recorded no scales.
    """
    if not paths:
        raise ValueError("no runs to take a layer from")

    found = {}
    for path in paths:
        keys = list(load_scales(path))
        if not keys:
            raise ValueError(f"{run_directory(path)} recorded no layers")
        found.setdefault(keys[0], []).append(run_directory(path).name)

    if len(found) > 1:
        detail = "; ".join(f"{key} ({len(names)} runs)"
                           for key, names in sorted(found.items()))
        raise ValueError(
            f"these runs did not all read the same layer: {detail}. "
            f"Comparing them would compare two depths")

    return next(iter(found))


def target_layer(path: Path) -> str:
    """The layer a run's coder writes into, from the run itself.

    The last layer the run recorded: the one it read, for a coder rebuilding
    its own input, and the other model's layer, for a coder writing into
    another model.

    Args:
        path: a run directory or a checkpoint inside one.

    Returns:
        The layer key.

    Raises:
        ValueError: if the run recorded no layers.
        FileNotFoundError: if a run recorded no scales.
    """
    keys = list(load_scales(path))
    if not keys:
        raise ValueError(f"{run_directory(path)} recorded no layers")
    return keys[-1]


def decoders_comparable(path_a: Path, path_b: Path) -> bool:
    """Whether two runs' decoder columns live in one space.

    They do when both coders write into the same layer: their columns are then
    directions in that layer's activation, measured in the same coordinates.
    Coders writing into different layers, or into different models, have
    columns in spaces no one aligned, and a cosine between them means nothing.
    """
    return target_layer(path_a) == target_layer(path_b)


def best_match(a: Tensor, b: Tensor, chunk: int = 1024) -> Tensor:
    """For each column of ``a``, its highest cosine with any column of ``b``.

    Both are expected to have unit columns, so the cosine is a dot product.
    Done in chunks: the full matrix at a dictionary of twelve thousand is
    several hundred megabytes, and only the row maxima are wanted.

    Args:
        a: ``(width, features_a)``, unit columns.
        b: ``(width, features_b)``, unit columns.
        chunk: columns of ``a`` per pass.

    Returns:
        ``(features_a,)``, the best cosine for each.

    Raises:
        ValueError: if the two are not in the same space, or either is empty.
    """
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"different widths, {a.shape[0]} and {b.shape[0]}")
    if a.shape[1] == 0 or b.shape[1] == 0:
        raise ValueError("an empty dictionary cannot be compared")

    out = torch.empty(a.shape[1], dtype=torch.float32)
    for start in range(0, a.shape[1], chunk):
        block = a[:, start:start + chunk]
        out[start:start + block.shape[1]] = (block.T @ b).max(dim=1).values
    return out


#: Bins the match distributions are recorded in, spanning the whole cosine
#: range so that histograms from different runs can be added together.
BINS = 200


def histogram(values: Tensor, bins: int = BINS) -> list[float]:
    """The distribution of match scores, as fractions summing to one.

    Recorded rather than the raw values: a dictionary has thousands of
    features, the figure only needs the shape, and fractions let histograms
    from dictionaries of different sizes be averaged together.
    """
    counts = torch.histc(values.float(), bins=bins, min=-1.0, max=1.0)
    total = float(counts.sum())
    return (counts / total).tolist() if total else counts.tolist()


def bin_centres(bins: int = BINS) -> list[float]:
    """Where each bin of ``histogram`` sits on the cosine axis."""
    width = 2.0 / bins
    return [-1.0 + width * (index + 0.5) for index in range(bins)]


def similarity(a: Tensor, b: Tensor, close: float = 0.9,
               keep_distribution: bool = False) -> dict:
    """How much of each dictionary the other one contains.

    Args:
        a: ``(width, features_a)``, unit columns.
        b: ``(width, features_b)``, unit columns.
        close: cosine above which two features count as the same feature.
        keep_distribution: also return the shape of the match scores, which is
            what the figure draws.

    Returns:
        Mean best match in each direction, the symmetric mean of the two, the
        median, and the share of features with a counterpart above ``close``.
    """
    forward = best_match(a, b)
    backward = best_match(b, a)

    out = {
        "mean_a_to_b": float(forward.mean()),
        "mean_b_to_a": float(backward.mean()),
        "mean": float((forward.mean() + backward.mean()) / 2),
        "median_a_to_b": float(forward.median()),
        "matched_a_to_b": float((forward >= close).float().mean()),
        "matched_b_to_a": float((backward >= close).float().mean()),
    }
    if keep_distribution:
        out["histogram"] = histogram(torch.cat([forward, backward]))
    return out


def assignment(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The one-to-one pairing of the two dictionaries with the highest total cosine.

    Every column of the smaller dictionary is given exactly one counterpart in
    the larger, and no counterpart is given to two of them. Solved exactly,
    rather than by taking each feature's best and hoping no two agree.

    Unlike :func:`best_match` this needs the whole similarity matrix at once,
    since a pairing cannot be decided one row at a time. At twelve thousand
    features that is about six hundred megabytes, and the solve itself is the
    slower half.

    Args:
        a: ``(width, features_a)``, unit columns.
        b: ``(width, features_b)``, unit columns.

    Returns:
        ``(rows, columns, scores)``. ``rows`` indexes ``a``, ``columns``
        indexes ``b``, and ``scores`` is the cosine of each pair. All three have
        length ``min(features_a, features_b)``.

    Raises:
        ValueError: if the two are not in the same space, or either is empty.
    """
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"different widths, {a.shape[0]} and {b.shape[0]}")
    if a.shape[1] == 0 or b.shape[1] == 0:
        raise ValueError("an empty dictionary cannot be compared")

    from scipy.optimize import linear_sum_assignment

    scores = a.T @ b
    rows, columns = linear_sum_assignment(scores.numpy(), maximize=True)
    rows, columns = torch.as_tensor(rows), torch.as_tensor(columns)
    return rows, columns, scores[rows, columns]


def by_frequency(scores: Tensor, frequencies: Tensor | None,
                 bands: int = 4) -> list[float] | None:
    """Mean matched score inside each band of firing frequency, rarest first.

    Split at quantiles rather than at fixed rates, so the bands hold equal
    numbers of features and none of them is empty whatever the distribution
    looks like.

    Args:
        scores: one matched score per feature.
        frequencies: how often each of those features fired, same order.
        bands: how many bands to split into.

    Returns:
        One mean per band, or ``None`` if there are no frequencies to split on
        or they do not line up with the scores.
    """
    if frequencies is None or frequencies.numel() != scores.numel():
        return None
    if scores.numel() < bands:
        return None

    order = frequencies.argsort()
    return [float(scores[part].mean()) for part in torch.tensor_split(order, bands)]


def assigned_similarity(a: Tensor, b: Tensor, close: float = 0.9,
                        keep_distribution: bool = False,
                        frequencies: Tensor | None = None,
                        bands: int = 4, with_pairing: bool = False) -> dict:
    """The same reading as :func:`similarity`, under a one-to-one pairing.

    One number rather than two: a pairing where nothing is used twice is
    symmetric, so there is no forward and backward to report.

    Args:
        a: ``(width, features_a)``, unit columns.
        b: ``(width, features_b)``, unit columns.
        close: cosine above which two features count as the same feature.
        keep_distribution: also return the shape of the matched scores.
        frequencies: firing rates for the columns of ``a``, if the bands are
            wanted.
        bands: how many frequency bands to split into.
        with_pairing: also hand back which feature was paired with which. The
            pairing is wanted by any reading that asks whether the features
            matched here behave alike, and recomputing it there would mean
            solving the assignment a second time, which is the slow half.

    Returns:
        The mean, median and matched share over the pairs, how many pairs there
        were, the per-band means when frequencies were given, and the pairing
        itself when it was asked for. The pairing is tensors rather than
        numbers and is stripped before anything is written out.
    """
    rows, columns, scores = assignment(a, b)

    out = {
        "assigned_mean": float(scores.mean()),
        "assigned_median": float(scores.median()),
        "assigned_matched": float((scores >= close).float().mean()),
        "assigned_pairs": int(scores.numel()),
    }

    if frequencies is not None:
        bands_out = by_frequency(scores, frequencies[rows], bands)
        if bands_out is not None:
            out["assigned_by_frequency"] = bands_out

    if keep_distribution:
        out["assigned_histogram"] = histogram(scores)
    if with_pairing:
        out["assigned_rows"] = rows
        out["assigned_columns"] = columns
    return out


# ----------------------------------------------------------------------
# soft matching
#
# The soft matching score of Khosla and Williams (2024), "Soft Matching
# Distance: A Metric on Neural Representations That Captures Single-Neuron
# Tuning", which Longon, Klindt and Khosla (2025) use as soft-matching
# correlation. For a score matrix S between features_a and features_b
# features:
#
#     max over P of  sum_ij P_ij S_ij
#     subject to     P_ij >= 0,
#                    every row of P sums to 1 / features_a,
#                    every column of P sums to 1 / features_b.
#
# An exact linear program, the optimal transport problem between two sets of
# equally weighted points, with no regularisation and no temperature. Solved by
# the network simplex, the solver the paper uses, from the POT library.
#
# At equal sizes the feasible plans are the doubly stochastic matrices scaled
# by 1 / features, whose corners are the one-to-one pairings, so the optimum is
# a one-to-one pairing and the score is the one-to-one pairing's mean. At
# unequal sizes it is a different number, and the one-to-one pairing cannot
# produce it. Nothing here treats the two cases differently: the same program
# is solved either way.
#
# The paper defines it on activations, as correlations between units. The
# firing reading is that. On the encoder and decoder directions it is the same
# program over cosines, applied the way the one-to-one pairing is applied.
# ----------------------------------------------------------------------

#: The cap on network simplex iterations. Far above what a solve at these sizes
#: takes; a solve that reaches it has not been shown optimal, and raises.
SOFT_ITERATIONS = 10 ** 12


def soft_plan(scores: Tensor):
    """The optimal transport plan between the two sets of features.

    Args:
        scores: ``(features_a, features_b)``, the similarity of every pair.

    Returns:
        ``(rows, columns, weights)``, the entries of the plan that are not
        zero. An optimal plan from the network simplex is a corner of the
        feasible set, so it has at most ``features_a + features_b - 1`` of
        them, and nothing else about the plan needs keeping.

    Raises:
        ValueError: if either side is empty.
        RuntimeError: if the solver does not report the plan optimal.
    """
    if scores.numel() == 0:
        raise ValueError("an empty dictionary cannot be compared")

    import numpy as np
    import ot

    features_a, features_b = scores.shape
    # The solver minimises, so it is handed the negated similarities, in the
    # double precision it requires. Always a copy, so negating it in place
    # never touches the scores, and copied once and not twice, which matters at
    # twelve thousand features by twelve thousand.
    cost = np.ascontiguousarray(scores.to(torch.float64, copy=True).neg_().numpy())
    plan, info = ot.emd(np.full(features_a, 1.0 / features_a),
                        np.full(features_b, 1.0 / features_b),
                        cost, numItermax=SOFT_ITERATIONS, log=True)
    del cost
    if info["result_code"] != 1:
        raise RuntimeError(f"the soft matching was not solved to optimality: "
                           f"{info['warning']}")

    rows, columns = np.nonzero(plan)
    weights = plan[rows, columns]
    return (torch.as_tensor(rows), torch.as_tensor(columns),
            torch.as_tensor(weights, dtype=torch.float64))


def scores_soft_similarity(scores: Tensor, close: float = 0.9,
                           keep_distribution: bool = False) -> dict:
    """Soft matching, read off a matrix that is already built.

    Every feature's own score is the average similarity to its partners,
    weighted by the share of its weight each one received. Its mean over either
    dictionary is the soft matching score, so the distribution is taken over
    both sides at once, every feature counted once.

    Args:
        scores: ``(features_a, features_b)``.
        close: the score above which a feature counts as matched.
        keep_distribution: also return the shape of the per-feature scores.

    Returns:
        ``soft_mean``, the soft matching score; ``soft_median`` and
        ``soft_matched`` over the per-feature scores of both sides;
        ``soft_features``, how many features that is; and ``soft_histogram``
        when asked for.
    """
    rows, columns, weights = soft_plan(scores)
    features_a, features_b = scores.shape

    paired = scores[rows, columns].double()
    score = float((weights * paired).sum())

    # Each feature's weights sum to its share, 1 / features_a or 1 / features_b,
    # so dividing by the share is multiplying by the size.
    own_a = torch.zeros(features_a, dtype=torch.float64).index_add_(
        0, rows, weights * paired) * features_a
    own_b = torch.zeros(features_b, dtype=torch.float64).index_add_(
        0, columns, weights * paired) * features_b
    each = torch.cat([own_a, own_b])

    out = {
        "soft_mean": score,
        "soft_median": float(each.median()),
        "soft_matched": float((each >= close).double().mean()),
        "soft_features": int(each.numel()),
    }
    if keep_distribution:
        out["soft_histogram"] = histogram(each.float())
    return out


def soft_similarity(a: Tensor, b: Tensor, close: float = 0.9,
                    keep_distribution: bool = False) -> dict:
    """Soft matching between two dictionaries of directions.

    The cosines are built the way the one-to-one pairing builds them, so the
    two readings are solved over the same matrix.

    Args:
        a: ``(width, features_a)``, unit columns.
        b: ``(width, features_b)``, unit columns.
        close: cosine above which a feature counts as matched.
        keep_distribution: also return the shape of the per-feature scores.

    Returns:
        The fields of :func:`scores_soft_similarity`.

    Raises:
        ValueError: if the two are not in the same space, or either is empty.
    """
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"different widths, {a.shape[0]} and {b.shape[0]}")
    if a.shape[1] == 0 or b.shape[1] == 0:
        raise ValueError("an empty dictionary cannot be compared")
    return scores_soft_similarity(a.T @ b, close, keep_distribution)


def random_baseline(width: int, features: int, trials: int = 3,
                    seed: int = 0, keep_distribution: bool = False,
                    assign: bool = False, soft: bool = False) -> dict:
    """The same measure on dictionaries that learned nothing.

    Two sets of random unit directions still match better than zero, and the
    value rises with dictionary size, because the more directions there are the
    closer the nearest one happens to be. Measured rather than assumed, since
    the analytic approximation is only good for large widths.

    The size passed must be the number of features actually compared, not the
    configured dictionary size. Dead features are dropped before two coders are
    compared, so a floor measured over the full dictionary is a floor for a
    larger problem than the one being solved, and it is one of the two anchors
    the reported position sits between.

    Args:
        width: the space both dictionaries live in.
        features: dictionary size, meaning the live count.
        trials: how many random pairs to average over.
        seed: generator seed, so the baseline is reproducible.
        assign: also measure the floor under the one-to-one pairing, which the
            one-to-one reading has to be read against. Off by default because
            it is the slow half: a pairing at the sizes used here takes minutes
            per trial where the best match takes seconds.
        soft: also measure the floor under soft matching, which the soft
            reading has to be read against. Off by default, for the same
            reason.

    Returns:
        The same fields ``similarity`` returns, averaged over the trials, and
        the ``assigned_`` and ``soft_`` fields alongside when asked for.
    """
    generator = torch.Generator().manual_seed(seed)
    totals: dict[str, float] = {}
    shape = [0.0] * BINS
    assigned_shape = [0.0] * BINS
    soft_shape = [0.0] * BINS

    for _ in range(trials):
        a = torch.randn(width, features, generator=generator)
        b = torch.randn(width, features, generator=generator)
        a = a / a.norm(dim=0, keepdim=True)
        b = b / b.norm(dim=0, keepdim=True)
        scores = similarity(a, b, keep_distribution=keep_distribution)
        if assign:
            scores.update(assigned_similarity(a, b, keep_distribution=keep_distribution))
        if soft:
            scores.update(soft_similarity(a, b, keep_distribution=keep_distribution))
        if keep_distribution:
            shape = [held + new for held, new in zip(shape, scores.pop("histogram"))]
            if assign:
                assigned_shape = [held + new for held, new
                                  in zip(assigned_shape, scores.pop("assigned_histogram"))]
            if soft:
                soft_shape = [held + new for held, new
                              in zip(soft_shape, scores.pop("soft_histogram"))]
        for key, value in scores.items():
            totals[key] = totals.get(key, 0.0) + value

    out = {key: value / trials for key, value in totals.items()}
    if keep_distribution:
        out["histogram"] = [value / trials for value in shape]
        if assign:
            out["assigned_histogram"] = [value / trials for value in assigned_shape]
        if soft:
            out["soft_histogram"] = [value / trials for value in soft_shape]
    return out


# ----------------------------------------------------------------------
# comparing runs
# ----------------------------------------------------------------------

def from_grids(paths: list[Path], run_root: Path) -> list[Path]:
    """The runs a grid produced, read from the grid's own record of them.

    A run directory name carries the objective, the tag, the expansion, the
    sparsity mode, the seed and a hash. It does not carry the coefficient, the
    budget or the depth, so a pattern over names cannot pick out one grid's
    runs: every control run ever trained matches the same pattern. The grid
    file knows exactly which runs it produced, so it is asked instead.

    Args:
        paths: grid result files.
        run_root: where run directories live.

    Returns:
        The run directories, in grid order, deduplicated.
    """
    directories: list[Path] = []
    for path in paths:
        records = json.loads(Path(path).read_text())
        for record in records:
            name = record.get("run_name")
            if not name:
                log.warning("%s has a record with no run name, skipping it", path)
                continue
            directory = Path(run_root) / name
            if not directory.is_dir():
                log.warning("%s is named by %s but is not on disk", directory, path)
                continue
            if directory not in directories:
                directories.append(directory)

    if not directories:
        raise SystemExit(f"no runs found from {[str(path) for path in paths]}")
    return directories


def compare_runs(path_a: Path, path_b: Path, close: float = 0.9,
                 drop_dead: bool = True, keep_distribution: bool = False,
                 assign: bool = True, bands: int = 4,
                 with_pairing: bool = False, soft: bool = False,
                 decoder: bool = True) -> dict:
    """Two runs, read from disk and compared on both sides of the coder.

    The decoder reading is the one the unprefixed fields carry, and it is the
    right one whenever both coders write into the same space: two runs of the
    single-model objective, or two of the cross-model objective.

    It is the wrong one across the two objectives. A coder reproducing its own
    input has decoder columns in the space it read; a coder reconstructing the
    other model has them in that model's space. Those are two independently
    trained networks and nothing ever aligned their coordinates, so a cosine
    between them compares a direction measured in one basis against a direction
    measured in another. Both halves of each pair here are the same width, so
    that comparison does not fail. It returns a number near the floor, which
    would read as two objectives having learned different features when the
    reason is that the question has no content.

    The encoder reading, under ``encoder_`` names, is the one that survives
    that. Both objectives read the same activation, so the directions a feature
    looks for are in one space whatever it writes out, and the question of
    whether two coders carved the same features out of it is answerable.

    What the encoder reading does not see: under TopK a feature's direction
    does not by itself decide whether it fires, since the active set is chosen
    in competition across the dictionary. Two coders can look for similar
    directions and still fire on different tokens.

    Args:
        assign: also pair the dictionaries one-to-one, under ``assigned_``
            names, and split those scores into frequency bands. On by default,
            since the gap between the two pairings is part of the reading. It
            is the slow half, so it is the thing to turn off when a sweep of
            comparisons is only being looked at roughly.
        bands: how many frequency bands to split the one-to-one scores into.
        with_pairing: also hand back the encoder pairing, under
            ``encoder_assigned_rows`` and ``encoder_assigned_columns``. Only
            the encoder's, since it is the only side comparable across the two
            objectives and so the only one worth asking a second reading about.
        soft: also soft match the dictionaries, under ``soft_`` names, on both
            sides. Off by default: each solve is an exact linear program over
            the whole matrix, the slowest step here.
        decoder: measure the decoder reading. Off for two runs whose decoders
            write into different layers, where it has no meaning; see
            :func:`decoders_comparable`. The record then carries the encoder
            reading only.

    Returns:
        The similarity fields for the decoder, the same fields prefixed
        ``encoder_``, the ``assigned_`` and ``soft_`` fields for both readings
        when asked for, and what was loaded from each run.
    """
    sides_a = load_sides(path_a, drop_dead)
    sides_b = load_sides(path_b, drop_dead)

    a, info_a = sides_a["decoder"]
    b, info_b = sides_b["decoder"]

    record = similarity(a, b, close, keep_distribution) if decoder else {}

    encoder_a = sides_a["encoder"][0]
    encoder_b = sides_b["encoder"][0]
    for key, value in similarity(encoder_a, encoder_b, close,
                                 keep_distribution).items():
        record[f"encoder_{key}"] = value

    if assign:
        # Frequencies belong to the features, not to a side, so the same ones
        # band both readings. Cut down by the mask the dictionary was loaded
        # under, or they would not line up with the columns that survived.
        frequencies = load_frequencies(path_a, info_a.get("alive"))
        if decoder:
            for key, value in assigned_similarity(a, b, close, keep_distribution,
                                                  frequencies, bands).items():
                record[key] = value
        for key, value in assigned_similarity(encoder_a, encoder_b, close,
                                              keep_distribution, frequencies,
                                              bands, with_pairing).items():
            record[f"encoder_{key}"] = value

    if soft:
        if decoder:
            record.update(soft_similarity(a, b, close, keep_distribution))
        for key, value in soft_similarity(encoder_a, encoder_b, close,
                                          keep_distribution).items():
            record[f"encoder_{key}"] = value

    record.update({
        "a": str(Path(path_a).name),
        "b": str(Path(path_b).name),
        # Resolved here, where both run directories are in hand, rather than
        # downstream from the names alone, which cannot see the depth.
        "a_group": group_of(path_a),
        "b_group": group_of(path_b),
        "a_kept": info_a["kept"],
        "b_kept": info_b["kept"],
        "width": a.shape[0],
        "encoder_width": encoder_a.shape[0],
    })
    return record


def same_configuration(record: dict) -> bool:
    """Whether a pair differs only by seed, so sets the ceiling rather than
    being the comparison.

    Reads the groups the pair was recorded with. A record written before those
    were carried falls back to its names, which is the older and weaker rule.
    """
    if "a_group" in record and "b_group" in record:
        return record["a_group"] == record["b_group"]
    return group_of(record["a"]) == group_of(record["b"])


def without_decoder(record: dict) -> dict:
    """A record with its decoder reading taken out, everything else kept.

    Every decoder field has an encoder twin under the ``encoder_`` prefix,
    since :func:`compare_runs` measures the two readings with the same calls,
    so a field is the decoder's exactly when its twin is there. A seed pair can
    carry the decoder because its objective is compared, in the same call,
    with one that writes into the same layer; summarised beside an objective
    that writes elsewhere, it has to be read without it.
    """
    return {key: value for key, value in record.items()
            if key in RECORD_FIELDS or f"encoder_{key}" not in record}


#: What a record says about the runs rather than about either reading, kept
#: by :func:`without_decoder` even where it has an ``encoder_`` twin.
RECORD_FIELDS = ("a", "b", "a_group", "b_group", "a_kept", "b_kept", "width")


def short_labels(labels: list[str]) -> dict[str, str]:
    """Each configuration's name without the parts every one of them shares.

    A configuration's name is its run name without the seed and hash,
    ``case1-main-x16-topk``. Compared within one programme, every part but the
    objective is shared, and the pair is better named ``case1_case3``. Parts
    that differ are kept, so ``case3-main`` and ``case3-tuned`` stay apart.

    Args:
        labels: the configurations' names.

    Returns:
        Name to its short form. A name that would come out empty keeps its
        full form.
    """
    split = [label.split("-") for label in labels]
    width = min((len(parts) for parts in split), default=0)
    shared = {position for position in range(width)
              if len({parts[position] for parts in split}) == 1}
    if len(labels) < 2:
        shared = set()
    out = {}
    for label, parts in zip(labels, split):
        kept = [part for position, part in enumerate(parts) if position not in shared]
        out[label] = "-".join(kept) or label
    return out


def _group_from_params(path: Path) -> str:
    """A configuration's identity, from the settings the run recorded.

    Everything except the seed. Two runs are a seed repeat exactly when every
    other setting matches, which is what the ceiling is supposed to be measured
    from.
    """
    import hashlib

    stored = json.loads(Path(path).read_text())
    stored.pop("train.seed", None)
    blob = json.dumps(stored, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


#: A seed, as a run name spells it: the letter followed by digits and nothing
#: else. Matching on the prefix alone would also swallow a tag beginning with
#: the same letter and merge two configurations into one group.
SEED_PART = re.compile(r"^s\d+$")


def _group_from_name(name: str) -> str:
    """The same identity, from the directory name, where that is all there is.

    Names are ``<objective>-<tag>-x<expansion>-<sparsity>-s<seed>-<hash>``. The
    name carries neither the depth nor the sparsity setting, so two runs that
    differ only in those are indistinguishable here. It is a fallback for a run
    whose parameters are missing, and the caller is warned.
    """
    parts = str(name).split("-")
    return "-".join(part for part in parts[:-1] if not SEED_PART.match(part)) or str(name)


def group_of(run: str | Path) -> str:
    """Which configuration a run belongs to, for telling a seed repeat apart.

    Args:
        run: a run directory, or a bare run name.

    Returns:
        A key that is equal for two runs differing only by seed.

    The directory is preferred because the name is not enough. It carries the
    objective, the tag, the expansion, the sparsity mode, the seed and a hash,
    and not the depth, the sparsity setting or the budget. In the main grid the
    depths are separate configurations differing only in which layers they
    read, so two runs at different depths share a name shape, and a ceiling
    measured over them would be measuring depth rather than seed.
    """
    path = Path(run)
    params = path / "params.json"
    if params.is_file():
        return _group_from_params(params)

    if path.is_dir():
        log.warning("%s has no params.json, so its configuration is read from its "
                    "name, which cannot see the depth", path)
    return _group_from_name(path.name)


def pooled_shapes(records: list[dict],
                  shape_key: str = "histogram") -> dict[str, list[float]]:
    """The average match distribution for each objective, and for the comparison.

    Keyed by objective, matching the ceilings in :func:`summarise` and the
    bands in :func:`by_kind`. A seed pair's distribution is a property of the
    objective it came from, and two objectives need not agree on it, so
    averaging both into one curve draws a shape neither of them has and buries
    the distance between them inside what looks like seed noise. The
    comparison's own pairs stay together under ``across``, which is the one
    place pairs from different objectives belong in the same average.

    Averaged over pairs rather than concatenated, so that a configuration with
    more surviving features does not weigh more heavily than one with fewer.

    Args:
        records: output of ``compare_runs``, one per pair.
        shape_key: which distribution to average, which moves with the reading
            being summarised.

    Returns:
        One entry per objective plus ``across_shape``, each key being the name
        with ``_shape`` appended, so a reader finds a distribution under the
        same name its ceiling carries.
    """
    groups: dict[str, list[list[float]]] = {}
    for record in records:
        if shape_key not in record:
            continue
        name = (group_of(record["a"]) if same_configuration(record)
                else "across")
        groups.setdefault(name, []).append(record[shape_key])

    return {f"{name}_shape": [sum(column) / len(shapes)
                              for column in zip(*shapes)]
            for name, shapes in sorted(groups.items()) if shapes}


def summarise(records: list[dict], baseline: dict | None = None,
              key: str = "mean", shape_key: str = "histogram") -> dict:
    """Within-objective and across-objective, side by side.

    A pair of runs from the same group is a seed repeat and sets the ceiling.
    A pair from different groups is the comparison the project is about.

    Args:
        records: output of ``compare_runs``, one per pair.
        baseline: what random dictionaries score, if it was computed.
        key: which reading to summarise, ``mean`` for the decoder and
            ``encoder_mean`` for the encoder. A floor, a ceiling and an across
            number only sit on one scale if all three are the same reading, so
            this is what keeps a chain from being assembled out of two.
        shape_key: the matching distribution field, which moves with ``key``.

    There is a ceiling per objective, not one ceiling. How alike two
    dictionaries are when nothing about the task changed is a property of one
    objective, and the two do not have to agree on it. Pooling their seed pairs
    produces a mean neither objective has, and reports the distance between
    them as though it were seed noise. So the seed pairs are split by which
    objective they came from, and the across number is placed against each
    ceiling separately.

    Returns:
        ``across``, and one entry per objective under ``within``, each with a
        mean, a spread and where ``across`` falls between ``random`` and that
        objective's ceiling. A fraction of 1 means indistinguishable from a
        seed repeat of that objective and 0 means no better than random.
    """
    across = [r[key] for r in records
              if not same_configuration(r) and key in r]

    # A seed pair belongs to one objective, and the groups of its two runs are
    # the same group precisely because it is a seed pair. Bucketed by the
    # group the runs recorded, which is what decides a seed repeat, and
    # labelled by their name, which is what a reader can act on. The recorded
    # group is a hash, so it would make an unreadable label; two different
    # groups sharing a name keep the hash to stay apart.
    grouped: dict[str, tuple[str, list[float]]] = {}
    for record in records:
        if not (same_configuration(record) and key in record):
            continue
        group = str(record.get("a_group", group_of(record["a"])))
        label, values = grouped.setdefault(group, (group_of(record["a"]), []))
        values.append(record[key])

    names = [label for label, _ in grouped.values()]
    within = {(label if names.count(label) == 1 else f"{label} ({group})"): values
              for group, (label, values) in grouped.items()}

    def stats(values: list[float]) -> dict:
        if not values:
            return {"n": 0}
        mean = sum(values) / len(values)
        spread = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        return {"n": len(values), "mean": mean, "std": spread,
                "min": min(values), "max": max(values)}

    out = {"within": {name: stats(values)
                      for name, values in sorted(within.items())},
           "across": stats(across)}
    out.update(pooled_shapes(records, shape_key))
    if baseline is not None:
        out["random"] = baseline["mean"]
        if "histogram" in baseline:
            out["random_shape"] = baseline["histogram"]

    if within and across and baseline is not None:
        floor = baseline["mean"]
        for name, ceiling in out["within"].items():
            if ceiling.get("n") and ceiling["mean"] > floor:
                ceiling["position"] = (
                    (out["across"]["mean"] - floor) / (ceiling["mean"] - floor))

    return out


#: Fields a record carries for the code's own use and nothing reads off disk.
#: The distributions, which the summary already averages, and the pairings,
#: which are tensors.
DROPPED = (
    "histogram", "encoder_histogram",
    "assigned_histogram", "encoder_assigned_histogram",
    "encoder_assigned_rows", "encoder_assigned_columns",
    "firing_histogram", "firing_assigned_histogram",
    "firing_null_histogram", "firing_null_assigned_histogram",
    "firing_along_weights_histogram",
    "firing_assigned_rows", "firing_assigned_columns", "firing_detail",
    "soft_histogram", "encoder_soft_histogram",
    "firing_soft_histogram", "firing_null_soft_histogram",
)


def write_comparison(records: list[dict], summary: dict, path: Path) -> None:
    """Write the comparisons where a plot or a table can read them.

    Per-pair distributions are left out: the summary holds their average,
    which is what anything downstream reads, and two hundred numbers per pair
    would bury the fields a person opening the file is looking for. So is the
    pairing itself, which is tensors rather than numbers and is twelve thousand
    of them per pair.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trimmed = [{key: value for key, value in record.items()
                if key not in DROPPED}
               for record in records]
    path.write_text(json.dumps({"summary": summary, "pairs": trimmed}, indent=2))
    log.info("wrote %d comparisons to %s", len(records), path)

# ----------------------------------------------------------------------
# what the figures need
#
# The numbers above are what the comparison is for. These are what a picture
# of it needs, which is not the same thing: a figure showing individual
# features needs the features themselves, not their average.
#
# None of this is written into the comparison file. A feature-by-feature
# matrix is tens of thousands of numbers for one pair of runs, a comparison of
# ten runs has forty-five pairs, and the comparison files are kept in version
# control. So the detail is computed when a figure is drawn and thrown away
# afterwards, which means the figures that use it can only be drawn while the
# checkpoints are still on disk. Every other figure, and every number, survives
# their deletion.
# ----------------------------------------------------------------------

#: How many features the sampled one-square-per-feature figure draws, spread
#: evenly across the whole dictionary. Enough to read as a dictionary, few
#: enough that a square is still a square on a slide. The full figure draws
#: every feature.
SQUARES = 640

#: How many pairs the ribbon figure draws. A line per feature would be a solid
#: block of ink; this is a sample spread across the dictionary.
RIBBONS = 70

#: The side of the square block of the similarity matrix that gets drawn. The
#: whole matrix at twelve thousand features is both unreadable and far too
#: large to put in a figure.
BLOCK = 140


def _ranks(frequencies: Tensor | None, count: int) -> Tensor:
    """Where each feature sits when the dictionary is ordered by firing rate.

    Returned as a fraction of the dictionary, most active at zero, so two
    dictionaries of different live sizes can be drawn on the same axis.

    Firing rate is used rather than the dictionary's own index order because
    the index order is arbitrary. Two coders assign their features to slots
    independently, so a figure drawn against index would show every pairing as
    a tangle, including a perfect one. Ordering both sides by how heavily a
    feature is used gives the picture something to say: whether a feature that
    carried a lot of the work in one dictionary is matched by one that carried
    a lot of it in the other.

    Args:
        frequencies: per-feature firing rates, or ``None`` when the run
            recorded none.
        count: how many features the dictionary has.

    Returns:
        ``(count,)`` in ``[0, 1]``. Falls back to index order when there are no
        frequencies to rank by, which keeps the figure drawable and makes it
        say less.
    """
    span = max(count - 1, 1)
    if frequencies is None or frequencies.numel() != count:
        return torch.arange(count, dtype=torch.float32) / span

    order = frequencies.argsort(descending=True)
    place = torch.empty(count, dtype=torch.float32)
    place[order] = torch.arange(count, dtype=torch.float32)
    return place / span


def _per_feature(rows: Tensor, paired: Tensor, count: int) -> Tensor:
    """Every feature's matched score, in the dictionary's own order.

    A feature the pairing left without a counterpart, which only happens when
    the other dictionary is smaller, gets NaN, so it is drawn as having no
    partner and never as a score.
    """
    out = torch.full((count,), float("nan"))
    out[rows] = paired.float()
    return out


def _spread(count: int, wanted: int) -> Tensor:
    """``wanted`` indices spread evenly over ``count``, first and last included.

    All of them when there are no more than ``wanted``.
    """
    if count <= wanted:
        return torch.arange(count)
    return torch.linspace(0, count - 1, wanted).round().long()


def detail(path_a: Path, path_b: Path, side: str = "encoder",
           drop_dead: bool = True, squares: int = SQUARES,
           ribbons: int = RIBBONS, block: int = BLOCK) -> dict:
    """Per-feature material for the figures that draw features individually.

    All three readings come from the same one-to-one pairing as the
    ``assigned_`` numbers, so a figure and the number beside it are describing
    the same thing.

    Args:
        path_a: a run directory or checkpoint.
        path_b: the run it is compared against.
        side: which side of the coder. ``encoder`` for anything spanning the
            two objectives; see :func:`compare_runs` for why the decoder
            reading has no content there.
        drop_dead: leave out features that never fired, as the numbers do.
        squares: how many per-feature scores to sample, spread evenly across
            the dictionary.
        ribbons: how many pairs to return.
        block: the side of the similarity block to return.

    Returns:
        ``full``, the matched score of every live feature of ``path_a`` in the
        dictionary's own order, NaN for a feature left without a counterpart;
        ``squares``, ``squares`` of those taken evenly across the dictionary,
        in the same order; ``pairs``, triples of where the feature sits in its own
        dictionary by firing rate, where its counterpart sits in the other, and
        how well they matched; and ``block``, a square piece of the similarity
        matrix over the most active features, ordered so that the pairing lies
        on the diagonal.
    """
    a, info_a = load_dictionary(path_a, drop_dead, side)
    b, info_b = load_dictionary(path_b, drop_dead, side)
    rows, columns, scores = assignment(a, b)

    rank_a = _ranks(load_frequencies(path_a, info_a.get("alive")), a.shape[1])
    rank_b = _ranks(load_frequencies(path_b, info_b.get("alive")), b.shape[1])

    # Spread across the dictionary rather than taken from the front, so the
    # sample is of the whole thing and not of whichever features happen to sit
    # in the first slots.
    step = max(rows.numel() // max(ribbons, 1), 1)
    chosen = torch.arange(0, rows.numel(), step)[:ribbons]

    # The block is over the most heavily used features, which is the part of
    # the dictionary a reader should care whether the two agree about. Taking
    # the first hundred and forty slots instead would draw an arbitrary corner.
    active = rank_a[rows].argsort()[:block]

    # Every feature of A, and an even sample of them for the figure that draws
    # a part of the dictionary, both in the dictionary's own order.
    every = _per_feature(rows, scores, a.shape[1])

    return {
        "full": every.tolist(),
        "squares": every[_spread(every.numel(), squares)].tolist(),
        "pairs": [[float(rank_a[rows[index]]), float(rank_b[columns[index]]),
                   float(scores[index])] for index in chosen.tolist()],
        "block": (a[:, rows[active]].T @ b[:, columns[active]]).tolist(),
        "features": int(rows.numel()),
    }


def shares(distribution: list[float], floor: float, close: float,
           centres: list[float] | None = None) -> dict:
    """A distribution of match scores as three shares rather than a shape.

    For the reader who will not read a density plot. The two cuts are the two
    numbers the method already has: a feature counts as matched when it clears
    ``close``, and as unmatched when it does no better than the random floor,
    which is where a feature that found nothing lands. Between them is the
    middle, where there is something in common but not the same feature.

    Args:
        distribution: a histogram as :func:`histogram` records it, as fractions.
        floor: the random baseline for this pairing and this side.
        close: the cosine above which two features count as the same.
        centres: where each bin sits. Defaults to the bins this module records.

    Returns:
        ``strong``, ``partial`` and ``absent``, summing to the distribution's
        total.

    Raises:
        ValueError: if the floor is not below the matched threshold, which
            would make the three bands overlap.
    """
    if not distribution:
        raise ValueError("an empty distribution has no shares")
    if floor >= close:
        raise ValueError(f"floor {floor} is not below the threshold {close}")

    if centres is None:
        centres = bin_centres(len(distribution))

    strong = partial = absent = 0.0
    for centre, value in zip(centres, distribution):
        if centre >= close:
            strong += value
        elif centre < floor:
            absent += value
        else:
            partial += value
    return {"strong": strong, "partial": partial, "absent": absent}


def by_kind(records: list[dict], key: str) -> dict[str, list[float]]:
    """One per-band curve per objective's seed repeats, and one for the
    comparison.

    The bands are the features of the side being scored, split into equal
    groups by how often they fire. Which features those are, and therefore
    which firing rates set the groups, is a property of that side. So a case 1
    seed pair groups by a case 1 run and a case 2 seed pair by a case 2 run,
    and averaging the two into one row builds a row out of two different
    groupings.

    Split by objective instead, which is what the ceilings do. The across row
    scores the features of whichever objective sorts first, so it is the row
    beside that objective's that reads as a gap. The other objective's row is
    its own statement about its own features rather than half of a comparison.

    Args:
        records: comparison records.
        key: which per-band field, such as ``encoder_assigned_by_frequency``.

    Returns:
        One entry per objective, named after it, plus ``across``. Each is a
        list of per-band means, rarest band first. A kind with no pairs
        carrying the field is left out.
    """
    grouped: dict[str, list[list[float]]] = {}
    for record in records:
        if key not in record:
            continue
        name = (group_of(record["a"]) if same_configuration(record)
                else "across")
        grouped.setdefault(name, []).append(record[key])

    return {name: [sum(column) / len(rows) for column in zip(*rows)]
            for name, rows in sorted(grouped.items()) if rows}


def pair_values(records: list[dict], key: str) -> dict[str, list[float]]:
    """Every pair's value of one number, by kind.

    The summary keeps each kind's mean and spread; a figure that shows the
    spread itself needs the values behind them. Split the way the ceilings
    are: one entry per objective's seed repeats, named after it, and
    ``across`` for the comparison.

    Args:
        records: comparison records.
        key: which number, such as ``firing_cka``.

    Returns:
        One list per kind, in record order. A kind with no pair carrying the
        number is left out.
    """
    grouped: dict[str, list[float]] = {}
    for record in records:
        if key not in record:
            continue
        name = (group_of(record["a"]) if same_configuration(record)
                else "across")
        grouped.setdefault(name, []).append(record[key])
    return {name: values for name, values in sorted(grouped.items())}


def representatives(pairs: list[tuple[Path, Path]],
                    records: list[dict]) -> dict[str, tuple[Path, Path]]:
    """One pair of runs of each kind, for the figures that draw features.

    The numbers average over every pair, because a single pair cannot separate
    a real difference from seed noise. The per-feature figures cannot average:
    feature seventeen of one run is not feature seventeen of another, so there
    is nothing to average over. They show one pair of each kind as an example,
    and the numbers beside them are what says whether that example is typical.

    The first pair of each kind is taken, which is a run order rather than a
    choice about which looks better.

    Args:
        pairs: the run directories compared, in the order they were compared.
        records: what each comparison produced, in the same order.

    There is a seed pair per objective, not one. Keeping only the first one
    met is not a neutral tiebreak: the runs are sorted, so it picks the same
    objective every time, and the other objective's own ceiling is never
    drawn. Since the two objectives differ on exactly that, each gets a panel
    of its own, labelled with the objective it came from.

    Returns:
        One entry per objective's seed pair, labelled by that objective, plus
        ``across`` for the comparison. Each is a pair of run directories. A
        kind with no pairs is left out.
    """
    out: dict[str, tuple[Path, Path]] = {}
    for (path_a, path_b), record in zip(pairs, records):
        kind = (group_of(record["a"]) if same_configuration(record)
                else "across")
        out.setdefault(kind, (Path(path_a), Path(path_b)))
    return out


# ----------------------------------------------------------------------
# comparing what the features respond to, rather than what they look for
#
# Everything above compares weights: the direction each feature reads, or the
# direction it writes. That is the whole of a dictionary as an object, and it
# is not the whole of what a dictionary does.
#
# Under TopK a feature's direction does not decide whether it fires. Only k of
# the dictionary are allowed through on any token and which ones win is settled
# by competition across every feature at once, so a feature can be looking for
# something very close to what arrived, lose its place, and never fire. Two
# coders can therefore be looking for near-identical things and still respond
# to different tokens, and no reading of the weights can see it.
#
# What follows answers the other question: given the same tokens, do the two
# coders' features switch on together. It needs the tokens, which means the
# backbone has to run, because the per-token firing was never stored. A run
# counted how often each feature fired and threw the detail away; keeping it
# would be gigabytes per run.
# ----------------------------------------------------------------------

def load_coder(path: Path, device: torch.device | str = "cpu"):
    """A trained coder, rebuilt from its checkpoint and able to run.

    The rest of this module reads weight tensors out of a checkpoint and never
    builds anything. This one has to, because a firing pattern is what a coder
    produces rather than what it contains.

    The widths come from the weights themselves rather than from the
    configuration, so a coder is always rebuilt at the size it was trained at.
    Only the sparsity settings are read from the run's recorded parameters,
    since nothing in the weights says how many features were allowed through.

    Args:
        path: a run directory, or a checkpoint inside one.
        device: where the coder should end up.

    Returns:
        The coder, in evaluation mode, with its trained weights loaded.

    Raises:
        FileNotFoundError: if the run recorded no parameters, which means the
            sparsity settings cannot be recovered.
    """
    from stitch.coder import SparseCoder

    path = Path(path)
    checkpoint = latest_checkpoint(path) if path.is_dir() else path
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["coder"]

    parameters = run_directory(checkpoint) / "params.json"
    if not parameters.is_file():
        raise FileNotFoundError(
            f"{parameters} is missing, so the sparsity the coder was trained "
            f"under cannot be recovered and it cannot be run")
    recorded = json.loads(parameters.read_text())

    d_latent, d_in = state["encoder.weight"].shape
    d_out = state["decoder.weight"].shape[0]

    mode = recorded.get("coder.sparsity.mode", "topk")
    k = recorded.get("coder.sparsity.k")
    if mode == "topk" and k is None:
        k = max(1, round(recorded["coder.sparsity.k_frac"] * d_in))

    coder = SparseCoder(
        d_in=d_in, d_out=d_out, expansion=d_latent // d_in, sparsity=mode, k=k,
        normalize_decoder=recorded.get("coder.sparsity.normalize_decoder", True))
    coder.load_state_dict(state)
    return coder.to(device).eval()


#: Tokens per piece the CKA estimate is computed over. The estimator builds a
#: tokens by tokens matrix for each piece, so a batch of the evaluation stream,
#: 25,216 tokens, is cut into pieces of this size. The estimate is unbiased for
#: any piece size, so this sets memory and speed and not what is measured.
CKA_CHUNK = 1024

#: The fewest tokens the estimator is defined on: it divides by the token
#: count less three.
CKA_MINIMUM = 4


def _single_precision_gram(x: Tensor, y: Tensor) -> Tensor:
    """The linear kernel, multiplied in single precision and handed on in double.

    The products are where the time goes and single precision is enough for
    them: each entry is a sum of a few hundred non-negative products. The
    estimator then adds and subtracts sums over the whole matrix, which is
    where single precision loses digits, so that part runs in double.
    """
    return (x.to(torch.float32) @ y.to(torch.float32).T).to(torch.float64)


def song_hsic(x: Tensor, y: Tensor) -> Tensor:
    """HSIC between two sets of codes over the same tokens, unbiased in the tokens.

    The library's estimator after Song et al. (2007), with a linear kernel. It
    corrects for the tokens being a sample and for nothing else, so it
    estimates the dependence between these two dictionaries as they are. The
    library's default, after Chun et al. (2025), also treats the features as a
    sample from a larger population and drops every feature's pairing with
    itself; in a sparse dictionary nearly all of a dictionary's dependence on
    itself sits in those pairings, so its estimate of the denominator falls to
    near zero or below and the ratio is not a CKA.

    Args:
        x: ``(tokens, features_a)``.
        y: ``(tokens, features_b)``, the same tokens in the same order.

    Returns:
        A scalar, in double precision.
    """
    from nn_lib.analysis.similarity.cka import HSICEstimator, hsic

    return hsic(x, y, estimator=HSICEstimator.SONG2007,
                kernel_x=_single_precision_gram, kernel_y=_single_precision_gram)


@torch.no_grad()
def firing_correlation(coder_a, coder_b, batches, source_key: str, tokens: int | None,
                       scale_a: float = 1.0, scale_b: float = 1.0,
                       binary: bool = False, null: bool = False,
                       device: torch.device | str = "cpu",
                       seed: int = 0, cka: bool = False,
                       cka_chunk: int = CKA_CHUNK) -> dict:
    """How together every feature of one coder fires with every feature of the other.

    Accumulated in one streaming pass rather than materialised: the per-token
    firings of a twelve thousand feature dictionary over a million tokens are
    gigabytes, while the sums this needs are a matrix of features by features
    and two vectors.

    Both coders are fed the same batch at the same moment, which is the whole
    point and is also why this cannot be done inside a training run, where only
    one of the two coders exists.

    Args:
        coder_a: one trained coder, already on ``device``.
        coder_b: the other. Both must read the same layer.
        batches: an activation stream, usually over the evaluation split.
        source_key: the layer both coders read. The tokens must arrive
            unscaled, since each coder has its own scale applied below.
        tokens: how many to read before stopping. None reads the stream to
            its end, which for a single pass over the evaluation split is
            every token in it, once.
        scale_a: the scalar ``coder_a``'s layer was divided by during its run.
        scale_b: the same for ``coder_b``. Separate rather than shared,
            because the scalars are measured from the first tokens of a
            shuffled training loader and that shuffle is seeded, so two runs
            differing only by seed can record different ones. A coder handed
            tokens in another run's units sees shifted pre-activations, and
            under TopK a shift changes which features win the competition, with
            nothing to signal it because the widths still match.
        binary: compare whether features fired rather than how hard. Firing
            alone answers "do these two respond to the same inputs" and nothing
            else; the values also carry how strongly, so a feature that is a
            scaled copy of another still matches and one that fires on the same
            tokens but weakly scores lower.
        null: also build a second matrix with one coder's rows shuffled within
            each batch, which destroys the token-by-token correspondence while
            leaving every feature's own firing rate alone. Whatever correlation
            survives that is what two unrelated dictionaries of these shapes
            and these firing rates reach by chance, which is the floor the real
            matrix is read against. Accumulated in the same pass, so the
            backbone runs once rather than twice.
        device: where to run.
        seed: for the shuffle, so a floor is reproducible.
        cka: also measure linear CKA between the two coders' codes, in the
            same pass, from the same codes the correlation reads, so under
            ``binary`` it is CKA between the firing patterns. Accumulated the
            way the library's streaming CKA accumulates it, one HSIC estimate
            per piece summed over the stream, with :func:`song_hsic`. With
            ``null``, also measured with the same shuffled order the
            correlation floor uses.
        cka_chunk: tokens per piece for the CKA estimate.

    Returns:
        ``correlation``, ``(features_a, features_b)`` in ``[-1, 1]`` and zero
        wherever a feature never varied, since a feature that never fired
        correlates with nothing; ``rate_a`` and ``rate_b``, the share of tokens
        each feature fired on, measured over these tokens so the frequency
        bands belong to this pass and not a different one; ``tokens``, how many
        were read; and ``null``, the same matrix with the correspondence
        destroyed, when it was asked for. With ``cka``, also ``cka`` and, with
        ``null``, ``cka_null``.

    Raises:
        ValueError: if the stream produced nothing, the two coders read
            different widths and so cannot be fed the same tokens, or ``cka``
            was asked for and either coder's codes do not vary, which leaves
            nothing to normalise by.
    """
    if coder_a.d_in != coder_b.d_in:
        raise ValueError(
            f"the coders read different widths, {coder_a.d_in} and "
            f"{coder_b.d_in}, so they cannot be given the same tokens")

    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    width_a, width_b = coder_a.d_latent, coder_b.d_latent
    vector = lambda size: torch.zeros(size, dtype=torch.float64, device=device)

    # The one object in this loop whose size matters, and the one that does not
    # need the precision. Double precision runs at a fraction of single on a
    # GPU, a small fraction on consumer hardware, and this is a matrix of
    # features by features accumulated once per batch: in double it is the
    # whole cost of the comparison. The vectors beside it are twelve thousand
    # numbers long, so they stay in double, where the variance is worked out
    # as a difference of two similar quantities and the precision is worth
    # having.
    matrix = lambda: torch.zeros(width_a, width_b, dtype=torch.float32,
                                 device=device)

    cross = matrix()
    shuffled = matrix() if null else None
    sum_a, sum_b = vector(width_a), vector(width_b)
    square_a, square_b = vector(width_a), vector(width_b)
    fired_a, fired_b = vector(width_a), vector(width_b)
    seen = 0

    # The three HSIC sums CKA is the ratio of, and the fourth for its floor.
    # The library's streaming CKA sums one estimate per batch without weighting
    # by its size, since each is an unbiased estimate of the same quantity;
    # the same is done here, one estimate per piece.
    hsic_aa = hsic_bb = hsic_ab = hsic_null = 0.0

    for batch in batches:
        if tokens is not None and seen >= tokens:
            break
        x = batch[source_key].to(device)

        # Each coder in the units it was trained in, which are not necessarily
        # the same units.
        latents_a = coder_a.encode(x * scale_a)
        latents_b = coder_b.encode(x * scale_b)

        # Counted before anything is thresholded, so the rates describe the
        # dictionaries and not the comparison.
        fired_a += (latents_a > 0).to(torch.float64).sum(dim=0)
        fired_b += (latents_b > 0).to(torch.float64).sum(dim=0)

        if binary:
            latents_a = (latents_a > 0).to(torch.float32)
            latents_b = (latents_b > 0).to(torch.float32)
        else:
            latents_a = latents_a.to(torch.float32)
            latents_b = latents_b.to(torch.float32)

        cross += latents_a.T @ latents_b
        reordered = None
        if shuffled is not None:
            # The same tokens in a different order. Every column's own
            # statistics are untouched, so the only thing removed is which
            # token each firing belonged to.
            order = torch.randperm(latents_b.shape[0], generator=generator).to(device)
            reordered = latents_b[order]
            shuffled += latents_a.T @ reordered

        if cka:
            for start in range(0, latents_a.shape[0], cka_chunk):
                piece_a = latents_a[start:start + cka_chunk]
                if piece_a.shape[0] < CKA_MINIMUM:
                    continue
                piece_b = latents_b[start:start + cka_chunk]
                hsic_aa += float(song_hsic(piece_a, piece_a))
                hsic_bb += float(song_hsic(piece_b, piece_b))
                hsic_ab += float(song_hsic(piece_a, piece_b))
                if reordered is not None:
                    hsic_null += float(song_hsic(
                        piece_a, reordered[start:start + cka_chunk]))

        sum_a += latents_a.sum(dim=0, dtype=torch.float64)
        sum_b += latents_b.sum(dim=0, dtype=torch.float64)
        square_a += (latents_a * latents_a).sum(dim=0, dtype=torch.float64)
        square_b += (latents_b * latents_b).sum(dim=0, dtype=torch.float64)
        seen += x.shape[0]

    if seen == 0:
        raise ValueError("the activation stream produced no batches")

    # Worked out in double, where the variance is a difference of two similar
    # quantities, then brought down to single for the broadcast against the
    # matrix, where the precision would buy nothing and the memory is real.
    mean_a, mean_b = sum_a / seen, sum_b / seen
    # Clamped at zero because a feature that never varies has a variance that
    # is zero up to rounding, and rounding can put it just below.
    deviation_a = (square_a / seen - mean_a * mean_a).clamp_min(0).sqrt()
    deviation_b = (square_b / seen - mean_b * mean_b).clamp_min(0).sqrt()

    mean_a, mean_b = mean_a.to(torch.float32), mean_b.to(torch.float32)
    scale = (deviation_a.to(torch.float32)[:, None]
             * deviation_b.to(torch.float32)[None, :])

    def normalise(total):
        covariance = total / seen - mean_a[:, None] * mean_b[None, :]
        # A feature that never fired, or fired on every token, has nothing to
        # correlate. Zero rather than a division, which is the honest value: it
        # co-varies with nothing because it does not vary.
        out = torch.where(scale > 0, covariance / scale.clamp_min(1e-12),
                          torch.zeros_like(covariance))
        return out.clamp(-1.0, 1.0).cpu()

    result = {
        "correlation": normalise(cross),
        "rate_a": (fired_a / seen).to(torch.float32).cpu(),
        "rate_b": (fired_b / seen).to(torch.float32).cpu(),
        "tokens": seen,
    }
    if shuffled is not None:
        result["null"] = normalise(shuffled)

    if cka:
        if hsic_aa <= 0 or hsic_bb <= 0:
            raise ValueError(
                "a coder's codes do not vary over these tokens, so there is "
                "nothing to normalise CKA by")
        scale = math.sqrt(hsic_aa * hsic_bb)
        result["cka"] = hsic_ab / scale
        if shuffled is not None:
            # Normalised by the same two self terms: shuffling one side's
            # order leaves how that side depends on itself unchanged.
            result["cka_null"] = hsic_null / scale
    return result


# ----------------------------------------------------------------------
# the token stream, once
#
# Every pair's firing pass reads the same evaluation split through the same
# backbone in the same order, so the backbone's output is the same every time.
# Written once to disk and read back for each pair, it is computed once per
# comparison instead of once per pair, and comparisons running side by side
# read one copy of it.
# ----------------------------------------------------------------------

STREAM_MANIFEST = "stream.json"


def write_stream(batches, folder: Path) -> int:
    """Every batch of a stream, written to disk in order.

    Each batch is written exactly as it arrived, every layer it carries in its
    own dtype, so reading it back gives the same tensors in the same batches,
    and anything accumulated batch by batch, such as the floor's shuffle within
    each batch, comes out the same as reading the stream itself.

    Args:
        batches: the stream, usually one pass over the evaluation split.
        folder: where to write it. Made if missing.

    Returns:
        How many batches were written.

    Raises:
        ValueError: if the stream produced nothing.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    keys: list[str] = []
    for batch in batches:
        # Cloned so each file holds its own batch and not the larger tensor a
        # batch may be a view into.
        torch.save({key: value.detach().cpu().clone() for key, value in batch.items()},
                   folder / f"batch_{count:06d}.pt")
        keys = list(batch)
        count += 1
    if count == 0:
        raise ValueError("the stream produced no batches")
    (folder / STREAM_MANIFEST).write_text(json.dumps({"batches": count, "keys": keys}))
    return count


def read_stream(folder: Path):
    """The batches :func:`write_stream` wrote, in the order it wrote them.

    Memory-mapped, so comparisons reading the same files share one copy in
    memory.

    Raises:
        FileNotFoundError: if nothing complete was written there.
    """
    folder = Path(folder)
    manifest = folder / STREAM_MANIFEST
    if not manifest.is_file():
        raise FileNotFoundError(f"no complete stream under {folder}")
    count = json.loads(manifest.read_text())["batches"]
    for index in range(count):
        yield torch.load(folder / f"batch_{index:06d}.pt", mmap=True,
                         weights_only=True)


# ----------------------------------------------------------------------
# comparing pairs side by side
# ----------------------------------------------------------------------

#: Set in each worker process: the lock the firing passes share the device
#: through.
_DEVICE_LOCK = None


def start_worker(lock) -> None:
    """Each worker process: the shared device lock, and one thread.

    numpy and torch each start one thread per core by default; a worker per
    core, each starting a thread per core, would leave every core contended.
    """
    global _DEVICE_LOCK
    _DEVICE_LOCK = lock
    torch.set_num_threads(1)


def compare_pair(task: dict) -> tuple[int, dict, dict | None]:
    """One pair of runs, every reading asked for.

    The same calls, with the same arguments, whether it runs in a worker or in
    the main process, so the record does not depend on where it was made.

    Returns:
        The pair's index, its record, and the per-feature firing material when
        this pair is the one its kind's feature figures are drawn from.
    """
    a, b = task["a"], task["b"]
    record = compare_runs(a, b, task["close"], drop_dead=task["drop_dead"],
                          keep_distribution=task["drawing"], assign=task["assigning"],
                          bands=task["bands"], with_pairing=task["firing"],
                          soft=task["softening"], decoder=task["decoder"])

    detailed = None
    if task["firing"]:
        pairing = None
        if task["assigning"] and "encoder_assigned_rows" in record:
            pairing = (record["encoder_assigned_rows"],
                       record["encoder_assigned_columns"])
        record.update(compare_firing(
            a, b, read_stream(task["stream"]), task["source_key"],
            task["firing_tokens"], close=task["close"], binary=task["binary"],
            bands=task["bands"], keep_distribution=task["drawing"],
            assign=task["assigning"], null=task["null"], device=task["device"],
            pairing=pairing, keep_detail=task["wanted"], soft=task["softening"],
            cka=task["cka"], lock=_DEVICE_LOCK))
        if task["wanted"]:
            detailed = record.pop("firing_detail")

    return task["index"], record, detailed


# ----------------------------------------------------------------------
# reading a score matrix
#
# The weight readings build their scores from two sets of directions, as a
# matrix product. A firing reading arrives with the matrix already built and
# nothing to build it from, so these take the matrix itself. The field names
# match the weight readings', so the same summarising machinery reads both.
# ----------------------------------------------------------------------

def scores_similarity(scores: Tensor, close: float = 0.9,
                      keep_distribution: bool = False) -> dict:
    """:func:`similarity`, read off a matrix that is already built.

    Args:
        scores: ``(features_a, features_b)``.
        close: the value above which two features count as the same.
        keep_distribution: also return the shape of the best-match scores.

    Returns:
        The same fields :func:`similarity` returns.
    """
    if scores.numel() == 0:
        raise ValueError("an empty dictionary cannot be compared")

    forward = scores.max(dim=1).values
    backward = scores.max(dim=0).values

    out = {
        "mean_a_to_b": float(forward.mean()),
        "mean_b_to_a": float(backward.mean()),
        "mean": float((forward.mean() + backward.mean()) / 2),
        "median_a_to_b": float(forward.median()),
        "matched_a_to_b": float((forward >= close).float().mean()),
        "matched_b_to_a": float((backward >= close).float().mean()),
    }
    if keep_distribution:
        out["histogram"] = histogram(torch.cat([forward, backward]))
    return out


def scores_assignment(scores: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """:func:`assignment`, read off a matrix that is already built."""
    if scores.numel() == 0:
        raise ValueError("an empty dictionary cannot be compared")

    from scipy.optimize import linear_sum_assignment

    rows, columns = linear_sum_assignment(scores.numpy(), maximize=True)
    rows, columns = torch.as_tensor(rows), torch.as_tensor(columns)
    return rows, columns, scores[rows, columns]


def scores_assigned_similarity(scores: Tensor, close: float = 0.9,
                               keep_distribution: bool = False,
                               frequencies: Tensor | None = None,
                               bands: int = 4,
                               with_pairing: bool = False) -> dict:
    """:func:`assigned_similarity`, read off a matrix that is already built.

    ``with_pairing`` hands back which feature was paired with which, for the
    same reason its counterpart does: the figures that draw individual features
    need the pairing, and solving the assignment again to get it is the slow
    half of this whole module.
    """
    rows, columns, paired = scores_assignment(scores)

    out = {
        "assigned_mean": float(paired.mean()),
        "assigned_median": float(paired.median()),
        "assigned_matched": float((paired >= close).float().mean()),
        "assigned_pairs": int(paired.numel()),
    }

    if frequencies is not None:
        banded = by_frequency(paired, frequencies[rows], bands)
        if banded is not None:
            out["assigned_by_frequency"] = banded

    if keep_distribution:
        out["assigned_histogram"] = histogram(paired)
    if with_pairing:
        out["assigned_rows"] = rows
        out["assigned_columns"] = columns
    return out


def along_pairing(scores: Tensor, rows: Tensor, columns: Tensor) -> Tensor:
    """The score each pair of an existing pairing reaches in another reading.

    The question the weight pairing cannot answer about itself: the features it
    matched by direction, do they actually fire on the same tokens. This reads
    the firing matrix at the positions the weight pairing chose, rather than
    searching the firing matrix for a pairing of its own.

    Args:
        scores: ``(features_a, features_b)``, the other reading.
        rows: indices into ``a``, from an assignment.
        columns: the matching indices into ``b``.

    Returns:
        One score per pair, in the order the pairing gave them.
    """
    return scores[rows, columns]


def detail_from_scores(scores: Tensor, rows: Tensor, columns: Tensor,
                       rate_a: Tensor, rate_b: Tensor,
                       squares: int = SQUARES, ribbons: int = RIBBONS,
                       block: int = BLOCK) -> dict:
    """:func:`detail`, built from a matrix that is already paired.

    The weight version loads two dictionaries and works the matrix out. This
    one is handed both, because the firing matrix is expensive to produce and
    already exists by the time anything wants to draw it, and because the
    pairing has already been solved.

    Args:
        scores: ``(features_a, features_b)``.
        rows: indices into ``a``, from the pairing on ``scores``.
        columns: the matching indices into ``b``.
        rate_a: how often each feature of ``a`` fired, for the ordering.
        rate_b: the same for ``b``.
        squares: how many per-feature scores to sample, spread evenly across
            the dictionary.
        ribbons: how many pairs to return.
        block: the side of the square piece of ``scores`` to return.

    Returns:
        The same fields :func:`detail` returns.
    """
    paired = scores[rows, columns]
    rank_a = _ranks(rate_a, scores.shape[0])
    rank_b = _ranks(rate_b, scores.shape[1])

    step = max(rows.numel() // max(ribbons, 1), 1)
    chosen = torch.arange(0, rows.numel(), step)[:ribbons]
    active = rank_a[rows].argsort()[:block]

    every = _per_feature(rows, paired, scores.shape[0])

    return {
        "full": every.tolist(),
        "squares": every[_spread(every.numel(), squares)].tolist(),
        "pairs": [[float(rank_a[rows[index]]), float(rank_b[columns[index]]),
                   float(paired[index])] for index in chosen.tolist()],
        "block": scores[rows[active]][:, columns[active]].tolist(),
        "features": int(rows.numel()),
    }


def compare_firing(path_a: Path, path_b: Path, batches, source_key: str,
                   tokens: int | None, close: float = 0.9, binary: bool = False,
                   bands: int = 4, keep_distribution: bool = False,
                   assign: bool = True, null: bool = True,
                   device: torch.device | str = "cpu",
                   pairing: tuple[Tensor, Tensor] | None = None,
                   keep_detail: bool = False, seed: int = 0,
                   soft: bool = False, cka: bool = False,
                   lock=None) -> dict:
    """Two runs compared by what their features respond to.

    One stream feeds both coders, so every number here is measured on the same
    tokens in the same order, and the floor is measured in the same pass.

    Unlike the weight readings, this one is meaningful across the two
    objectives without qualification. The decoders live in different models'
    spaces and cannot be compared; the encoders can, because both read the same
    activation. Firing is a step further still: it is a property of what the
    coder did rather than of the space it did it in, so there is nothing about
    the two objectives that makes it harder to read than within one.

    Args:
        path_a: a run directory or checkpoint.
        path_b: the run it is compared against.
        batches: an activation stream over the evaluation split.
        source_key: the layer both coders read.
        tokens: how many to read. None reads the stream to its end.
        close: the correlation above which two features count as responding to
            the same inputs.
        binary: compare whether features fired rather than how hard.
        bands: how many firing-frequency bands to split the pairing into.
        keep_distribution: also record the shapes, for the figures.
        assign: also pair one-to-one, as the weight reading does.
        null: also measure what this pair reaches with the token
            correspondence destroyed, which is the floor the numbers are read
            against. Measured in the same pass, so it costs a second matrix
            and no second run of the backbone.
        device: where to run.
        pairing: ``(rows, columns)`` from the weight comparison. Given, the
            firing scores along that pairing are reported too, which is the
            question the weight pairing cannot answer about itself: whether
            the features it matched by direction behave alike.
        keep_detail: also hand back the per-feature material the figures that
            draw individual features need, taken from the matrix while it is
            still in hand. It is tensors and lists rather than numbers and is
            stripped before anything is written out. Needs ``assign``, since
            those figures are drawn against the pairing.
        seed: for the shuffle the floor uses.
        soft: also soft match the two, under ``firing_soft_`` names, and the
            floor under ``firing_null_soft_`` names. This is the reading the
            soft matching score was defined on: correlations between units
            over the same inputs.
        cka: also measure linear CKA between the two coders' codes, as
            ``firing_cka``, and with ``null`` its floor, as
            ``firing_null_cka``, from the same shuffled order.
        lock: held while the pass over the tokens runs, and released before
            the pairings are solved. Comparisons running side by side share
            the device through it, so only as many passes run at once as the
            lock allows, while the solves, which run on the CPU, carry on in
            parallel. None runs the pass without one.

    Returns:
        ``firing_`` fields mirroring the weight reading's, the
        ``firing_null_`` floor when it was measured, and
        ``firing_along_weights`` when a weight pairing was given.
    """
    coder_a = load_coder(path_a, device)
    coder_b = load_coder(path_b, device)

    # Each coder in its own units. Read from the runs rather than shared,
    # because two runs differing only by seed can have measured different
    # scalars and a coder given another run's units is being asked a different
    # question with nothing to show for it.
    scale_a = load_scales(path_a)[source_key]
    scale_b = load_scales(path_b)[source_key]

    with lock if lock is not None else contextlib.nullcontext():
        measured = firing_correlation(coder_a, coder_b, batches, source_key, tokens,
                                      scale_a=scale_a, scale_b=scale_b,
                                      binary=binary, null=null, device=device,
                                      seed=seed, cka=cka)
        # Everything the pass kept is already on the CPU. The coders and the
        # matrices it built on the card go back to the card here, before the
        # lock is released: PyTorch otherwise keeps freed memory reserved in
        # this process, and a worker solving on the CPU would go on holding
        # card memory the next pass needs.
        del coder_a, coder_b
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    scores = measured["correlation"]

    record = {f"firing_{key}": value for key, value in
              scores_similarity(scores, close, keep_distribution).items()}

    if assign:
        assigned = scores_assigned_similarity(
            scores, close, keep_distribution, measured["rate_a"], bands,
            with_pairing=keep_detail)
        if keep_detail:
            record["firing_detail"] = detail_from_scores(
                scores, assigned.pop("assigned_rows"),
                assigned.pop("assigned_columns"),
                measured["rate_a"], measured["rate_b"])
        for key, value in assigned.items():
            record[f"firing_{key}"] = value

    if soft:
        for key, value in scores_soft_similarity(scores, close,
                                                 keep_distribution).items():
            record[f"firing_{key}"] = value

    if "null" in measured:
        floor = measured["null"]
        for key, value in scores_similarity(floor, close,
                                            keep_distribution).items():
            record[f"firing_null_{key}"] = value
        if assign:
            for key, value in scores_assigned_similarity(
                    floor, close, keep_distribution).items():
                record[f"firing_null_{key}"] = value
        if soft:
            for key, value in scores_soft_similarity(floor, close,
                                                     keep_distribution).items():
                record[f"firing_null_{key}"] = value

    if cka:
        record["firing_cka"] = measured["cka"]
        if "cka_null" in measured:
            record["firing_null_cka"] = measured["cka_null"]

    if pairing is not None:
        rows, columns = pairing
        along = along_pairing(scores, rows, columns)
        record["firing_along_weights"] = float(along.mean())
        record["firing_along_weights_matched"] = float((along >= close).float().mean())
        if keep_distribution:
            record["firing_along_weights_histogram"] = histogram(along)

    record.update({
        "firing_tokens": float(measured["tokens"]),
        "firing_scale_a": float(scale_a),
        "firing_scale_b": float(scale_b),
        "firing_binary": bool(binary),
        "firing_width_a": int(scores.shape[0]),
        "firing_width_b": int(scores.shape[1]),
    })
    return record

# ----------------------------------------------------------------------
# every pair of objectives at every depth, as one table
# ----------------------------------------------------------------------

#: Every chain a comparison summarises, as ``(key, reading, way of comparing)``.
#: The key is where the chain sits in the summary; the decoder's best match is
#: the summary itself, under ``decoder``.
MEASURES = (
    ("encoder", "encoder", "best match"),
    ("encoder_assigned", "encoder", "one-to-one"),
    ("encoder_soft", "encoder", "soft matching"),
    ("firing", "firing", "best match"),
    ("firing_assigned", "firing", "one-to-one"),
    ("firing_soft", "firing", "soft matching"),
    ("firing_cka", "firing", "linear CKA"),
    ("decoder", "decoder", "best match"),
    ("assigned", "decoder", "one-to-one"),
    ("soft", "decoder", "soft matching"),
)


def chain_of(summary: dict, key: str) -> dict | None:
    """One chain of a comparison's summary, None where it was not measured.

    The decoder's chains count only where the comparison recorded that its
    decoders share a space; a file written before that was recorded is read
    as it always was.
    """
    if key in ("decoder", "assigned", "soft") and summary.get("decoder_comparable") is False:
        return None
    chain = summary if key == "decoder" else summary.get(key)
    return chain if isinstance(chain, dict) else None


def position_rows(comparisons: dict[str, dict[str, dict]],
                  names: dict[str, str]) -> list[dict]:
    """Every position every comparison holds, one row each.

    Args:
        comparisons: depth to pair to that pair's comparison summary.
        names: each objective's full name, as the summaries carry it, to the
            short one the rows use.

    Returns:
        One row per measure, depth, pair and ceiling: ``measure`` (the summary
        key), ``depth``, ``pair`` (the two objectives), ``ceiling_of`` (the
        objective whose seed repeats are the ceiling), ``position``,
        ``across``, ``ceiling`` and ``floor``. A pair a measure does not apply
        to, or whose position could not be worked out, has no row.
    """
    rows = []
    for depth, pairs in comparisons.items():
        for pair, summary in pairs.items():
            for key, _, _ in MEASURES:
                chain = chain_of(summary, key)
                if not chain:
                    continue
                across = (chain.get("across") or {}).get("mean")
                objectives = tuple(names.get(name, name) for name in (chain.get("within") or {}))
                for name, entry in (chain.get("within") or {}).items():
                    if not isinstance(entry, dict) or entry.get("position") is None:
                        continue
                    rows.append({
                        "measure": key, "depth": depth, "pair": pair,
                        "objectives": list(objectives),
                        "ceiling_of": names.get(name, name),
                        "position": entry["position"], "across": across,
                        "ceiling": entry["mean"], "floor": chain.get("random"),
                    })
    return rows


def depth_order(depth: str) -> float:
    """Where a depth such as ``add_12`` sorts: by its number."""
    digits = "".join(character for character in str(depth) if character.isdigit())
    return float(digits) if digits else float("inf")