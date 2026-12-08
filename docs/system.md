# How it works

[Back to the overview](../README.md)

A run goes through five stages. Each has its own module in `stitch/` and its
own script in `scripts/`.

```
layer sweep -> training -> evaluation and gates -> dictionary comparison -> figures and pages
```

## 1. Layer sweep

`stitch/sweep.py`, `scripts/sweep.py`

Both models are traced into graphs with `torch.fx` and cut at matched residual
additions, `add_N`. At every depth a linear map from A's activation to B's is
fitted in closed form and scored by explained variance on held-out tokens. The
ranking is written to `sweeps/`, and the four cut points are chosen from it.

## 2. Training

`stitch/coder.py`, `stitch/train.py`, `stitch/run.py`, `scripts/run.py`, `scripts/grid.py`

The coder is a TopK sparse autoencoder with $m = 16d$ features. It reads A's
activation at the cut and is trained toward one of four targets:

| Case | Writes into | Loss |
|---|---|---|
| 1 | A's layer | reconstruct A's activation |
| 2 | B's layer | reconstruct B's activation |
| 3 | B's layer | match B's output, through B's remaining layers |
| 4 | B's layer | cross-entropy against the true labels, through B's remaining layers |

Activations are scaled per layer to a common norm and centred by their
geometric median. Decoder columns stay at unit norm, and an auxiliary loss
gives dead features a gradient. For cases 1 and 2 the coder trains on token
batches, from the backbones or from a disk cache. For cases 3 and 4 it sits
between A's cut and B's, and each step runs B's remaining layers forward and
backward. Every run is identified by a hash of its resolved configuration
(see [CONFIG.md](../CONFIG.md)).

## 3. Evaluation and gates

`stitch/evaluate.py`

On held-out data each run records sparsity, feature usage and firing
frequency, and the stitched model's top-1 accuracy and agreement with the
original model. A run is compared with others only if it passes the validity
gates: stable metrics, explained variance at least 0.8 of the linear fit
(cases 1 and 2), at most half the dictionary silent, on average at least one
and at most $0.5\,d$ features active per token, and no feature on over 90% of
tokens.

## 4. Dictionary comparison

`stitch/compare.py`, `scripts/compare.py`, `scripts/compare_summary.py`

Every pair of runs at a depth is compared, by three readings of each feature:

- **encoder direction**, the row of the encoder that selects it
- **decoder direction**, the column of the decoder it writes (cases 2, 3 and 4)
- **firing pattern**, the held-out tokens it is active on

and by four ways of comparing:

- **best match**: each feature's closest counterpart
- **one-to-one pairing**: each feature paired with exactly one counterpart
- **soft matching**: weight moved between the two dictionaries by optimal transport
- **linear CKA**: the two codes compared whole, on the firing reading

Dead features are left out. Each score is placed between two references,
random dictionaries and two seeds of the same case:

$$\pi = \frac{\bar s_{\mathrm{across}} - \bar s_{\mathrm{rand}}}{\bar s_{\mathrm{within}} - \bar s_{\mathrm{rand}}}$$

## 5. Figures and pages

`stitch/plots.py`, `scripts/plot.py`, `scripts/results_pages.py`

The programme scripts draw by-depth figures for every case, per-pair
comparison figures, and the position of every pair across depths.
`scripts/results_pages.py` turns those figure directories into the
[results pages](results/index.md).