# What the Stitch Learns

Sparse cross-coders for comparing representations in vision models.

Meet Kumar Sukhwani, MS Computer Science, Rochester Institute of Technology.
Advisor: Prof. Richard Lange.

[Setup](docs/setup.md) · [How it works](docs/system.md) ·
[Commands](docs/commands.md) · [Configuration](CONFIG.md) ·
[Results](docs/results/index.md) · [References](docs/references.md)

---

## The question

**Model stitching** tests whether two networks are similar by feeding one
network's activations into the other through a trainable connector and
measuring the hybrid's accuracy.

The **superposition hypothesis** says a network can hold more features than it
has neurons, because each neuron carries parts of several features. If so, two
networks can hold the same features, yet the usual linear connector cannot
separate features that share a neuron; it only remaps neurons:

$$M^\star a = \Phi_B \Phi_A^{+} \Phi_A z \;\ne\; \Phi_B z$$

A **sparse coder** can. It expands to $m \gg d$ slots and, through a
non-linearity, keeps only the few features each input has. This project puts
one in the stitching slot.

![Figure 1](docs/assets/figure1_linear_vs_sparse.png)

**Figure 1.** A linear stitch remaps neurons; a sparse coder separates features.

The same coder can be trained toward different targets. If the networks share
features, the dictionary it learns should not depend much on the target:

> **Does what a stitching layer learns depend on what it was asked to reproduce?**

Same coder, cut point, width, sparsity and initialization. Only what the loss
compares changes:

| Case | Trained toward |
|---|---|
| 1 | model A's own activation, $\hat t \approx a_A^L$ |
| 2 | model B's activation, $\hat t \approx a_B^L$ |
| 3 | model B's output, $f_B^{>L}(\hat t) \approx f_B^{>L}(a_B^L)$ |
| 4 | the true label, $f_B^{>L}(\hat t) \to y$ |

---

## Method

**The sparse coder.** $m = 16d = 12{,}288$ features, $k = 115$ active per token:

$$z = \mathrm{TopK}\big(\mathrm{ReLU}(W_e(x - b_{\mathrm{pre}}) + b_e)\big), \qquad \hat t = W_d z + b_d$$

Unit-norm dictionary columns, an encoder initialized separately from the
decoder, and an auxiliary loss that keeps silent features training.

**Stitching by graph surgery.** Both models are cut at the same residual
addition, `add_N`; A's first half, the coder and B's second half then run as
one model.

![Figure 2](docs/assets/figure2_stitched_model.png)

**Figure 2.** The stitched model. Each numbered circle joins what that case's
loss compares.

**Where to cut.** `add_4`, `add_12`, `add_20` and `add_24` were chosen from a
closed-form linear fit.

![Figure 3](docs/assets/figure3_linear_fit.png)

**Figure 3.** Held-out linear fit at each depth. Orange: the four cuts.

**Setup.** Two ViT-B/16 models with no shared training history, AugReg (A) and
DeiT (B). ImageNet-100. 400M tokens per run, five seeds, learning rate
$10^{-4}$ (cases 1 and 2) or $5 \times 10^{-4}$ (cases 3 and 4). One NVIDIA RTX
A6000 per run.

**Validity gates.** Each run is checked for stable metrics, explained variance
at least 0.8 of the linear fit (cases 1 and 2), at most half the dictionary
silent, on average at least one and at most $0.5\,d$ features active per token,
and no feature on over 90% of tokens.

**Comparing dictionaries.** Each feature is read by its encoder direction, its
decoder direction (cases 2, 3 and 4) and its firing pattern. Dictionaries are
compared by pairing features (best match, one-to-one, soft matching) and as
whole codes (linear CKA). Each comparison is placed between random
dictionaries and two seeds of the same case:

$$\pi = \frac{\bar s_{\mathrm{across}} - \bar s_{\mathrm{rand}}}{\bar s_{\mathrm{within}} - \bar s_{\mathrm{rand}}}$$

0 means no more alike than random; 1 means as alike as two seeds of one case.

---

## Results

### The stitched models maintain their accuracy at all cut points

| Case | `add_4` top-1 | agreement | `add_12` top-1 | agreement | `add_20` top-1 | agreement | `add_24` top-1 | agreement |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.81 | 0.97 | 0.81 | 0.96 | 0.82 | 0.95 | 0.83 | 0.92 |
| 2 | 0.78 | 0.92 | 0.79 | 0.91 | 0.86 | 0.83 | 0.93 | 0.80 |
| 3 | 0.79 | 0.86 | 0.84 | 0.85 | 0.90 | 0.83 | 0.90 (f) | 0.82 |
| 4 | 0.86 (f) | 0.79 | 0.89 | 0.79 | 0.93 | 0.78 | 0.94 | 0.79 |

| Original model | top-1 |
|---|---|
| A | 0.808 |
| B | 0.785 |

**Table 1.** Held-out images, mean of five seeds. Top-1: accuracy of the
stitched model. Agreement: share of images where it predicts the same class as
the original model whose second half it runs. (f): a seed failed a gate.

### Across cases, firing agrees more than direction

![Figure 4](docs/assets/figure4_positions.png)

**Figure 4.** One-to-one pairing, mean of both ceilings. Case 3 at `add_24` not
shown (f).

### Conclusion

- **Features learned (by directions) depend on the target:** cases 1 and 2,
  and cases 3 and 4, learn encoder and decoder directions no more alike than
  random.
- **Firing is partly shared:** across targets, matched features fire on partly
  the same tokens.

**[Browse every results figure →](docs/results/index.md)**

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
git clone -b dev-graph-surgery-fixes https://github.com/mkds622/nn-library external/nn-library
pip install -r requirements.txt
python scripts/run.py --config configs/case1_smoke.yaml --dry-run
```

Full setup is in [docs/setup.md](docs/setup.md), and every command is in
[docs/commands.md](docs/commands.md).

## Repository layout

| Path | Contents |
|---|---|
| `stitch/` | the package: configuration, models, coder, training, evaluation, comparison, plots |
| `scripts/` | command-line entry points |
| `configs/` | run configurations, one per case and purpose |
| `run_full.sh` | the case 1 and case 2 programme |
| `run_full_case34_main4.sh` | the case 3 and case 4 programme, and the comparison of all four cases |
| `grids/` | per-grid results, one file per case and depth |
| `sweeps/` | layer sweep rankings |
| `comparisons/` | dictionary comparison results |
| `figures/` | every figure the programmes draw |
| `benchmarks/` | resource benchmark outputs |
| `tests/` | tests |
| `docs/` | these pages |