# Configuration reference

Every setting that distinguishes one run from another, and what it does.

---

## How configuration is resolved

Three layers, lowest priority first:

1. dataclass defaults in `stitch/config.py`
2. a YAML file passed with `--config`
3. dotted overrides on the command line, `train.seed=3`

Later layers win. Only keys that already exist may be set, so a misspelled key
raises at load time.

```bash
python scripts/smoke_plumbing.py --config configs/case1_smoke.yaml train.seed=3 coder.expansion=32
```

The resolved configuration is written to `runs/<run>/config.yaml` and logged as
run parameters.

### Scientific notation

Values are coerced to their declared field type on load, so `lr: 1e-4` and
`lr: 1.0e-4` both give a float.

---

## Run identity

`Config.hash()` is a SHA-256 of the resolved configuration, truncated to 12
characters. Two runs with identical settings hash identically. The seed is part
of the configuration, so runs differing only by seed hash differently.

`Config.run_name()` produces `case1-smoke-x16-l1-s0-8af469`: objective, tag,
expansion, sparsity mode, seed, hash prefix.

---

## Sections

### `objective` and `tag`

| Key | Default | Meaning |
|---|---|---|
| `objective` | `case1` | Which case the run trains, below |
| `tag` | `""` | Free-text label, added to the run name |

| Value | Coder reads | Trained toward |
|---|---|---|
| `case1` | model A at layer ℓ | model A's activation at the same layer |
| `case2` | model A at layer ℓ | model B's activation at the matched layer |
| `case3` | model A at layer ℓ | model B's output, through B's remaining layers |
| `case4` | model A at layer ℓ | the true labels, through B's remaining layers |

### `dataset`

| Key | Default | Meaning |
|---|---|---|
| `name` | `imagenet-100` | Which dataset |
| `root` | `""` | Absolute path on the machine that runs this |
| `source_url` | `""` | Where the data came from. Not used by code |
| `split` / `eval_split` | `train` / `val` | Split names |
| `num_classes` | `null` | Read from the dataset when unset |
| `notes` | `""` | Free text, e.g. which published ImageNet-100 subset |
| `label_reference` | `""` | Split directory of the dataset the models were trained on. Empty when the loader already sees every class the model knows |
| `num_workers` | `8` | Loader processes. 0 runs in the main process |
| `pin_memory` | `true` | Ignored when the device is CPU |

### `models`

`models.a` is always required. `models.b` is `null` for case 1 and required for
cases 2, 3 and 4.

| Key | Default | Meaning |
|---|---|---|
| `name` | `vit_base_patch16_224` | Model identifier |
| `source` | `timm` | Library the model is loaded from: `timm` or `torchvision` |
| `pretrained` | `true` | Use the library's weights |
| `checkpoint` | `null` | Path to a local state dict, overriding the library's weights |
| `label` | `A` / `B` | Short tag used in layer keys and run names |

### `layer_pairs`

| Key | Default | Meaning |
|---|---|---|
| `count` | `3` | How many of the ranked pairs to train on |
| `ranking_file` | `null` | Written by the sweep, read by the training grid |
| `matched_depth_only` | `true` | Block *i* of A against block *i* of B |
| `explicit` | `null` | Bypasses the ranking entirely |

### `sweep`

Fits a linear stitch in closed form at each candidate depth and ranks them.

| Key | Default | Meaning |
|---|---|---|
| `depths` | `null` | `null` means every transformer block |
| `metric` | `explained_variance` | Or `accuracy`, which needs a merged model |
| `fit_tokens` | `500000` | Tokens used for the least-squares fit |
| `eval_images` | `10000` | Images used when `metric` is `accuracy` |
| `out_file` | `sweeps/layer_sweep.json` | Where the ranking goes |
| `ridge` | `1e-3` | Added to the covariance diagonal in the fit, as a fraction of its mean |

### `coder`

| Key | Default | Meaning |
|---|---|---|
| `expansion` | `16` | Dictionary width as a multiple of input width |
| `tie_decoder_init` | `true` | Start the encoder at the dictionary's transpose |

Input and output widths are read from the models.

#### `coder.sparsity`

| Key | Default | Meaning |
|---|---|---|
| `mode` | `l1` | `l1` or `topk` |
| `coeff` | `6.0` | L1 penalty weight, averaged over the dictionary. Ignored under `topk` |
| `k` | `null` | Exact active count. Ignored under `l1` |
| `k_frac` | `0.01` | Fallback for `k`, as a fraction of width |
| `normalize_decoder` | `true` | Unit-norm decoder columns |

Both mechanisms are supported because they answer different needs. TopK fixes
the active count exactly, which is what the benchmarks use and what makes them
reproducible. L1 lets the active count emerge from a penalty; under L1 the
resulting L0 is a measurement, not a setting.

#### `coder.dead_features`

| Key | Default | Meaning |
|---|---|---|
| `track_window` | `10000` | Steps over which "never fired" is judged |
| `aux_loss_coeff` | `0.0` | Weight on the auxiliary loss. `0` turns it off |
| `aux_k_frac` | `0.05` | Dead features used per token, as a fraction of the dictionary |

The auxiliary loss asks the dead features alone to fit what the live features
missed, and is added to the main loss at `aux_loss_coeff`.

### `activations`

| Key | Default | Meaning |
|---|---|---|
| `mode` | `on_the_fly` | `on_the_fly`, `cached` or `gaussian` |
| `cache_dir` | `null` | Required when `mode` is `cached` |
| `layers` | `["A@add_14"]` | What to extract, `<label>@<node name>` |
| `extraction_batch_size` | `128` | Images per backbone forward pass |
| `shuffle_buffer_tokens` | `2000000` | Token-level shuffle buffer |
| `cache_dtype` | `float16` | Or `float32` |
| `scaling` | `unit_norm` | Divide each layer by a fixed scalar so a typical token has the norm an isotropic unit-variance vector of that width would. `none` to disable |
| `scale_tokens` | `100000` | Tokens used to measure those scalars, once, at the start of a run |

- **`on_the_fly`** runs the backbones every step.
- **`cached`** writes activations once and streams them from disk.
- **`gaussian`** draws tokens from a Gaussian matched to the real activations'
  mean and covariance, as a control.

Case 1 lists one layer. Cases 2, 3 and 4 list two: the cut in A the coder
reads, and the cut in B it writes into.

### `train`

| Key | Default | Meaning |
|---|---|---|
| `tokens` | `1000000000` | Total tokens seen by the coder |
| `token_batch` | `4096` | Tokens per optimiser step |
| `lr` | `1e-4` | Learning rate |
| `optimizer` | `adam` | Or `adamw` |
| `seed` | `0` | Initialisation and data order |
| `dtype` | `float16` | Or `float32` |
| `device` | `cuda` | `cpu` for smoke runs |
| `log_every` | `100` | Steps between metric writes |
| `eval_every` | `5000` | Steps between evaluations |
| `checkpoint_every` | `25000` | Steps between checkpoints |
| `grad_clip` | `1.0` | Gradient norm clip, `null` to disable |
| `keep_checkpoints` | `2` | Newest checkpoints to retain. 0 keeps all of them |

### `logging`

| Key | Default | Meaning |
|---|---|---|
| `backend` | `jsonl` | Or `mlflow` |
| `tracking_uri` | `file:./mlruns` | Local store, or a server URL |
| `experiment` | `stitch` | MLflow experiment name |
| `run_root` | `runs` | Per-run directory for logs and artifacts |
| `level` | `INFO` | Log threshold |
| `csv_mirror` | `true` | Also write `metrics.csv`, for plotting |

### `eval`

| Key | Default | Meaning |
|---|---|---|
| `batches` | `50` | Held-out token batches the reconstruction metrics average over. `null` reads the whole split once |
| `images` | `5000` | Images used for the substitution measurement |
| `wider_tokens` | `2000000` | Tokens in a second, wider reading of the silent share |
| `linear_fit` | `1.0` | Explained variance a closed-form linear stitch reaches at this depth, from the sweep (cases 1 and 2 only) |
| `fit_fraction` | `0.8` | Share of `linear_fit` the coder must reach (cases 1 and 2 only) |
| `min_l0` | `1.0` | Below this the coder has collapsed to firing nothing |
| `max_l0_frac` | `0.5` | Active features allowed per token, as a fraction of the width of the activation being written |
| `max_allowed_silent` | `0.5` | Share of the dictionary allowed to fire on none of the evaluation tokens |
| `max_feature_frequency` | `0.9` | A feature active on more tokens than this is a bias |

These thresholds are the validity gates a run must pass before it is compared
with anything.

---

## Run directory layout

```
runs/<run-name>/
  config.yaml      the resolved configuration
  params.json      flattened parameters, as logged
  metrics.jsonl    one object per log_metrics call
  metrics.csv      the same as a table
  status.json      RUNNING, FINISHED, FAILED or KILLED
  run.log          the process log
  faults.log       C-level faults, from faulthandler
  crash.json       written only on failure
  artifacts/       checkpoints, the config, the process log

crashes/
  <timestamp>_<run>.json    every failure across every run, in one place
```

A process killed outright, by the OOM killer or SIGKILL, writes nothing. That
case shows as a `status.json` still saying RUNNING with no process behind the
recorded pid.