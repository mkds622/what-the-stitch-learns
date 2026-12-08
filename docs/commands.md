# Commands

[Back to the overview](../README.md)

Every command runs from the repository root with the virtual environment
active. Any setting can be overridden with `--set key=value`; see
[CONFIG.md](../CONFIG.md).

## Cut points

The node names a model can be cut at:

```bash
python scripts/list_cut_points.py
python scripts/list_cut_points.py --all
```

## Layer sweep

The linear fit at every depth, ranked:

```bash
python scripts/sweep.py --config configs/case2_main.yaml
```

## One run

```bash
python scripts/run.py --config configs/case1_smoke.yaml --dry-run
python scripts/run.py --config configs/case1_main.yaml
python scripts/run.py --config configs/case3_main.yaml --set train.seed=1
```

`--dry-run` prints the resolved configuration and stops. `--resume` continues
from a checkpoint.

## A grid of runs

One run per point of the axes given. Finished points are skipped, so a grid can
be restarted.

```bash
python scripts/grid.py --config configs/case2_main.yaml \
    --axis train.seed=0,1,2,3,4 \
    --set 'activations.layers=["A@add_12", "B@add_12"]' \
    --out grids/case2_add_12.json
```

A grid's results, one metric across seeds:

```bash
python scripts/grid.py --results grids/main3_case1_add_12.json --metric substituted_top1
```

## The full programmes

Cases 1 and 2, then cases 3 and 4 with the comparison of all four. Each stage
can run on its own, and `--dry-run` prints the commands without running them.

```bash
./run_full.sh case1
./run_full.sh case2
./run_full.sh report
./run_full.sh compare
./run_full.sh all --dry-run

./run_full_case34_main4.sh case3
./run_full_case34_main4.sh case4
./run_full_case34_main4.sh report
./run_full_case34_main4.sh compare
./run_full_case34_main4.sh results
```

The training stages of two cases can run at once on two cards:

```bash
GPU=1 ./run_full_case34_main4.sh case3
GPU=2 ./run_full_case34_main4.sh case4
```

## Figures for a grid

```bash
python scripts/plot.py --results grids/main3_case1_add_4.json grids/main3_case1_add_12.json \
    grids/main3_case1_add_20.json grids/main3_case1_add_24.json \
    --x depth --metric eval_l0 --linear-x --out figures/case1_l0.png
```

## Dictionary comparison

Every pair of runs in the grids given, at one depth, with every figure:

```bash
python scripts/compare.py \
    --from-grid grids/main3_case1_add_12.json grids/main3_case2_add_12.json \
                grids/main4_case3_add_12.json grids/main4_case4_add_12.json \
    --out comparisons/main4/pairs/add_12 \
    --firing --config configs/case1_main.yaml --device cuda \
    --workers 16 --gpu-slots 4 \
    --figures figures/main4/comparison_pairs/add_12 --title "block add_12"
```

`--firing` also compares firing patterns and linear CKA, which runs both coders
over held-out tokens on the GPU.

Every pair across depths, one figure per reading and way of comparing:

```bash
python scripts/compare_summary.py --comparisons comparisons/main4/pairs --out figures/main4/results
```

## Results pages

The browsable pages under `docs/results/`, from the runs, comparisons and
summaries listed in `configs/results_pages.yaml`:

```bash
python scripts/results_pages.py --spec configs/results_pages.yaml
```

## Tests

```bash
python -m pytest tests -q
```