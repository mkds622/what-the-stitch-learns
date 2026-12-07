#!/bin/bash
# The tuned case 3 and case 4 programme, main4, and the comparison of all four
# cases: train, tabulate, draw, compare, summarise.
#
# Four depths, five seeds, for case 3 and case 4 at learning rate 5e-4 and the
# other settings cases 1 and 2 ran with, then a dictionary comparison of every
# pair of the four cases at each depth, against the main3 runs of cases 1 and
# 2, and the results drawn across pairs and depths. Every training stage reuses
# runs that already finished, so the script can be stopped and started again
# without losing work.
#
# Training reads configs/case3_main.yaml and configs/case4_main.yaml; the
# settings given here are the seed, the depth, the learning rate and the tag.
# Case 3 and case 4 outputs are named main4; the case 1 and case 2 outputs of
# run_full.sh, named main3, are read by the report and the comparison.
#
#   ./run_full_case34_main4.sh case3            # train case 3
#   ./run_full_case34_main4.sh case4            # train case 4
#   ./run_full_case34_main4.sh report           # tables and figures, per case and all four
#   ./run_full_case34_main4.sh compare          # every pair of the four cases, each depth
#   ./run_full_case34_main4.sh results          # the comparison across pairs and depths
#   ./run_full_case34_main4.sh all              # everything, in order
#   ./run_full_case34_main4.sh all --dry-run    # print the commands and stop
#
# Case 3 and case 4 are separate stages so they can run at the same time on two
# cards:
#
#   GPU=1 ./run_full_case34_main4.sh case3
#   GPU=2 ./run_full_case34_main4.sh case4
#
# The comparison needs all four cases finished at a depth. WORKERS pairs of
# runs are compared at once, one CPU core each; GPU_SLOTS of them may run
# their pass over the tokens on the card at once.
set -euo pipefail

STAGE="${1:-all}"
DRY=""
[[ "${2:-}" == "--dry-run" ]] && DRY="echo"

SEEDS=0,1,2,3,4
BLOCKS=(add_4 add_12 add_20 add_24)
CASES=(case1 case2 case3 case4)
GPU=${GPU:-2}
THREADS=${THREADS:-8}
WORKERS=${WORKERS:-16}
GPU_SLOTS=${GPU_SLOTS:-4}

# Case 3 and case 4 are trained here as main4; cases 1 and 2 come from main3.
grid_of() {
  local objective="$1" block="$2"
  case "$objective" in
    case1|case2) echo "grids/main3_${objective}_${block}.json" ;;
    *)           echo "grids/main4_${objective}_${block}.json" ;;
  esac
}

# Every metric every case has, so these are drawn for all four. Explained
# variance, the baseline ratio and the tradeoff belong to cases 1 and 2, which
# rebuild an activation, and stay in run_full.sh.
METRICS=(
  eval_l0
  eval_l0_frac
  eval_effective_expansion
  eval_effective_features
  eval_frequency_gini
  eval_max_feature_frequency
  eval_dead_or_dormant
  eval_dead_or_dormant_wider
  train_dead
  substituted_top1
  agreement
  gate_passed
)

# The loss each of case 3 and case 4 is trained on, on held-out images. Its own
# figure per case: the two are different losses.
TASK_METRICS=(eval_task_loss)

mkdir -p grids logs comparisons/main4/pairs
mkdir -p figures/main4/case3 figures/main4/case4 figures/main4/all
mkdir -p figures/main4/comparison_pairs figures/main4/results

# ----------------------------------------------------------------------
# training
# ----------------------------------------------------------------------

train_case() {
  local objective="$1"
  for block in "${BLOCKS[@]}"; do
    local out="grids/main4_${objective}_${block}.json"
    local logfile="logs/main4_${objective}_${block}.log"

    echo "=== train ${objective} at ${block} -> ${out}"

    # The coder reads A at the cut and writes into B at the same depth.
    $DRY env OMP_NUM_THREADS="$THREADS" CUDA_VISIBLE_DEVICES="$GPU" \
      nice -n 10 python scripts/grid.py \
        --config "configs/${objective}_main.yaml" \
        --axis "train.seed=${SEEDS}" \
        --set "activations.layers=[\"A@${block}\", \"B@${block}\"]" \
        --set "train.lr=5e-4" \
        --set "tag=main4" \
        --out "$out" \
      2>&1 | tee -a "$logfile"
  done
}

# ----------------------------------------------------------------------
# tables and figures for case 3 and case 4
# ----------------------------------------------------------------------

report_case() {
  local objective="$1"
  local dir="figures/main4/${objective}"
  local metrics=("${METRICS[@]}" "${TASK_METRICS[@]}")

  for block in "${BLOCKS[@]}"; do
    local grid="grids/main4_${objective}_${block}.json"
    [[ -f "$grid" ]] || { echo "skipping ${grid}, not trained yet"; continue; }

    # One file per depth holding every metric's table.
    local tables="${dir}/tables_${block}.txt"
    echo "=== tables ${objective} ${block} -> ${tables}"
    $DRY rm -f "$tables"
    for metric in "${metrics[@]}"; do
      $DRY sh -c "echo '--- ${metric}' >> '${tables}'"
      $DRY sh -c "python scripts/grid.py --results '${grid}' --metric '${metric}' >> '${tables}' 2>&1"
    done
  done

  local grids=()
  for block in "${BLOCKS[@]}"; do
    [[ -f "grids/main4_${objective}_${block}.json" ]] \
      && grids+=("grids/main4_${objective}_${block}.json")
  done
  [[ ${#grids[@]} -gt 0 ]] || return 0

  # The four depths on one pair of axes, each point carrying its five seeds.
  for metric in "${metrics[@]}"; do
    echo "=== ${metric} across depths, ${objective}"
    $DRY python scripts/plot.py \
      --results "${grids[@]}" \
      --x depth --metric "$metric" --linear-x \
      --out "${dir}/by_depth_${metric}.png"
  done
}

# ----------------------------------------------------------------------
# all four cases on one pair of axes
# ----------------------------------------------------------------------

report_all() {
  local dir="figures/main4/all"
  local grids=()
  for objective in "${CASES[@]}"; do
    for block in "${BLOCKS[@]}"; do
      local grid
      grid="$(grid_of "$objective" "$block")"
      [[ -f "$grid" ]] && grids+=("$grid")
    done
  done
  [[ ${#grids[@]} -gt 0 ]] || return 0

  # One line per case, each carrying its own seed spread.
  for metric in "${METRICS[@]}"; do
    echo "=== ${metric} across depths, all cases"
    $DRY python scripts/plot.py \
      --results "${grids[@]}" \
      --x depth --metric "$metric" --linear-x --split-by objective \
      --out "${dir}/by_depth_${metric}.png"
  done
}

# ----------------------------------------------------------------------
# the dictionary comparison, every pair of the four cases
# ----------------------------------------------------------------------

compare_depth() {
  local block="$1"
  local grids=()
  for objective in "${CASES[@]}"; do
    local grid
    grid="$(grid_of "$objective" "$block")"
    if [[ ! -f "$grid" ]]; then
      echo "skipping ${block}, ${grid} is not trained yet"
      return
    fi
    grids+=("$grid")
  done

  # The configuration supplies the dataset and the backbone; the depth comes
  # from the runs. One file and one figure directory per pair of cases. The
  # decoder reading is included for the pairs whose cases write into the same
  # layer, and left out for the rest.
  local out="comparisons/main4/pairs/${block}"
  local figures="figures/main4/comparison_pairs/${block}"

  echo "=== compare every pair at ${block} -> ${out}"
  $DRY env CUDA_VISIBLE_DEVICES="$GPU" python scripts/compare.py \
    --from-grid "${grids[@]}" \
    --out "$out" \
    --firing \
    --config configs/case1_main.yaml \
    --device cuda \
    --workers "$WORKERS" \
    --gpu-slots "$GPU_SLOTS" \
    --figures "$figures" \
    --title "block ${block}" \
    2>&1 | tee -a "logs/main4_compare_pairs_${block}.log"
}

# ----------------------------------------------------------------------
# the results: every pair, every depth, one picture per measure
# ----------------------------------------------------------------------

results() {
  echo "=== results -> figures/main4/results"
  $DRY python scripts/compare_summary.py \
    --comparisons comparisons/main4/pairs \
    --out figures/main4/results
}

# ----------------------------------------------------------------------

case "$STAGE" in
  case3)   train_case case3 ;;
  case4)   train_case case4 ;;
  report)  report_case case3; report_case case4; report_all ;;
  compare) for block in "${BLOCKS[@]}"; do compare_depth "$block"; done ;;
  results) results ;;
  all)
    train_case case3
    train_case case4
    report_case case3
    report_case case4
    report_all
    for block in "${BLOCKS[@]}"; do compare_depth "$block"; done
    results
    ;;
  *)
    echo "usage: $0 {case3|case4|report|compare|results|all} [--dry-run]" >&2
    exit 2
    ;;
esac

echo
echo "stage ${STAGE} finished"