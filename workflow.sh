#!/usr/bin/env bash
# End-to-end Poka experiment workflow: train -> fixed-seed evaluation ->
# behaviour probe -> metric analysis -> HTML/SVG report.
#
# Every stage gets its own log directory, model base name, sidecar config and
# report directory.  The workflow never reuses another model's name: one
# stage = one log + one model + one sidecar + clearly named eval files.
#
# Examples:
#   ./workflow.sh stage0                 # baseline evaluation of existing models
#   ./workflow.sh stage1                 # credit-assignment fix (2p mixed)
#   ./workflow.sh stage2                 # 2p league / self-play snapshots
#   ./workflow.sh stage3_3p stage3_4p    # multi-player training
#   ./workflow.sh all                    # stage0 -> stage3_4p
#
# Smoke test / override options:
#   ./workflow.sh --timesteps 64 --eval-episodes 2 --probe-episodes 1 stage1
#   ./workflow.sh --eval-players "2 3 4" --eval-opponents "random heuristic mixed" stage1
#   EVAL_CALLBACK_EPISODES=2 ./workflow.sh --timesteps 128 stage1
#
# Environment overrides (same names as CLI flags where applicable):
#   SEED, EVAL_SEED, EVAL_EPISODES, EVAL_CALLBACK_EPISODES, PROBE_EPISODES,
#   MAX_STEPS, EVAL_PLAYERS, EVAL_OPPONENTS, EVAL_FREQ, VEC_ENV, N_ENVS,
#   STAGE1_TIMESTEPS, STAGE2_TIMESTEPS, STAGE3_3P_TIMESTEPS,
#   STAGE3_4P_TIMESTEPS, PYTHON.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ -f ".venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi
PYTHON="${PYTHON:-python}"

usage() {
  cat <<'USAGE'
usage: ./workflow.sh [options] STAGE [STAGE ...]

Stages:
  stage0      evaluate existing baseline models (models/poka_2p_*.zip)
  stage1      2p vs mixed with credit-assignment fix (gamma/GAE + eval callback)
  stage2      2p league/pool with frozen snapshots (continues from stage1 if present)
  stage3_3p   3-player mixed training + evaluation + report
  stage3_4p   4-player mixed training + evaluation + report
  all         stage0 stage1 stage2 stage3_3p stage3_4p

Options:
  --timesteps N          override the stage timestep default
  --seed N               training seed (default 42)
  --eval-episodes N      held-out episodes per matchup (default 500)
  --eval-seed N          first held-out seed (default 10000)
  --max-steps N          step limit for training and evaluation (default 1000)
  --eval-players "2 3 4" player counts to evaluate (default: stage player count)
  --eval-opponents "random heuristic mixed"
  --probe-episodes N     behaviour-probe episodes per model (default 100; 0 skips)
  --callback-episodes N  episodes per periodic in-training eval (default 100)
  --eval-freq N          in-training evaluation interval (default 100000; 0 skips periodic)
  --eval-checkpoints     also evaluate periodic checkpoint files (can be slow)
  -h, --help             show this help
USAGE
}

STAGES=()
TIMESTEPS_OVERRIDE=""
SEED_OVERRIDE=""
EVAL_EPISODES_OVERRIDE=""
EVAL_SEED_OVERRIDE=""
MAX_STEPS_OVERRIDE=""
EVAL_PLAYERS_OVERRIDE=""
EVAL_OPPONENTS_OVERRIDE=""
PROBE_EPISODES_OVERRIDE=""
EVAL_CALLBACK_OVERRIDE=""
EVAL_FREQ_OVERRIDE=""
EVAL_CHECKPOINTS="${EVAL_CHECKPOINTS:-0}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --timesteps) TIMESTEPS_OVERRIDE="$2"; shift 2 ;;
    --seed) SEED_OVERRIDE="$2"; shift 2 ;;
    --eval-episodes) EVAL_EPISODES_OVERRIDE="$2"; shift 2 ;;
    --eval-seed) EVAL_SEED_OVERRIDE="$2"; shift 2 ;;
    --max-steps) MAX_STEPS_OVERRIDE="$2"; shift 2 ;;
    --eval-players) EVAL_PLAYERS_OVERRIDE="$2"; shift 2 ;;
    --eval-opponents) EVAL_OPPONENTS_OVERRIDE="$2"; shift 2 ;;
    --probe-episodes) PROBE_EPISODES_OVERRIDE="$2"; shift 2 ;;
    --callback-episodes) EVAL_CALLBACK_OVERRIDE="$2"; shift 2 ;;
    --eval-freq) EVAL_FREQ_OVERRIDE="$2"; shift 2 ;;
    --eval-checkpoints) EVAL_CHECKPOINTS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    *) STAGES+=("$1"); shift ;;
  esac
done

if [ "${#STAGES[@]}" -eq 0 ]; then
  usage
  exit 2
fi

SEED="${SEED_OVERRIDE:-${SEED:-42}}"
EVAL_SEED="${EVAL_SEED_OVERRIDE:-${EVAL_SEED:-10000}}"
EVAL_EPISODES="${EVAL_EPISODES_OVERRIDE:-${EVAL_EPISODES:-500}}"
EVAL_CALLBACK_EPISODES="${EVAL_CALLBACK_OVERRIDE:-${EVAL_CALLBACK_EPISODES:-100}}"
PROBE_EPISODES="${PROBE_EPISODES_OVERRIDE:-${PROBE_EPISODES:-100}}"
MAX_STEPS="${MAX_STEPS_OVERRIDE:-${MAX_STEPS:-1000}}"
EVAL_FREQ="${EVAL_FREQ_OVERRIDE:-${EVAL_FREQ:-100000}}"
EVAL_PLAYERS="${EVAL_PLAYERS_OVERRIDE:-${EVAL_PLAYERS:-}}"
EVAL_OPPONENTS="${EVAL_OPPONENTS_OVERRIDE:-${EVAL_OPPONENTS:-random heuristic mixed}}"
N_ENVS="${N_ENVS:-4}"
VEC_ENV="${VEC_ENV:-dummy}"
N_STEPS="${N_STEPS:-4096}"
BATCH_SIZE="${BATCH_SIZE:-128}"
N_EPOCHS="${N_EPOCHS:-10}"
ENT_COEF="${ENT_COEF:-0.02}"
HIDDEN="${HIDDEN:-256}"
GAMMA="${GAMMA:-1.0}"
GAE_LAMBDA="${GAE_LAMBDA:-0.98}"
TRAIN_LEARNING_RATE="${TRAIN_LEARNING_RATE:-3e-4}"
SUMMARY_FILE="reports/workflow_summary.md"

append_summary() {
  local run_name="$1"
  local report_dir="$2"
  mkdir -p reports
  if [ ! -f "$SUMMARY_FILE" ]; then
    cat > "$SUMMARY_FILE" <<'MD'
# Poka workflow summary

| Run | Mean eval win | Verdict / warnings | Analysis report | HTML report |
| --- | ---: | --- | --- | --- |
MD
  fi
  "$PYTHON" - "$run_name" "$report_dir" "$SUMMARY_FILE" <<'PY'
import json
import sys
from pathlib import Path

run_name, report_dir, summary_file = sys.argv[1:4]
report_dir_path = Path(report_dir)
analysis_path = report_dir_path / "analysis_best.json"
if not analysis_path.is_file():
    analysis_path = report_dir_path / "analysis_final.json"
if not analysis_path.is_file():
    analysis_path = report_dir_path / "analysis_all.json"
analysis = {}
if analysis_path.is_file():
    try:
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    except ValueError:
        analysis = {}
evals = analysis.get("evals", []) if isinstance(analysis, dict) else []
wins = [
    float(item.get("win_rate", 0.0))
    for item in evals
    if isinstance(item, dict) and item.get("win_rate") is not None
]
mean_win = f"{sum(wins)/len(wins)*100:.1f}%" if wins else "—"
findings = analysis.get("findings", []) if isinstance(analysis, dict) else []
warns = [
    f"{item.get('severity', '').upper()}: {item.get('title', '')}"
    for item in findings
    if isinstance(item, dict) and item.get("severity") in ("bad", "warn")
]
verdict = "; ".join(warns[:4]) if warns else str(analysis.get("verdict", ""))[:160]
verdict = verdict.replace("|", "/").replace("\n", " ")
analysis_md = report_dir_path / "analysis_best.md"
if not analysis_md.is_file():
    analysis_md = report_dir_path / "analysis_final.md"
if not analysis_md.is_file():
    analysis_md = report_dir_path / "analysis_all.md"
html_report = report_dir_path / "training_report.html"
line = (
    f"| `{run_name}` | {mean_win} | {verdict or '—'} | "
    f"`{analysis_md}` | `{html_report}` |\n"
)
with open(summary_file, "a", encoding="utf-8") as handle:
    handle.write(line)
PY
}

process_model() {
  local run_name="$1"
  local tag="$2"
  local model_path="$3"
  local players_list="$4"
  local opponents_list="$5"
  local max_steps="$6"
  local log_dir="$7"
  local report_dir="reports/$run_name"
  mkdir -p "$report_dir"

  if [ ! -f "$model_path" ]; then
    echo "[$run_name/$tag] model not found: $model_path" >&2
    return 1
  fi

  local -a players_arr=()
  local -a opp_arr=()
  local -a opp_choices=()
  read -r -a players_arr <<< "$players_list"
  read -r -a opp_choices <<< "$opponents_list"
  for opp in "${opp_choices[@]}"; do
    case "$opp" in
      random|heuristic|mixed) opp_arr+=("$opp") ;;
    esac
  done
  if [ "${#opp_arr[@]}" -eq 0 ]; then
    opp_arr=("heuristic")
  fi

  echo "=== [$run_name/$tag] evaluating $model_path ==="
  "$PYTHON" evaluate.py \
    --model "$model_path" \
    --episodes "$EVAL_EPISODES" \
    --players "${players_arr[@]}" \
    --opponent "${opp_arr[@]}" \
    --seed "$EVAL_SEED" \
    --max-steps "$max_steps" \
    --output "$report_dir/eval_${tag}.json" \
    --combined-output "$report_dir/eval_${tag}_matrix.json" \
    | tee "$report_dir/eval_${tag}.log"

  local -a eval_files=()
  if [ -f "$report_dir/eval_${tag}.json" ]; then
    eval_files=("$report_dir/eval_${tag}.json")
  else
    shopt -s nullglob
    eval_files=("$report_dir"/eval_${tag}_[0-9]p_*.json)
    shopt -u nullglob
  fi
  if [ "${#eval_files[@]}" -eq 0 ]; then
    echo "No evaluation summaries found for $run_name/$tag" >&2
    return 1
  fi

  local -a probe_args=()
  if [ "$PROBE_EPISODES" -gt 0 ]; then
    local primary_players="${players_arr[0]}"
    local primary_opp="${opp_arr[0]}"
    for opp in "${opp_arr[@]}"; do
      if [ "$opp" = "heuristic" ]; then
        primary_opp="$opp"
      fi
    done
    local probe_path="$report_dir/probe_${tag}.json"
    echo "=== [$run_name/$tag] probing against ${primary_players}p $primary_opp ==="
    if "$PYTHON" probe.py \
      --model "$model_path" \
      --episodes "$PROBE_EPISODES" \
      --players "$primary_players" \
      --opponent "$primary_opp" \
      --seed "$EVAL_SEED" \
      --max-steps "$max_steps" \
      --output "$probe_path" \
      > "$report_dir/probe_${tag}.log"; then
      probe_args=(--probe "$probe_path")
    else
      echo "[$run_name/$tag] probe failed; see $report_dir/probe_${tag}.log" >&2
    fi
  fi

  local -a log_args=()
  if [ -f "$log_dir/progress.csv" ]; then
    log_args=(--logs "$log_dir/progress.csv")
  fi
  local -a config_args=()
  local config_path="${model_path%.zip}.json"
  if [ -f "$config_path" ]; then
    config_args=(--config "$config_path")
  fi

  echo "=== [$run_name/$tag] analysing ==="
  "$PYTHON" analyze.py \
    "${log_args[@]}" \
    --evals "${eval_files[@]}" \
    "${probe_args[@]}" \
    "${config_args[@]}" \
    --title "$run_name — $tag analysis" \
    --output "$report_dir/analysis_${tag}.md" \
    --json-output "$report_dir/analysis_${tag}.json" \
    | tee "$report_dir/analyze_${tag}.log"
}

run_training_step() {
  local name="$1"
  local players="$2"
  local opponent="$3"
  local timesteps="$4"
  local max_steps="$5"
  local players_list="$6"
  local opponents_list="$7"
  shift 7
  local -a extra=("$@")

  local log_dir="logs/$name"
  local model_base="models/$name"
  local report_dir="reports/$name"
  mkdir -p "$log_dir" "$report_dir" "models"

  echo "============================================================"
  echo "Training step: $name"
  echo "players=$players opponent=$opponent timesteps=$timesteps max_steps=$max_steps seed=$SEED"
  echo "log_dir=$log_dir model=$model_base.zip report_dir=$report_dir"
  echo "============================================================"

  "$PYTHON" train.py \
    --players "$players" \
    --opponent "$opponent" \
    --timesteps "$timesteps" \
    --seed "$SEED" \
    --max-steps "$max_steps" \
    --log-dir "$log_dir" \
    --output "$model_base" \
    --best-output "${model_base}_best" \
    --eval-freq "$EVAL_FREQ" \
    --eval-episodes "$EVAL_CALLBACK_EPISODES" \
    --eval-seed "$EVAL_SEED" \
    "${extra[@]}" \
    | tee "$log_dir/train.log"

  local final_path="${model_base}.zip"
  local best_path="${model_base}_best.zip"
  local -a models_to_report=()
  if [ -f "$best_path" ]; then
    if [ -f "$final_path" ] && ! cmp -s "$final_path" "$best_path"; then
      models_to_report+=("best:$best_path" "final:$final_path")
    else
      models_to_report+=("best:$best_path")
    fi
  else
    models_to_report+=("final:$final_path")
  fi

  if [ "$EVAL_CHECKPOINTS" -eq 1 ]; then
    shopt -s nullglob
    for ckpt in "$model_base"_[0-9]*.zip; do
      ckpt_name="$(basename "$ckpt" .zip)"
      ckpt_step="${ckpt_name##*_}"
      models_to_report+=("ckpt_${ckpt_step}:$ckpt")
    done
    shopt -u nullglob
  fi

  for entry in "${models_to_report[@]}"; do
    local tag="${entry%%:*}"
    local path="${entry#*:}"
    process_model "$name" "$tag" "$path" "$players_list" "$opponents_list" "$max_steps" "$log_dir"
  done

  local -a all_evals=()
  shopt -s nullglob
  for f in "$report_dir"/eval_*.json; do
    case "$f" in
      *_matrix.json) ;;
      *) all_evals+=("$f") ;;
    esac
  done
  shopt -u nullglob

  local primary_analysis="$report_dir/analysis_best.json"
  if [ ! -f "$primary_analysis" ]; then
    primary_analysis="$report_dir/analysis_final.json"
  fi
  local -a analysis_args=()
  if [ -f "$primary_analysis" ]; then
    analysis_args=(--analysis-json "$primary_analysis")
  fi

  echo "=== [$name] building HTML report ==="
  "$PYTHON" visualize.py \
    --logs "$log_dir/progress.csv" \
    --eval "${all_evals[@]}" \
    "${analysis_args[@]}" \
    --output "$report_dir/training_report.html" \
    --charts-dir "$report_dir/charts" \
    --title "Poka RL Report — $name" \
    | tee "$report_dir/visualize.log"

  append_summary "$name" "$report_dir"
  echo "Report: $report_dir/training_report.html"
  echo "Analysis: $report_dir/analysis_best.md"
}

stage0() {
  local name="stage0_baseline"
  local report_dir="reports/$name"
  local players_list="${EVAL_PLAYERS:-2}"
  mkdir -p "$report_dir"
  local found=0
  for model in "models/poka_2p_random.zip" "models/poka_2p_heuristic.zip"; do
    if [ ! -f "$model" ]; then
      echo "[stage0] skipping missing baseline model: $model"
      continue
    fi
    found=1
    local stem
    stem="$(basename "$model" .zip)"
    process_model "$name" "$stem" "$model" "$players_list" "$EVAL_OPPONENTS" "$MAX_STEPS" "$report_dir"
  done
  if [ "$found" -eq 0 ]; then
    echo "[stage0] no baseline models found under models/; run stage1 first." >&2
    return 0
  fi
  local -a all_evals=()
  shopt -s nullglob
  for f in "$report_dir"/eval_*.json; do
    case "$f" in
      *_matrix.json) ;;
      *) all_evals+=("$f") ;;
    esac
  done
  shopt -u nullglob
  if [ "${#all_evals[@]}" -gt 0 ]; then
    "$PYTHON" analyze.py \
      --evals "${all_evals[@]}" \
      --title "stage0_baseline analysis" \
      --output "$report_dir/analysis_all.md" \
      --json-output "$report_dir/analysis_all.json" \
      | tee "$report_dir/analyze_all.log"
  fi
  local -a analysis_args=()
  if [ -f "$report_dir/analysis_all.json" ]; then
    analysis_args=(--analysis-json "$report_dir/analysis_all.json")
  fi
  echo "=== [stage0] building baseline HTML report ==="
  "$PYTHON" visualize.py \
    --eval "${all_evals[@]}" \
    "${analysis_args[@]}" \
    --output "$report_dir/training_report.html" \
    --charts-dir "$report_dir/charts" \
    --title "Poka Baseline Evaluation Report" \
    | tee "$report_dir/visualize.log"
  append_summary "$name" "$report_dir"
}

stage1() {
  local name="stage1_2p_mixed_credit"
  local timesteps="${TIMESTEPS_OVERRIDE:-${STAGE1_TIMESTEPS:-${TIMESTEPS:-500000}}}"
  local players_list="${EVAL_PLAYERS:-2}"
  local extra=(
    --gamma "$GAMMA"
    --gae-lambda "$GAE_LAMBDA"
    --learning-rate "$TRAIN_LEARNING_RATE"
    --n-steps "$N_STEPS"
    --batch-size "$BATCH_SIZE"
    --n-epochs "$N_EPOCHS"
    --ent-coef "$ENT_COEF"
    --hidden "$HIDDEN"
    --n-envs "$N_ENVS"
    --vec-env "$VEC_ENV"
    --save-freq "${SAVE_FREQ:-100000}"
  )
  run_training_step "$name" 2 mixed "$timesteps" "$MAX_STEPS" "$players_list" "$EVAL_OPPONENTS" "${extra[@]}"
}

stage2() {
  local name="stage2_2p_league"
  local timesteps="${TIMESTEPS_OVERRIDE:-${STAGE2_TIMESTEPS:-${TIMESTEPS:-1000000}}}"
  local players_list="${EVAL_PLAYERS:-2}"
  local parent="models/stage1_2p_mixed_credit_best.zip"
  if [ ! -f "$parent" ]; then
    parent="models/stage1_2p_mixed_credit.zip"
  fi
  local extra=(
    --gamma "$GAMMA"
    --gae-lambda "$GAE_LAMBDA"
    --learning-rate "$TRAIN_LEARNING_RATE"
    --n-steps "$N_STEPS"
    --batch-size "$BATCH_SIZE"
    --n-epochs "$N_EPOCHS"
    --ent-coef "$ENT_COEF"
    --hidden "$HIDDEN"
    --n-envs "$N_ENVS"
    --vec-env "$VEC_ENV"
    --save-freq "${SAVE_FREQ:-100000}"
    --snapshot-freq "${SNAPSHOT_FREQ:-100000}"
  )
  if [ -f "$parent" ]; then
    echo "[stage2] continuing from $parent and adding it to the opponent pool"
    extra+=(--league-models "$parent" --init-from "$parent")
  fi
  run_training_step "$name" 2 pool "$timesteps" "$MAX_STEPS" "$players_list" "$EVAL_OPPONENTS" "${extra[@]}"
}

stage3_3p() {
  local name="stage3_3p_mixed"
  local timesteps="${TIMESTEPS_OVERRIDE:-${STAGE3_3P_TIMESTEPS:-${TIMESTEPS:-1000000}}}"
  local players_list="${EVAL_PLAYERS:-3}"
  local extra=(
    --gamma "$GAMMA"
    --gae-lambda "$GAE_LAMBDA"
    --learning-rate "$TRAIN_LEARNING_RATE"
    --n-steps "$N_STEPS"
    --batch-size "$BATCH_SIZE"
    --n-epochs "$N_EPOCHS"
    --ent-coef "$ENT_COEF"
    --hidden "$HIDDEN"
    --n-envs "$N_ENVS"
    --vec-env "$VEC_ENV"
    --save-freq "${SAVE_FREQ:-100000}"
  )
  run_training_step "$name" 3 mixed "$timesteps" "$MAX_STEPS" "$players_list" "$EVAL_OPPONENTS" "${extra[@]}"
}

stage3_4p() {
  local name="stage3_4p_mixed"
  local timesteps="${TIMESTEPS_OVERRIDE:-${STAGE3_4P_TIMESTEPS:-${TIMESTEPS:-2000000}}}"
  local players_list="${EVAL_PLAYERS:-4}"
  local extra=(
    --gamma "$GAMMA"
    --gae-lambda "$GAE_LAMBDA"
    --learning-rate "$TRAIN_LEARNING_RATE"
    --n-steps "$N_STEPS"
    --batch-size "$BATCH_SIZE"
    --n-epochs "$N_EPOCHS"
    --ent-coef "$ENT_COEF"
    --hidden "$HIDDEN"
    --n-envs "$N_ENVS"
    --vec-env "$VEC_ENV"
    --save-freq "${SAVE_FREQ:-100000}"
  )
  run_training_step "$name" 4 mixed "$timesteps" "$MAX_STEPS" "$players_list" "$EVAL_OPPONENTS" "${extra[@]}"
}

for stage in "${STAGES[@]}"; do
  case "$stage" in
    stage0) stage0 ;;
    stage1) stage1 ;;
    stage2) stage2 ;;
    stage3_3p) stage3_3p ;;
    stage3_4p) stage3_4p ;;
    all)
      stage0
      stage1
      stage2
      stage3_3p
      stage3_4p
      ;;
    *) echo "Unknown stage: $stage" >&2; usage; exit 2 ;;
  esac
done

echo "Workflow complete. Summary: $SUMMARY_FILE"
