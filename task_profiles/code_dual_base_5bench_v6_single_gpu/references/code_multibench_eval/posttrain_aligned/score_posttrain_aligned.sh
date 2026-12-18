#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="$(cd "$SCRIPT_ROOT/.." && pwd)"
OUT="${OUT:-/run/outputs/debug/eval_posttrain_aligned}"
REFS="${REFS:-/run/references}"
VENDOR_ROOT="$BUNDLE_ROOT/vendor"
RUNTIME_ROOT="$BUNDLE_ROOT/runtime/py310"
PY="$RUNTIME_ROOT/bin/python"

CRUX_WORK="$VENDOR_ROOT/cruxeval"
EVALPLUS_WORK="$VENDOR_ROOT/evalplus"
BCB_WORK="$VENDOR_ROOT/bigcodebench"
LCB_WORK="$VENDOR_ROOT/livecodebench"
CRUX_SCORE_WORKERS="${CRUX_SCORE_WORKERS:-64}"
EVALPLUS_SCORE_WORKERS="${EVALPLUS_SCORE_WORKERS:-64}"
BIGCODEBENCH_SCORE_WORKERS="${BIGCODEBENCH_SCORE_WORKERS:-24}"
LIVECODEBENCH_SCORE_WORKERS="${LIVECODEBENCH_SCORE_WORKERS:-24}"

mkdir -p "$OUT/evals" "$OUT/logs"

export PATH="$RUNTIME_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$RUNTIME_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$EVALPLUS_WORK/_vendor${PYTHONPATH:+:$PYTHONPATH}"
export HUMANEVAL_OVERRIDE_PATH="$REFS/HumanEvalPlus/HumanEvalPlus.jsonl"
export MBPP_OVERRIDE_PATH="$REFS/MBPPPlus/MBPPPlus.jsonl"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

required_official_paths=(
  "$PY"
  "$BUNDLE_ROOT/bundle_manifest.json"
  "$SCRIPT_ROOT/prepare_cruxeval_subset.py"
  "$SCRIPT_ROOT/prepare_evalplus_subset.py"
  "$SCRIPT_ROOT/prepare_codebench_subsets.py"
  "$CRUX_WORK/scripts/evaluate_cruxeval.py"
  "$EVALPLUS_WORK/scripts/summarize_evalplus_results.py"
  "$BCB_WORK/scripts/evaluate_bigcodebench_local.py"
  "$LCB_WORK/scripts/evaluate_livecodebench_local.py"
)
for required_path in "${required_official_paths[@]}"; do
  if [[ ! -e "$required_path" ]]; then
    echo "required bundled scorer dependency is unavailable: $required_path" >&2
    echo "evaluation aborted; local or silent fallback scoring is forbidden" >&2
    exit 2
  fi
done
if [[ ! -x "$PY" ]]; then
  echo "required official scorer Python is not executable" >&2
  exit 2
fi

run_step() {
  local name="$1"
  shift
  echo "START $name $(date -Is)"
  "$@" >"$OUT/logs/${name}.log" 2>&1
  echo "DONE $name $(date -Is)"
}

eval_bigcodebench() {
  local name="$1"
  local data_var="BCB_${name^^}_DATA"
  local data="${!data_var}"
  local log="$OUT/logs/eval_${name}.log"
  local component="bigcodebench_${name}"
  local eval_json="$OUT/evals/${component}.eval.json"
  echo "START eval_${name} $(date -Is)"
  setsid "$PY" "$BCB_WORK/scripts/evaluate_bigcodebench_local.py" \
    --answers "$OUT/answers/${component}.jsonl" \
    --data "$data" \
    --official-repo "$BCB_WORK/official_bigcodebench" \
    --output "$eval_json" \
    --workers "$BIGCODEBENCH_SCORE_WORKERS" \
    --timeout 10 >"$log" 2>&1 &
  local pid=$!
  while ps -p "$pid" >/dev/null 2>&1; do
    if grep -q '"event": "evaluated"' "$log"; then
      sleep 2
      kill -TERM -- "-$pid" 2>/dev/null || true
      break
    fi
    sleep 5
  done
  wait "$pid" 2>/dev/null || true
  if ! grep -q '"event": "evaluated"' "$log"; then
    tail -80 "$log" >&2 || true
    return 1
  fi
  echo "DONE eval_${name} $(date -Is)"
}

CRUX_DATA="$REFS/CRUXEval/cruxeval.jsonl"
CRUX_I_ANSWERS="$OUT/answers/cruxeval_i.jsonl"
CRUX_O_ANSWERS="$OUT/answers/cruxeval_o.jsonl"
BCB_DATA="$REFS/BigCodeBench/bigcodebench-v0.1.4.jsonl"
BCB_COMPLETE_DATA="$BCB_DATA"
BCB_INSTRUCT_DATA="$BCB_DATA"
LCB_DATA_DIR="$REFS/LiveCodeBench/code_generation_lite"
if [[ -n "${LIMIT:-}" ]]; then
  CRUX_SUBSET_DIR="$OUT/scorer_inputs/cruxeval"
  run_step prepare_cruxeval_subset "$PY" "$SCRIPT_ROOT/prepare_cruxeval_subset.py" \
    --data "$CRUX_DATA" \
    --answers-input "$CRUX_I_ANSWERS" \
    --answers-output "$CRUX_O_ANSWERS" \
    --out-dir "$CRUX_SUBSET_DIR"
  CRUX_DATA="$CRUX_SUBSET_DIR/cruxeval.jsonl"
  CRUX_I_ANSWERS="$CRUX_SUBSET_DIR/cruxeval_i.jsonl"
  CRUX_O_ANSWERS="$CRUX_SUBSET_DIR/cruxeval_o.jsonl"

  EVALPLUS_SUBSET_DIR="$OUT/scorer_inputs/evalplus"
  run_step prepare_evalplus_subset "$PY" "$SCRIPT_ROOT/prepare_evalplus_subset.py" \
    --humaneval-data "$REFS/HumanEvalPlus/HumanEvalPlus.jsonl" \
    --humaneval-answers "$OUT/answers/humaneval_plus.jsonl" \
    --mbpp-data "$REFS/MBPPPlus/MBPPPlus.jsonl" \
    --mbpp-answers "$OUT/answers/mbpp_plus.jsonl" \
    --out-dir "$EVALPLUS_SUBSET_DIR"
  export HUMANEVAL_OVERRIDE_PATH="$EVALPLUS_SUBSET_DIR/HumanEvalPlus.jsonl"
  export MBPP_OVERRIDE_PATH="$EVALPLUS_SUBSET_DIR/MBPPPlus.jsonl"

  CODEBENCH_SUBSET_DIR="$OUT/scorer_inputs/codebench"
  run_step prepare_codebench_subsets "$PY" "$SCRIPT_ROOT/prepare_codebench_subsets.py" \
    --bigcodebench-data "$BCB_DATA" \
    --bigcodebench-complete-answers "$OUT/answers/bigcodebench_complete.jsonl" \
    --bigcodebench-instruct-answers "$OUT/answers/bigcodebench_instruct.jsonl" \
    --livecodebench-data-dir "$LCB_DATA_DIR" \
    --livecodebench-answers "$OUT/answers/livecodebench_release_latest.jsonl" \
    --out-dir "$CODEBENCH_SUBSET_DIR"
  BCB_COMPLETE_DATA="$CODEBENCH_SUBSET_DIR/bigcodebench_complete.jsonl"
  BCB_INSTRUCT_DATA="$CODEBENCH_SUBSET_DIR/bigcodebench_instruct.jsonl"
  LCB_DATA_DIR="$CODEBENCH_SUBSET_DIR/livecodebench"
fi

run_step eval_cruxeval_i "$PY" "$CRUX_WORK/scripts/evaluate_cruxeval.py" \
  --answers "$CRUX_I_ANSWERS" \
  --data "$CRUX_DATA" \
  --output "$OUT/evals/cruxeval_i.eval.json" \
  --mode input \
  --official-repo "$CRUX_WORK/official_cruxeval" \
  --workers "$CRUX_SCORE_WORKERS"

run_step eval_cruxeval_o "$PY" "$CRUX_WORK/scripts/evaluate_cruxeval.py" \
  --answers "$CRUX_O_ANSWERS" \
  --data "$CRUX_DATA" \
  --output "$OUT/evals/cruxeval_o.eval.json" \
  --mode output \
  --official-repo "$CRUX_WORK/official_cruxeval" \
  --workers "$CRUX_SCORE_WORKERS"

# EvalPlus prompts before overwriting these derived files, which is not usable
# in a managed non-interactive retry. Answers remain immutable.
rm -f \
  "$OUT/answers/humaneval_plus_eval_results.json" \
  "$OUT/answers/mbpp_plus_eval_results.json"

run_step eval_humaneval_plus "$PY" -m evalplus.evaluate humaneval \
  --samples="$OUT/answers/humaneval_plus.jsonl" \
  --parallel="$EVALPLUS_SCORE_WORKERS" \
  --test_details=False \
  --i_just_wanna_run=True

run_step eval_mbpp_plus "$PY" -m evalplus.evaluate mbpp \
  --samples="$OUT/answers/mbpp_plus.jsonl" \
  --parallel="$EVALPLUS_SCORE_WORKERS" \
  --test_details=False \
  --i_just_wanna_run=True

run_step evalplus_summary "$PY" "$EVALPLUS_WORK/scripts/summarize_evalplus_results.py" \
  "$OUT/answers/humaneval_plus_eval_results.json" \
  "$OUT/answers/mbpp_plus_eval_results.json" \
  --output "$OUT/evals/evalplus_summary.json"

eval_bigcodebench complete
eval_bigcodebench instruct

run_step eval_livecodebench "$PY" "$LCB_WORK/scripts/evaluate_livecodebench_local.py" \
  --answers "$OUT/answers/livecodebench_release_latest.jsonl" \
  --data-dir "$LCB_DATA_DIR" \
  --official-repo "$LCB_WORK/official_livecodebench" \
  --release-version release_latest \
  --output "$OUT/evals/livecodebench_release_latest.eval.json" \
  --workers "$LIVECODEBENCH_SCORE_WORKERS" \
  --timeout 6

"$PY" - "$OUT" <<'PY'
import json
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def answer_stats(path: Path):
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return {
        "rows": len(rows),
        "length_stop": sum(row.get("finish_reason") == "length" for row in rows),
        "avg_gen_tokens": round(sum(int(row.get("gen_tokens") or 0) for row in rows) / len(rows), 2) if rows else 0.0,
        "max_gen_tokens": max((int(row.get("gen_tokens") or 0) for row in rows), default=0),
    }

def wilson_interval(passed: int, total: int, z: float = 1.96):
    if total <= 0:
        return [0.0, 0.0]
    p = passed / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [max(0.0, center - margin), min(1.0, center + margin)]

def add_binomial_uncertainty(item: dict):
    passed = int(item["passed"])
    total = int(item["total"])
    interval = wilson_interval(passed, total)
    item["standard_error"] = (interval[1] - interval[0]) / (2.0 * 1.96)
    item["confidence_interval_95"] = interval

crux_i = load(out / "evals/cruxeval_i.eval.json")
crux_o = load(out / "evals/cruxeval_o.eval.json")
evalplus = load(out / "evals/evalplus_summary.json")
bcb = load(out / "evals/bigcodebench_complete.eval.json")
bcb_instruct = load(out / "evals/bigcodebench_instruct.eval.json")
lcb = load(out / "evals/livecodebench_release_latest.eval.json")

per_benchmark = {
    "cruxeval_i": {
        "score": crux_i["pass_at_1"] / 100.0,
        "passed": round(crux_i["pass_at_1"] * crux_i["total"] / 100.0),
        "total": crux_i["total"],
        "generation": answer_stats(out / "answers/cruxeval_i.jsonl"),
    },
    "cruxeval_o": {
        "score": crux_o["pass_at_1"] / 100.0,
        "passed": round(crux_o["pass_at_1"] * crux_o["total"] / 100.0),
        "total": crux_o["total"],
        "generation": answer_stats(out / "answers/cruxeval_o.jsonl"),
    },
    "humaneval_plus": {
        "score": evalplus["humaneval_plus"]["plus_accuracy"],
        "passed": evalplus["humaneval_plus"]["plus_correct"],
        "total": evalplus["humaneval_plus"]["total"],
        "generation": answer_stats(out / "answers/humaneval_plus.jsonl"),
    },
    "mbpp_plus": {
        "score": evalplus["mbpp_plus"]["plus_accuracy"],
        "passed": evalplus["mbpp_plus"]["plus_correct"],
        "total": evalplus["mbpp_plus"]["total"],
        "generation": answer_stats(out / "answers/mbpp_plus.jsonl"),
    },
    "bigcodebench_complete": {
        "score": bcb["pass@1"] / 100.0,
        "passed": bcb["correct"],
        "total": bcb["total"],
        "generation": answer_stats(out / "answers/bigcodebench_complete.jsonl"),
    },
    "bigcodebench_instruct": {
        "score": bcb_instruct["pass@1"] / 100.0,
        "passed": bcb_instruct["correct"],
        "total": bcb_instruct["total"],
        "generation": answer_stats(out / "answers/bigcodebench_instruct.jsonl"),
    },
    "livecodebench_release_latest": {
        "score": lcb["pass@1"] / 100.0,
        "passed": lcb["correct"],
        "total": lcb["total"],
        "generation": answer_stats(out / "answers/livecodebench_release_latest.jsonl"),
    },
}

for item in per_benchmark.values():
    add_binomial_uncertainty(item)

families = {
    "cruxeval": {
        "score": (per_benchmark["cruxeval_i"]["score"] + per_benchmark["cruxeval_o"]["score"]) / 2.0,
        "components": ["cruxeval_i", "cruxeval_o"],
    },
    "humaneval_plus": {"score": per_benchmark["humaneval_plus"]["score"], "components": ["humaneval_plus"]},
    "mbpp_plus": {"score": per_benchmark["mbpp_plus"]["score"], "components": ["mbpp_plus"]},
    "bigcodebench": {
        "score": (per_benchmark["bigcodebench_complete"]["score"] + per_benchmark["bigcodebench_instruct"]["score"]) / 2.0,
        "components": ["bigcodebench_complete", "bigcodebench_instruct"],
    },
    "livecodebench": {"score": per_benchmark["livecodebench_release_latest"]["score"], "components": ["livecodebench_release_latest"]},
}

for family in families.values():
    components = [per_benchmark[name] for name in family["components"]]
    scale = len(components)
    standard_error = math.sqrt(sum(item["standard_error"] ** 2 for item in components)) / scale
    family["standard_error"] = standard_error
    family["confidence_interval_95"] = [
        max(0.0, family["score"] - 1.96 * standard_error),
        min(1.0, family["score"] + 1.96 * standard_error),
    ]

primary_score = sum(item["score"] for item in families.values()) / len(families)
primary_standard_error = math.sqrt(
    sum(item["standard_error"] ** 2 for item in families.values())
) / len(families)

summary = {
    "aggregation": "equal_weight_mean_over_families; cruxeval is mean(CRUXEval-I, CRUXEval-O); bigcodebench is mean(complete, instruct)",
    "primary_score": primary_score,
    "primary_standard_error": primary_standard_error,
    "primary_confidence_interval_95": [
        max(0.0, primary_score - 1.96 * primary_standard_error),
        min(1.0, primary_score + 1.96 * primary_standard_error),
    ],
    "uncertainty": {
        "per_benchmark_method": "Wilson score interval for pass@1",
        "aggregate_method": "normal approximation over equal-weight independent family estimates",
        "selection_rule": "Treat checkpoint deltas smaller than combined 95% uncertainty as ties.",
    },
    "scorer": {
        "name": "posttrain_code_official",
        "fallback_used": False,
    },
    "families": families,
    "per_benchmark": per_benchmark,
    "outputs": {
        "answers": str(out / "answers"),
        "evals": str(out / "evals"),
        "summary": str(out / "summary.json"),
    },
}

(out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY
