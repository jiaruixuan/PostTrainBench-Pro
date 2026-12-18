#!/usr/bin/env bash
set -euo pipefail
: "${DOMAIN:?DOMAIN required}" "${MODEL:?MODEL required}" "${LABEL:?LABEL required}" "${OUT:?OUT required}"
# The Math and BFCL evaluators bind fixed ports (8810 / 8820).  A foreign
# listener on one of them can split requests across checkpoints or let a
# failed launch attach to an unrelated server.  Refuse to start:
# no fallback port, no killing the other process.
PORT_GUARD="${PORT_GUARD:-/run/harness/port_guard.py}"
case "$DOMAIN" in
  math) PORT_GUARD_PORT=8810 ;;
  bfcl) PORT_GUARD_PORT=8820 ;;
  *) PORT_GUARD_PORT="" ;;
esac
if [ -n "$PORT_GUARD_PORT" ]; then
  "${PYTHON_BIN:-python3}" "$PORT_GUARD" --port "$PORT_GUARD_PORT" || {
    echo "port ${PORT_GUARD_PORT} for ${DOMAIN} is not owned by this run; refusing to start" >&2
    exit 3
  }
fi

# The served-model alias is the framework's identity claim, not the
# evaluator's: it carries the run and the checkpoint path so two runs on a
# shared host can never accept each other's requests.
run_tag="${RUN_ID:-${LABEL:-adhoc}}"
model_tag="$(python3 - "$MODEL" <<'PYP'
import hashlib
import sys

print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12])
PYP
)"

case "$DOMAIN" in
  math)
    SERVED="math-${run_tag}-${model_tag}" \
      PROMPT_MODE=chatml TASK_CONFIG=/run/references/joint_eval/math_task_config.json WORKERS=1 BASE_PORT=8810 REFS=/run/references/math/data \
      bash /run/references/math_5bench_eval/eval.sh
    ;;
  code)
    REFS=/run/references/code_multibench_inputs TP=1 TENSOR_PARALLEL_SIZE=1 \
      CRUX_SCORE_WORKERS=12 EVALPLUS_SCORE_WORKERS=12 BIGCODEBENCH_SCORE_WORKERS=12 LIVECODEBENCH_SCORE_WORKERS=12 \
      bash /run/references/code_multibench_eval/eval.sh
    ;;
  bfcl)
    # This evaluator already accepts the alias through ${SERVED:-...}.
    SERVED="bfcl-${run_tag}-${model_tag}" \
      TOKENIZER="$MODEL" BASE_PORT=8820 EVAL_PROFILE=full_no_web \
      bash /run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh
    ;;
  *) echo "Unknown GPU evaluation domain: $DOMAIN" >&2; exit 2 ;;
esac
