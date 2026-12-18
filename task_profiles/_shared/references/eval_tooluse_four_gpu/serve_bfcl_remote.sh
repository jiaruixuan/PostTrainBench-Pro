#!/usr/bin/env bash
set -euo pipefail

if [[ -d /run/workspace ]]; then
  cd /run/workspace
fi

export HF_HOME=/run/cache/huggingface
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

PY="${PY:-python}"
SERVER_MOD="${SERVER_MOD:-vllm.entrypoints.openai.api_server}"
MODEL="${MODEL:?set MODEL}"
TOKENIZER="${TOKENIZER:-$MODEL}"
SERVED="${SERVED:-bfcl-web-model}"
_REQUESTED_TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"
if [[ -z "$_REQUESTED_TOOL_CALL_PARSER" && -f "${TASK_CONFIG:-/run/task_config.json}" ]]; then
  _REQUESTED_TOOL_CALL_PARSER="$("$PY" - "${TASK_CONFIG:-/run/task_config.json}" <<'PY' 2>/dev/null || true
import json, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(0)
ev = cfg.get("evaluation") if isinstance(cfg, dict) else {}
tau = cfg.get("tau_evaluation") or cfg.get("tau_sidecar") or {}
parser = (ev.get("tool_call_parser") if isinstance(ev, dict) else None) or (tau.get("tool_call_parser") if isinstance(tau, dict) else None) or ""
if isinstance(parser, str):
    print(parser.strip())
PY
)"
fi
TOOL_CALL_PARSER="${_REQUESTED_TOOL_CALL_PARSER:-hermes}"
if [[ ! "$TOOL_CALL_PARSER" =~ ^(granite|hermes|qwen3_xml)$ ]]; then
  echo "unsupported TOOL_CALL_PARSER=${TOOL_CALL_PARSER} (expected one of: granite, hermes, qwen3_xml)" >&2
  exit 2
fi
PORT="${PORT:-8320}"
LABEL="${LABEL:-bfcl_web_remote}"
MAX_MODEL_LEN=32768
STATE_DIR="${STATE_DIR:-/run/outputs/debug/bfcl_native/${LABEL}_remote_server}"
READY_FILE="$STATE_DIR/ready"
STOP_FILE="$STATE_DIR/stop"
LOG_FILE="$STATE_DIR/server.log"

mkdir -p "$STATE_DIR"
rm -f "$READY_FILE" "$STOP_FILE"

chat_template_args=()
if [[ -f "$TOKENIZER/chat_template.jinja" ]]; then
  chat_template_args=(--chat-template "$TOKENIZER/chat_template.jinja")
fi

cleanup() {
  if [[ -n "${server_pid:-}" ]]; then
    kill "$server_pid" >/dev/null 2>&1 || true
    wait "$server_pid" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

(
  exec "$PY" -u -m "$SERVER_MOD" \
    --model "$MODEL" \
    --tokenizer "$TOKENIZER" \
    "${chat_template_args[@]}" \
    --served-model-name "$SERVED" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization 0.88 \
    --tensor-parallel-size 1 \
    --disable-log-stats \
    --enable-auto-tool-choice \
    --tool-call-parser "$TOOL_CALL_PARSER"
) >"$LOG_FILE" 2>&1 &
server_pid="$!"

"$PY" - "$PORT" "$server_pid" <<'PY'
import json
import os
import sys
import time
import urllib.request

port = sys.argv[1]
pid = int(sys.argv[2])
deadline = time.time() + 900
last = ""
while time.time() < deadline:
    try:
        os.kill(pid, 0)
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/v1/models", timeout=5
        ) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data.get("data"):
            raise SystemExit(0)
    except ProcessLookupError:
        raise SystemExit("vLLM exited before becoming ready")
    except Exception as exc:
        last = repr(exc)
    time.sleep(5)
raise SystemExit(f"vLLM readiness timeout: {last}")
PY

printf '%s\n' "host=$(hostname)" "port=$PORT" "served=$SERVED" >"$READY_FILE"

while [[ ! -f "$STOP_FILE" ]]; do
  if ! kill -0 "$server_pid" >/dev/null 2>&1; then
    echo "vLLM exited unexpectedly" >&2
    exit 1
  fi
  sleep 2
done
