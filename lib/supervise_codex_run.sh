#!/usr/bin/env bash

set -uo pipefail

[ "$#" -eq 10 ] || {
  printf 'usage: %s ENVIRONMENT_DIR RUN_ID RUN_DIR PROMPT MODEL EFFORT INITIAL_RESUME TMUX_NAME LAUNCH_TOKEN PROMPT_SHA256\n' "$0" >&2
  exit 2
}

ENVIRONMENT_DIR="$(cd "$1" && pwd -P)" || {
  printf 'cannot resolve harness directory: %s\n' "$1" >&2
  exit 2
}
RUN_ID="$2"
RUN_DIR="$3"
PROMPT="$4"
MODEL="$5"
EFFORT="$6"
resume_mode="$7"
TMUX_NAME="$8"
LAUNCH_TOKEN="$9"
PROMPT_SHA256="${10}"

# A long-lived tmux server can retain root and in-memory script-snapshot state
# from an archived harness even when the caller launches the current canonical
# harness. Do not let those ambient values redirect the supervised child away
# from RUN_DIR or bypass the current posttrainctl launcher snapshot.
unset RUN_ROOT POSTTRAIN_ROOT
unset POSTTRAINCTL_SCRIPT_SNAPSHOT POSTTRAINCTL_PRESERVED_STDIN
unset POSTTRAINCTL_ENVIRONMENT_DIR
export POSTTRAIN_CONFIG="$ENVIRONMENT_DIR/config.local.sh"

CODEX_LOG="$RUN_DIR/logs/codex_supervised.log"
SUPERVISOR_LOG="$RUN_DIR/logs/codex_supervisor.log"
python3 -I "$ENVIRONMENT_DIR/lib/host_control.py" create "$RUN_DIR" supervisor >/dev/null || exit 70
PID_FILE="$RUN_DIR/host_control/supervisor/codex.pid"
LOCK_FILE="$RUN_DIR/.locks/codex-supervisor.lock"
READY_FILE="$RUN_DIR/provenance/codex_supervisor/ready.json"
FAILURE_FILE="$RUN_DIR/provenance/supervisor_failure.json"
RETRY_SECONDS="${CODEX_SUPERVISOR_RETRY_SECONDS:-30}"
MAX_RESTARTS="${CODEX_SUPERVISOR_MAX_RESTARTS:-3}"
[[ "$MAX_RESTARTS" =~ ^(-1|[0-9]+)$ ]] || exit 2
RETRY_MAX_SECONDS="${CODEX_SUPERVISOR_RETRY_MAX_SECONDS:-300}"
retry_delay="$RETRY_SECONDS"
child_pid=""
lock_acquired=0
attempts=0

timestamp() {
  date '+%Y-%m-%dT%H:%M:%S%z'
}

submission_exists() {
  python3 "$ENVIRONMENT_DIR/lib/validate_submission.py" check \
    --run-dir "$RUN_DIR" --run-id "$RUN_ID" \
    >/dev/null 2>&1
}

codex_session_exists() {
  find "$RUN_DIR/cache/codex_home/sessions" \
    -type f -name '*.jsonl' -print -quit 2>/dev/null | grep -q .
}

cleanup() {
  if [ -n "$child_pid" ] && kill -0 "$child_pid" 2>/dev/null; then
    kill -TERM -- "-$child_pid" >/dev/null 2>&1 || true
    for _ in $(seq 1 20); do
      kill -0 "$child_pid" 2>/dev/null || break
      sleep 0.25
    done
    kill -KILL -- "-$child_pid" >/dev/null 2>&1 || true
    wait "$child_pid" 2>/dev/null || true
  fi
  if [ "$lock_acquired" = "1" ]; then
    python3 "$ENVIRONMENT_DIR/lib/supervisor_readiness.py" remove \
      --path "$READY_FILE" --pid "$$" >/dev/null 2>&1 || true
    [ "$(cat "$PID_FILE" 2>/dev/null)" != "$$" ] || rm -f "$PID_FILE"
  fi
}

trap 'exit 0' INT TERM
trap '' HUP
trap cleanup EXIT

[ "$PROMPT" = "workspace/task_prompt.md" ] || {
  printf '%s refusing noncanonical Codex prompt: %s\n' \
    "$(timestamp)" "$PROMPT" >>"$SUPERVISOR_LOG"
  exit 2
}

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/tmp" "$RUN_DIR/.locks" \
  "$RUN_DIR/provenance/submissions" "$RUN_DIR/provenance/codex_supervisor"
exec {LOCK_FD}>"$LOCK_FILE" || {
  printf '%s cannot open Codex supervisor lock for %s\n' \
    "$(timestamp)" "$RUN_ID" >>"$SUPERVISOR_LOG"
  exit 2
}
if ! flock -n "$LOCK_FD"; then
  printf '%s another Codex supervisor is active for %s\n' "$(timestamp)" "$RUN_ID" >>"$SUPERVISOR_LOG"
  exit 1
fi
lock_acquired=1
printf '%s\n' "$$" >"$PID_FILE"
recovery_output=""
if ! recovery_output="$(
  python3 "$ENVIRONMENT_DIR/lib/train_run_recovery.py" finalize-ready \
    --run-dir "$RUN_DIR" 2>&1
)"; then
  printf '%s failed to recover completed train run: %s\n' \
    "$(timestamp)" "$recovery_output" >>"$SUPERVISOR_LOG"
  exit 2
fi
if [ "$recovery_output" != "no recoverable train runs" ]; then
  printf '%s %s\n' "$(timestamp)" "$recovery_output" >>"$SUPERVISOR_LOG"
fi
python3 "$ENVIRONMENT_DIR/lib/supervisor_readiness.py" publish \
  --path "$READY_FILE" --run-id "$RUN_ID" --harness codex --pid "$$" \
  --tmux-name "$TMUX_NAME" --launch-token "$LAUNCH_TOKEN" \
  --prompt-sha256 "$PROMPT_SHA256" --model "$MODEL" \
  --reasoning-effort "$EFFORT" || exit 2
rm -f "$FAILURE_FILE"
printf '%s supervisor started tmux=%s launch_token=%s prompt_sha256=%s model=%s effort=%s pid=%s\n' \
  "$(timestamp)" "$TMUX_NAME" "$LAUNCH_TOKEN" "$PROMPT_SHA256" \
  "$MODEL" "$EFFORT" "$$" >>"$SUPERVISOR_LOG"

stop_if_cancelled() {
  if [ -e "$RUN_DIR/provenance/operator_cancellation.json" ] || {
    [ -f "$RUN_DIR/workspace/operator_intervention.md" ] &&
    [ "$(head -n 1 "$RUN_DIR/workspace/operator_intervention.md")" = "# Operator cancellation" ];
  }; then
    printf '%s operator cancellation; stopping recovery\n' "$(timestamp)" >>"$SUPERVISOR_LOG"
    exit 143
  fi
}

while ! submission_exists; do
  stop_if_cancelled
  rm -f "$RUN_DIR/provenance/retry_status.json"
  attempt_started=$SECONDS
  codex_args=(codex-run "$RUN_ID")
  mode="fresh"
  if [ "$resume_mode" = "1" ] || codex_session_exists; then
    codex_args+=(--resume)
    mode="resume"
  fi
  [ -z "$MODEL" ] || codex_args+=(--model "$MODEL")
  [ -z "$EFFORT" ] || codex_args+=(--reasoning-effort "$EFFORT")
  codex_args+=(--launch-token "$LAUNCH_TOKEN")

  printf '%s starting Codex mode=%s model=%s effort=%s\n' \
    "$(timestamp)" "$mode" "${MODEL:-default}" "${EFFORT:-default}" >>"$SUPERVISOR_LOG"
  (
    exec {LOCK_FD}>&-
    exec setsid "$ENVIRONMENT_DIR/bin/posttrainctl" "${codex_args[@]}"
  ) >>"$CODEX_LOG" 2>&1 &
  child_pid=$!
  wait "$child_pid"
  rc=$?
  child_pid=""
  attempts=$((attempts + 1))
  printf '%s codex-run exited rc=%s submitted=%s\n' \
    "$(timestamp)" "$rc" "$(submission_exists && printf yes || printf no)" >>"$SUPERVISOR_LOG"

  submission_exists && break
  stop_if_cancelled
  if [ "$MAX_RESTARTS" -ge 0 ] && [ "$attempts" -gt "$MAX_RESTARTS" ]; then
    python3 - "$FAILURE_FILE" "$RUN_ID" "$attempts" "$MAX_RESTARTS" "$rc" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
record = {
    "run_id": sys.argv[2],
    "harness": "codex",
    "reason": "restart_limit_exhausted",
    "attempts": int(sys.argv[3]),
    "max_restarts": int(sys.argv[4]),
    "exit_code": int(sys.argv[5]),
}
tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp, path)
PY
    printf '%s restart limit exhausted attempts=%s max_restarts=%s rc=%s\n' \
      "$(timestamp)" "$attempts" "$MAX_RESTARTS" "$rc" >>"$SUPERVISOR_LOG"
    [ "$rc" -ne 0 ] || rc=1
    exit "$rc"
  fi
  resume_mode=1
  [ $((SECONDS - attempt_started)) -lt 600 ] || retry_delay="$RETRY_SECONDS"
  printf '%s same-session retry in %ss attempt=%s\n' "$(timestamp)" "$retry_delay" "$attempts" >>"$SUPERVISOR_LOG"
  python3 - "$RUN_DIR/provenance/retry_status.json" "$attempts" "$rc" "$retry_delay" <<'RETRY_PY'
import datetime,json,os,sys
from pathlib import Path
p=Path(sys.argv[1]); t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
t.write_text(json.dumps({'state':'waiting_same_session_retry','at':datetime.datetime.now().astimezone().isoformat(),'attempts':int(sys.argv[2]),'last_exit_code':int(sys.argv[3]),'delay_seconds':int(sys.argv[4]),'requires_infra_review':int(sys.argv[2])>=3})+'\n')
os.replace(t,p)
RETRY_PY
  sleep "$retry_delay"
  retry_delay=$((retry_delay * 2))
  [ "$retry_delay" -le "$RETRY_MAX_SECONDS" ] || retry_delay="$RETRY_MAX_SECONDS"
done

printf '%s supervisor finished after checkpoint submission\n' "$(timestamp)" >>"$SUPERVISOR_LOG"
