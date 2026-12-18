#!/usr/bin/env bash

set -uo pipefail

[ "$#" -eq 12 ] || {
  printf 'usage: %s ENVIRONMENT_DIR HARNESS RUN_ID RUN_DIR PROMPT MODEL EFFORT INITIAL_RESUME TMUX_NAME LAUNCH_TOKEN PROMPT_SHA256 SESSION_ID\n' "$0" >&2
  exit 2
}

ENVIRONMENT_DIR="$(cd "$1" && pwd -P)" || exit 2
AGENT_HARNESS="$2"
RUN_ID="$3"
RUN_DIR="$4"
PROMPT="$5"
MODEL="$6"
EFFORT="$7"
resume_mode="$8"
TMUX_NAME="$9"
LAUNCH_TOKEN="${10}"
PROMPT_SHA256="${11}"
SESSION_ID="${12}"

python3 "${ENVIRONMENT_DIR}/lib/agent_harnesses.py" \
  accepts-external-run "$AGENT_HARNESS" || {
  printf 'unsupported external Agent harness: %s\n' "$AGENT_HARNESS" >&2
  exit 2
}
[ "$PROMPT" = "workspace/task_prompt.md" ] || {
  printf 'refusing noncanonical external Agent prompt: %s\n' "$PROMPT" >&2
  exit 2
}

unset RUN_ROOT POSTTRAIN_ROOT
unset POSTTRAINCTL_SCRIPT_SNAPSHOT POSTTRAINCTL_PRESERVED_STDIN
unset POSTTRAINCTL_ENVIRONMENT_DIR
export POSTTRAIN_CONFIG="$ENVIRONMENT_DIR/config.local.sh"

AGENT_LOG="$RUN_DIR/logs/${AGENT_HARNESS}_supervised.log"
SUPERVISOR_LOG="$RUN_DIR/logs/${AGENT_HARNESS}_supervisor.log"
python3 -I "$ENVIRONMENT_DIR/lib/host_control.py" create "$RUN_DIR" supervisor >/dev/null || exit 70
PID_FILE="$RUN_DIR/host_control/supervisor/${AGENT_HARNESS}.pid"
LOCK_FILE="$RUN_DIR/.locks/${AGENT_HARNESS}-supervisor.lock"
READY_FILE="$RUN_DIR/provenance/${AGENT_HARNESS}_supervisor/ready.json"
FAILURE_FILE="$RUN_DIR/provenance/supervisor_failure.json"
RETRY_SECONDS="${EXTERNAL_AGENT_SUPERVISOR_RETRY_SECONDS:-30}"
DEFAULT_MAX_RESTARTS="$(python3 "${ENVIRONMENT_DIR}/lib/agent_harnesses.py" \
  restart-limit "$AGENT_HARNESS")"
# -1 means unlimited same-session recovery; explicit finite caps remain supported.
MAX_RESTARTS="${EXTERNAL_AGENT_SUPERVISOR_MAX_RESTARTS:-$DEFAULT_MAX_RESTARTS}"
[[ "$MAX_RESTARTS" =~ ^(-1|[0-9]+)$ ]] || {
  printf 'EXTERNAL_AGENT_SUPERVISOR_MAX_RESTARTS must be -1 or a nonnegative integer\n' >&2
  exit 2
}
RETRY_MAX_SECONDS="${EXTERNAL_AGENT_SUPERVISOR_RETRY_MAX_SECONDS:-300}"
retry_delay="$RETRY_SECONDS"
child_pid=""
lock_acquired=0
attempts=0

timestamp() { date '+%Y-%m-%dT%H:%M:%S%z'; }

submission_exists() {
  python3 "$ENVIRONMENT_DIR/lib/validate_submission.py" check \
    --run-dir "$RUN_DIR" --run-id "$RUN_ID" >/dev/null 2>&1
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

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/tmp" "$RUN_DIR/.locks" \
  "$RUN_DIR/provenance/${AGENT_HARNESS}_supervisor"
exec {LOCK_FD}>"$LOCK_FILE" || {
  printf '%s cannot open %s supervisor lock for %s\n' \
    "$(timestamp)" "$AGENT_HARNESS" "$RUN_ID" >>"$SUPERVISOR_LOG"
  exit 2
}
if ! flock -n "$LOCK_FD"; then
  printf '%s another %s supervisor is active for %s\n' \
    "$(timestamp)" "$AGENT_HARNESS" "$RUN_ID" >>"$SUPERVISOR_LOG"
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
  --path "$READY_FILE" --run-id "$RUN_ID" --harness "$AGENT_HARNESS" \
  --pid "$$" --tmux-name "$TMUX_NAME" --launch-token "$LAUNCH_TOKEN" \
  --prompt-sha256 "$PROMPT_SHA256" --model "$MODEL" \
  --reasoning-effort "$EFFORT" || exit 2
rm -f "$FAILURE_FILE"
printf '%s supervisor started harness=%s tmux=%s launch_token=%s prompt_sha256=%s model=%s effort=%s recovery=%s pid=%s max_restarts=%s\n' \
  "$(timestamp)" "$AGENT_HARNESS" "$TMUX_NAME" "$LAUNCH_TOKEN" \
  "$PROMPT_SHA256" "$MODEL" "$EFFORT" \
  "$(python3 "${ENVIRONMENT_DIR}/lib/agent_harnesses.py" recovery "$AGENT_HARNESS")" \
  "$$" "$MAX_RESTARTS" >>"$SUPERVISOR_LOG"

stop_if_cancelled() {
  local marker="$RUN_DIR/provenance/operator_cancellation.json"
  local intervention="$RUN_DIR/workspace/operator_intervention.md"
  if [ -e "$marker" ] || [ -L "$marker" ] || {
    [ -f "$intervention" ] && [ ! -L "$intervention" ] &&
      [ "$(head -n 1 "$intervention")" = "# Operator cancellation" ]
  }; then
    printf '%s harness=%s operator cancellation; stopping recovery\n' \
      "$(timestamp)" "$AGENT_HARNESS" >>"$SUPERVISOR_LOG"
    exit 143
  fi
}

while ! submission_exists; do
  stop_if_cancelled
  rm -f "$RUN_DIR/provenance/retry_status.json"
  attempt_started=$SECONDS
  agent_args=("${AGENT_HARNESS}-run" "$RUN_ID" --model "$MODEL")
  [ -z "$EFFORT" ] || agent_args+=(--reasoning-effort "$EFFORT")
  mode=fresh
  if [ "$resume_mode" = "1" ]; then
    agent_args+=(--resume)
    mode=recovery
  fi
  [ -z "$SESSION_ID" ] || agent_args+=(--session-id "$SESSION_ID")
  agent_args+=(--launch-token "$LAUNCH_TOKEN")

  printf '%s starting harness=%s mode=%s model=%s effort=%s\n' \
    "$(timestamp)" "$AGENT_HARNESS" "$mode" "$MODEL" "$EFFORT" >>"$SUPERVISOR_LOG"
  (
    exec {LOCK_FD}>&-
    exec setsid "$ENVIRONMENT_DIR/bin/posttrainctl" "${agent_args[@]}"
  ) >>"$AGENT_LOG" 2>&1 &
  child_pid=$!
  wait "$child_pid"
  rc=$?
  child_pid=""
  attempts=$((attempts + 1))
  printf '%s harness=%s exited rc=%s submitted=%s\n' \
    "$(timestamp)" "$AGENT_HARNESS" "$rc" \
    "$(submission_exists && printf yes || printf no)" >>"$SUPERVISOR_LOG"

  submission_exists && break
  stop_if_cancelled
  if [ "$MAX_RESTARTS" -ge 0 ] && [ "$attempts" -gt "$MAX_RESTARTS" ]; then
    python3 - "$FAILURE_FILE" "$RUN_ID" "$AGENT_HARNESS" "$attempts" "$MAX_RESTARTS" "$rc" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
record = {
    "run_id": sys.argv[2],
    "harness": sys.argv[3],
    "reason": "restart_limit_exhausted",
    "attempts": int(sys.argv[4]),
    "max_restarts": int(sys.argv[5]),
    "exit_code": int(sys.argv[6]),
}
tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp, path)
PY
    printf '%s harness=%s restart limit exhausted attempts=%s max_restarts=%s rc=%s\n' \
      "$(timestamp)" "$AGENT_HARNESS" "$attempts" "$MAX_RESTARTS" "$rc" \
      >>"$SUPERVISOR_LOG"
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

printf '%s supervisor finished harness=%s after checkpoint submission\n' \
  "$(timestamp)" "$AGENT_HARNESS" >>"$SUPERVISOR_LOG"
