#!/usr/bin/env bash
# Model identity and token limits are protocol facts, not deployment choices.
_tau_protocol_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_tau_protocol_file="$_tau_protocol_dir/tau_external_protocol.json"
# The shared entry also works directly; family symlinks select their sibling
# descriptor, so legacy Joint keeps its own facts instead of inheriting Qwen.
if [ ! -e "$_tau_protocol_file" ] && [ -f "$_tau_protocol_dir/tau_protocol.json" ]; then
  _tau_protocol_file="$_tau_protocol_dir/tau_protocol.json"
fi
mapfile -t _tau_values < <(python3 - "$_tau_protocol_file" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
for key in ('user_model','judge_model','max_tokens_agent','max_tokens_user','max_tokens_judge'):
    print(p[key])
print(json.dumps(p["external_request_extra_body"],separators=(",",":")))
for key in ('max_steps','task_timeout_seconds','max_retries','task_concurrency'):
    print(p[key])
PY
)
[ "${#_tau_values[@]}" -eq 10 ] || { printf 'invalid Tau protocol facts\n' >&2; exit 2; }
USER_MODEL="${_tau_values[0]}"
JUDGE_MODEL="${_tau_values[1]}"
MAX_TOKENS_AGENT="${_tau_values[2]}"
MAX_TOKENS_USER="${_tau_values[3]}"
MAX_TOKENS_JUDGE="${_tau_values[4]}"
TAU_EXTERNAL_EXTRA_BODY="${_tau_values[5]}"
MAX_STEPS="${_tau_values[6]}"
TIMEOUT="${_tau_values[7]}"
MAX_RETRIES="${_tau_values[8]}"
MAX_CONCURRENCY="${_tau_values[9]}"
export MAX_STEPS TIMEOUT MAX_RETRIES MAX_CONCURRENCY
export TAU_EXTERNAL_EXTRA_BODY
export USER_MODEL JUDGE_MODEL MAX_TOKENS_AGENT MAX_TOKENS_USER MAX_TOKENS_JUDGE
unset _tau_values _tau_protocol_dir _tau_protocol_file
