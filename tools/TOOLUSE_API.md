# Tool-use API acceptance

This entry point evaluates the API model as both the target model (BFCL/Tau)
and Tau's simulated user and judge. It uses the conservative asset inventory:
488 retained reference files, plus empty runtime directories. It does not start
training, use a GPU, or implement API traffic capture.

```bash
read -rs -p 'API key: ' TOOLUSE_API_KEY
export TOOLUSE_API_KEY
python3 tools/run_tooluse_api.py \
  --python /absolute/path/to/python \
  --dependency-path /absolute/path/to/site-packages \
  --memory-encoder /absolute/path/to/all-MiniLM-L6-v2 \
  --api-base http://host:port/v1 \
  --model MODEL_ID \
  --output system/runs/api_acceptance \
  --bfcl-concurrency 32 --tau-concurrency 8 --tau-agent-max-tokens 2048
```

Run from this repository. Dependencies and the memory encoder must already be
installed prior to running. This is not yet a
standalone machine bootstrap or Docker/GPU acceptance.

The full configured protocol contains 4,906 scored BFCL cases (plus 111 memory
prerequisites) and 60 Tau tasks (20 airline, 40 retail), one trial. The default
output caps are BFCL 1,536, Tau agent 512 and Tau user/judge 1,024 tokens.
`--tau-agent-max-tokens` explicitly changes the agent cap; use a separate output
for diagnostic comparisons. `--tau-domain` and `--tau-task-ids` can select a
small diagnostic. Never silently combine it with the original full result.
The example above explicitly uses 2,048 for the API model: the original 512-token
full attempt had three truncated tool calls, whereas a separate full 2,048-token
Tau attempt completed all 60 tasks with rewards.

The default requested concurrency is 64 BFCL and up to 60 Tau. A service may
reject this load: this endpoint returned 503 at the initial combined load.
The observed working settings were 32 BFCL and 8 Tau. Memory cases sharing a
scenario must execute in order; independent scenarios can run concurrently.

BFCL function names containing punctuation are
reversibly aliased to valid API names, then restored before benchmark scoring.
If BFCL skips execution after a decode failure, the transport emits an explicit
error response for unmatched tool-call IDs before the next turn. Existing tool
results are preserved, and these repairs are recorded in `missing_tool_results/`.
It does not invent successful execution or change tool schemas or arguments. Tau malformed arguments retain
the original text and finish reason in local diagnostic files.

Resume with the same configuration and `--resume`. BFCL preserves completed
rows; Tau's native resume may retry infrastructure-error tasks. Preserve prior
results when diagnosing or retrying failures. `--components bfcl` or `tau`
resumes only that component. Logs from previous launches are retained.

Review `status_*.json`, `bfcl.jsonl`, `bfcl_summary.json`, and
`references/tau_data/simulations/api_*/results.json`. Audit independently:

```bash
python3 tools/audit_tooluse_api.py system/runs/api_acceptance
```

`complete` counts all required cases, while `infrastructure_checks_passed`
also requires no runner errors or missing Tau rewards. Process exit code zero
alone is not an acceptance pass. Full unfiltered `all` launches run this audit
automatically; component-only runs require the audit command. Pricing for an
unrecognized provider model is unknown, even if LiteLLM reports zero cost.
