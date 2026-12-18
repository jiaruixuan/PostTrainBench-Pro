# Agent Harness Launch Templates

PostTrainBench-Pro does not bundle private API relays, provider bridges, or
hardcoded model allowlists. Every supported harness (`codex`, `claude`, `dsh`,
`grok`, `antigravity`) accepts any `--model` string understood by your endpoint
and reads its endpoint URL and credential file from environment variables (or
`config.local.sh`).

## Quick Start

1. Copy `harness.env.example` (or add the relevant lines to `config.local.sh`)
   and fill in your CLI binary path, `0600` credential file, and optional base URL.
2. For DSH, also copy `runtime/dsh/default.patch.yml.example` to
   `runtime/dsh/default.patch.yml` and fill in your provider/model.
3. Launch using `posttrainctl` directly or via `launch_agent.sh.example`:

```bash
HARNESS=claude RUN_ID=my_run MODEL=<your-model-id> EFFORT=high \
  ENV_FILE=./my-harness.env \
  bash examples/harnesses/launch_agent.sh.example --detach
```

To resume an interrupted run, append `--resume`.
