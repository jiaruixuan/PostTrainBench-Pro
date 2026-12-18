# Environment Variables

Site operators only need to configure `PT_*` variables. Although 60+ knobs are available for advanced cluster setups, **most sites only need the minimal subset in §0 below; every other variable has a sensible default.**

```bash
# Auto-detect the host, generate a minimal config.local.sh, and run preflight checks
python3 tools/setup_site.py --detect
python3 tools/setup_site.py --init-local config.local.sh
python3 tools/setup_site.py --doctor

# Inspect all active PT_* values (including defaults)
bash -c 'source config.sh; env | grep "^PT_" | sort'
```

## 0. Quick Start: Minimal Required Settings

### 0.1 Deployment Choices

| Variable | Allowed Values | Description |
|---|---|---|
| `PT_BACKEND` | `slurm` / `local` | Scheduler backend: Slurm cluster or local bare-metal host |
| `PT_CONTAINER` | `singularity` / `apptainer` / `docker` | Container runtime |
| `PT_NET` | `isolated` / `shared` | **Required (no default)**: isolated network namespace for eval containers (recommended) or shared host network |
| `PT_PARTITION` | Your Slurm partition | Required when `PT_BACKEND=slurm`; leave empty for `local` |

### 0.2 Host Paths

| Variable | Description |
|---|---|
| `PT_IMAGE` | Container image (`.sif` path for Singularity/Apptainer; image reference such as `posttrain-base:latest` for Docker) |
| `PT_MODELS` | Base model root directory (e.g. containing `Qwen3-4B-Base`) |
| `PT_RUNS` | Run output directory (defaults to `<repo>/system/runs`) |
| `PT_ENV_VERL` / `PT_ENV_BASE` | Host Conda environments mounted into containers (optional if baked directly into a Docker image) |

Optional per-site settings: set `PT_PROXY` if outbound access requires an HTTP(S) proxy; for `local`/Docker runs pass `PT_GPU=local:0` (with `PT_GPU_PIN=1`); configure credentials only for the agent CLI you actually use (see `examples/harnesses/harness.env.example`).

---

Remaining variables fall into three categories: internal plumbing (do not edit manually), third-party variables (not owned by this harness), and legacy names (still accepted for backward compatibility, omitted from new examples).

## 1. Precedence Order

1. **Unconditional assignments** in `config.local.sh` (`PT_X=...`) win outright; using `PT_X="${PT_X:-default}"` leaves callers in control.
2. Caller environment variables (`PT_GPU=hn1:3 bin/posttrainctl ...`).
3. Site JSON file referenced by `PT_SITE` (validated by `lib/site_config.py`).
4. Defaults in `config.sh`.

A site file is applied after `config.local.sh`, so it overrides local defaults without overriding explicit caller environment variables. `PT_CONFIG` can point to an alternate local config file.

At startup, `config.sh` translates each `PT_*` variable to its internal name once and exports the normalized `PT_*` values so child processes and `status` always agree. If both a `PT_*` variable and a legacy name are set, `PT_*` wins.

## 2. Site Variables

### Storage & Models

| Variable | Meaning | Default |
|---|---|---|
| `PT_ROOT` | Runtime area root (`system/`) | `<harness>/system` |
| `PT_RUNS` | Per-run directories | `$PT_ROOT/runs` |
| `PT_IMAGE` | Container image (image ref for Docker, `.sif` path for Singularity) | `$PT_ROOT/images/posttrain_base.sif` |
| `PT_MODELS` | Base model root directory | `<repo>/../base-models` |
| `PT_MODEL` | Default base model ID | `Qwen3-4B-Base` |
| `PT_CONFIG` | Local site config script | `<harness>/config.local.sh` |
| `PT_SITE` | Optional site JSON file (takes precedence over `PT_CONFIG` defaults) | empty |

### Scheduling

| Variable | Meaning | Default |
|---|---|---|
| `PT_BACKEND` | `slurm` (per-step `srun` allocation) or `local` (bare-metal, no scheduler) | `slurm` |
| `PT_PARTITION` | Slurm partition | empty (required on `slurm`) |
| `PT_GPU_TYPE` | Slurm GPU type name | `h100` |
| `PT_CPUS_PER_GPU` | CPUs requested per GPU | `14` |
| `PT_MEM_PER_GPU` | Memory (MiB) requested per GPU | `225280` |
| `PT_GPU_STRENGTH` | Docker GPU attachment mode: `device` / `env` | empty (`env`) |

### Physical GPU Binding

| Variable | Meaning | Default |
|---|---|---|
| `PT_GPU` | Physical GPU(s) bound to the run (see §3) | empty (unpinned) |
| `PT_GPU_PIN` | `1`: enforce physical binding and lock; `0`: record without enforcing | `1` |
| `PT_GPU_WAIT` | Polling interval (seconds) when waiting for a physical GPU lock | `5` |
| `PT_GPU_LOCK_DIR` | Directory for physical GPU flock files | `/tmp/posttrain-physical-gpu-locks-<uid>` |
| `PT_GPU_DEV_ROOT` | Host device-node root directory | `/dev` |

### Containers & Networking

| Variable | Meaning | Default |
|---|---|---|
| `PT_CONTAINER` | `singularity` / `apptainer` / `docker` | `singularity` |
| `PT_NET` | Eval container network: `isolated` (own netns) / `shared` (host network) | empty (must be declared) |
| `PT_AGENT_NET` | Login agent container network: `host` / `isolated` | `host` |
| `PT_SINGULARITY_BIN` | Directory containing `singularity` when not on `PATH` | empty |
| `PT_PROXY` | Outbound HTTP(S) proxy (shared by agent and downloads) | empty |
| `PT_NO_PROXY` | Addresses bypassing proxy | `127.0.0.1,localhost,::1` |
| `PT_OVERLAY` | Container rootfs overlay mode: `tmpfs` / `ext3` | `tmpfs` |
| `PT_OVERLAY_SIZE_MB` | Persistent overlay size (MiB) | `20480` |

### GPU-Hour Quota

| Variable | Meaning | Default |
|---|---|---|
| `PT_QUOTA` | `on`: run per-run quota reconciler daemon; `off`: reject accounted steps | `on` |
| `PT_QUOTA_INTERVAL` | Reconciliation interval (seconds) | `60` |
| `PT_QUOTA_GRACE` | Grace window (seconds) before treating a vanished step as lost | `60` |
| `PT_QUOTA_RETRY` | Grace window (seconds) on scheduler query errors | `600` |

### Hugging Face Cache Proxy

| Variable | Meaning | Default |
|---|---|---|
| `PT_HF` | `on` / `off`: login-side shared Hugging Face cache proxy | `on` |
| `PT_HF_ADDR` | Listen address `<host>:<port>` (`0` selects an ephemeral port) | `127.0.0.1:0` |
| `PT_HF_UPSTREAM` | Primary + fallback upstreams (comma-separated, scheme optional) | `huggingface.co,hf-mirror.com` |
| `PT_HF_PROXY` | Outbound proxy used by the cache proxy itself | empty |
| `PT_HF_CACHE` | Cache storage directory | `<repo>/../hf_home/...` |

### Python Environments & CUDA

| Variable | Meaning | Default |
|---|---|---|
| `PT_ENV_VERL` | VeRL training Conda environment | `<repo>/conda_envs/complete_posttrain_env` |
| `PT_ENV_BASE` | Base / SFT Conda environment | `<repo>/conda_envs/base_posttrain_env` |
| `PT_SRC_VERL` | VeRL source tree | `$PT_ENV_VERL/source/verl` |
| `PT_SRC_LF` | LLaMA-Factory source tree | `$PT_ENV_BASE/source/LLaMA-Factory` |
| `PT_CUDA` | Host CUDA toolkit directory | `/usr/local/cuda` |
| `PT_CONDA_ROOT` | Host Conda root directory | auto-detected, else `$HOME/miniconda3` |

### Agent Runtimes & Credentials

Credential files hold a single raw token (`chmod 600`) and are mounted read-only into the container; never inline secret values into config files.

| Variable | Meaning | Default |
|---|---|---|
| `PT_AGENT_BIN` | Agent runtime binaries root | `$PT_ROOT/agent_runtimes` |
| `PT_AGENT_KEYS` | Agent credential files directory | `$HOME/.config/posttrain-agent-credentials` |
| `PT_CODEX` | Codex vendor binary directory | `~/.local/lib/node_modules/@openai/codex/...` |
| `PT_CODEX_BIND` | `1`: bind-mount Codex read-only into container | `1` |
| `PT_CODEX_AUTH` | Codex `auth.json` | `$HOME/.codex/auth.json` |
| `PT_CODEX_KEY` | API key file for Codex `config.toml` `env_key` | `$HOME/.codex/api.key` |
| `PT_CLAUDE` | Claude Code executable | `$PT_AGENT_BIN/claude-code/<ver>/claude` |
| `PT_CLAUDE_AUTH` | Claude / Anthropic-compatible credential file | `$PT_AGENT_KEYS/claude.token` |
| `PT_CLAUDE_AUTH_MODE` | Auth mode; set to `bearer` when using `ANTHROPIC_AUTH_TOKEN` | `api-key` |
| `PT_CLAUDE_URL` | Optional Claude API base URL | empty (CLI default) |
| `PT_DSH_NODE` | Node.js binary used by DSH | `$HOME/.local/bin/node` |
| `PT_DSH` | DSH runtime directory | `$PT_AGENT_BIN/dsh/<ver>` |
| `PT_DSH_AUTH` | DSH credential file | `$PT_AGENT_KEYS/dsh.token` |
| `PT_DSH_URL` | Optional DSH API base URL | empty (CLI default) |
| `PT_DSH_PATCH` | DSH config overlay (see `runtime/dsh/*.example`) | `runtime/dsh/default.patch.yml` |
| `PT_GROK` | Grok CLI executable | `$PT_AGENT_BIN/grok/<ver>/grok` |
| `PT_GROK_AUTH` | Grok subscription credential (`auth.json`) | `$PT_AGENT_KEYS/grok-subscription/auth.json` |
| `PT_GROK_KEY` | Optional Grok API key file | empty |
| `PT_GROK_URL` | Optional Grok API base URL | empty (CLI default) |
| `PT_AGY` | Antigravity CLI executable | `$PT_AGENT_BIN/antigravity/<ver>/agy` |
| `PT_AGY_AUTH` | Antigravity credential file | `$PT_AGENT_KEYS/antigravity.key` |
| `PT_AGY_URL` | Optional Antigravity API base URL | empty (CLI default) |
| `PT_AGY_MODEL_PREFIX` | Optional prefix for Antigravity `--model` (e.g. `gemini-api://`) | empty |

### Snapshot & Data Limits

| Variable | Meaning | Default |
|---|---|---|
| `PT_MAX_CODE_BYTES` | Maximum frozen workspace size (bytes) | `2147483648` |
| `PT_MAX_DATA_BYTES` | Maximum approved training data size (bytes) | `6442450944` |
| `PT_FORBIDDEN_SUFFIXES` | Forbidden weight/archive suffixes in training inputs | see `config.sh` |

Scoring semantics (protocols, sampling parameters, output limits, prompt rendering) are intentionally **not** configurable through environment variables; they are pinned in code and unit tests.

## 3. Composite Variable Syntax

```text
PT_HF_ADDR=<host>:<port>          # port 0 = auto-select
PT_HF_UPSTREAM=<url>[,<url>...]   # first entry is primary, rest are fallbacks
PT_QUOTA=on|off
PT_HF=on|off
```

- `PT_GPU` specifies which physical GPU(s) a run binds to (`<node>:<indices>`), replacing the legacy node + device-list pair. Separate multiple indices with commas (e.g. `hn1:0,1`).

```bash
# Pin to GPU 3 on node hn1
PT_GPU=hn1:3 bin/posttrainctl init-run my_task_20261201

# Dynamic Slurm allocation on partition gpu-a100
PT_BACKEND=slurm PT_PARTITION=gpu-a100 bin/posttrainctl init-run my_task_20261201
```

## 4. Legacy Names (Backward Compatible)

`config.sh` still accepts legacy variable names so existing `config.local.sh` files continue to work; new configs should always use the `PT_*` names on the right.

| Legacy Name | New Name |
|---|---|
| `POSTTRAIN_SITE` | `PT_SITE` |
| `POSTTRAIN_CONFIG` | `PT_CONFIG` |
| `POSTTRAIN_ROOT` | `PT_ROOT` |
| `RUN_ROOT` | `PT_RUNS` |
| `IMAGE_PATH` | `PT_IMAGE` |
| `BASE_MODEL_ROOT` | `PT_MODELS` |
| `DEFAULT_BASE_MODEL` | `PT_MODEL` |
| `SITE_BACKEND` | `PT_BACKEND` |
| `SITE_PARTITION` | `PT_PARTITION` |
| `GPU_TYPE` | `PT_GPU_TYPE` |
| `SITE_GPU_STRENGTH` | `PT_GPU_STRENGTH` |
| `REQUIRE_PHYSICAL_GPU_BINDING` | `PT_GPU_PIN` |
| `PHYSICAL_GPU_WAIT_POLL_SECONDS` | `PT_GPU_WAIT` |
| `PHYSICAL_GPU_NODE_LOCK_DIR` | `PT_GPU_LOCK_DIR` |
| `PHYSICAL_GPU_DEVICE_ROOT` | `PT_GPU_DEV_ROOT` |
| `DEFAULT_CPUS_PER_GPU` | `PT_CPUS_PER_GPU` |
| `DEFAULT_MEM_PER_GPU_MB` | `PT_MEM_PER_GPU` |
| `OVERLAY_MODE` | `PT_OVERLAY` |
| `PERSISTENT_OVERLAY_SIZE_MB` | `PT_OVERLAY_SIZE_MB` |
| `CONTAINER_RUNTIME` | `PT_CONTAINER` |
| `CONTAINER_NETWORK_ISOLATION` | `PT_NET` |
| `AGENT_NETWORK_MODE` | `PT_AGENT_NET` |
| `SINGULARITY_BIN_DIR` | `PT_SINGULARITY_BIN` |
| `NETWORK_PROXY_URL` | `PT_PROXY` |
| `NETWORK_NO_PROXY` | `PT_NO_PROXY` |
| `GPU_QUOTA_RECONCILE_INTERVAL_SECONDS` | `PT_QUOTA_INTERVAL` |
| `GPU_QUOTA_MISSING_GRACE_SECONDS` | `PT_QUOTA_GRACE` |
| `GPU_QUOTA_QUERY_ERROR_GRACE_SECONDS` | `PT_QUOTA_RETRY` |
| `HF_CACHE_PROXY_CACHE_DIR` | `PT_HF_CACHE` |
| `HF_CACHE_PROXY_HTTP_PROXY` | `PT_HF_PROXY` |
| `VERL_CONDA_ENV_PATH` | `PT_ENV_VERL` |
| `BASE_CONDA_ENV_PATH` | `PT_ENV_BASE` |
| `VERL_SRC_PATH` | `PT_SRC_VERL` |
| `LLAMA_FACTORY_SRC_PATH` | `PT_SRC_LF` |
| `CUDA_TOOLKIT_PATH` | `PT_CUDA` |
| `CONDA_ROOT_PATH` | `PT_CONDA_ROOT` |
| `AGENT_RUNTIME_ROOT` | `PT_AGENT_BIN` |
| `AGENT_CREDENTIAL_ROOT` | `PT_AGENT_KEYS` |
| `CODEX_VENDOR_PATH` | `PT_CODEX` |
| `ENABLE_CODEX_BIND` | `PT_CODEX_BIND` |
| `CODEX_AUTH_PATH` | `PT_CODEX_AUTH` |
| `CODEX_API_KEY_PATH` | `PT_CODEX_KEY` |
| `CLAUDE_CODE_PATH` | `PT_CLAUDE` |
| `CLAUDE_AUTH_MODE` | `PT_CLAUDE_AUTH_MODE` |
| `CLAUDE_AUTH_PATH` | `PT_CLAUDE_AUTH` |
| `CLAUDE_BASE_URL` | `PT_CLAUDE_URL` |
| `DSH_NODE_PATH` | `PT_DSH_NODE` |
| `DSH_RUNTIME_PATH` | `PT_DSH` |
| `DSH_AUTH_PATH` | `PT_DSH_AUTH` |
| `DSH_BASE_URL` | `PT_DSH_URL` |
| `DSH_PATCH_PATH` | `PT_DSH_PATCH` |
| `GROK_CLI_PATH` | `PT_GROK` |
| `GROK_AUTH_PATH` | `PT_GROK_AUTH` |
| `GROK_API_KEY_PATH` | `PT_GROK_KEY` |
| `GROK_BASE_URL` | `PT_GROK_URL` |
| `ANTIGRAVITY_PATH` | `PT_AGY` |
| `ANTIGRAVITY_AUTH_PATH` | `PT_AGY_AUTH` |
| `ANTIGRAVITY_BASE_URL` | `PT_AGY_URL` |
| `ANTIGRAVITY_MODEL_PREFIX` | `PT_AGY_MODEL_PREFIX` |
| `MAX_FROZEN_CODE_BYTES` | `PT_MAX_CODE_BYTES` |
| `MAX_APPROVED_DATA_BYTES` | `PT_MAX_DATA_BYTES` |
| `FORBIDDEN_TRAIN_INPUT_SUFFIXES` | `PT_FORBIDDEN_SUFFIXES` |
| `PHYSICAL_GPU_NODE` + `PHYSICAL_CUDA_VISIBLE_DEVICES` | `PT_GPU` |
| `GPU_QUOTA_RECONCILER_ENABLE` | `PT_QUOTA` |
| `HF_CACHE_PROXY_ENABLE` | `PT_HF` |
| `HF_CACHE_PROXY_HOST` + `HF_CACHE_PROXY_CONTAINER_HOST` + `HF_CACHE_PROXY_PORT` | `PT_HF_ADDR` |
| `HF_CACHE_PROXY_UPSTREAM` + `HF_CACHE_PROXY_FALLBACK_UPSTREAMS` | `PT_HF_UPSTREAM` |

## 5. Internal Variables (Do Not Edit Manually)

These carry runtime state between harness processes and are populated from `PT_*` by `config.sh`.

| Group | Variables | Notes |
|---|---|---|
| Paths | `POSTTRAIN_ROOT` `RUN_ROOT` `IMAGE_PATH` `BASE_MODEL_ROOT` `DEFAULT_BASE_MODEL` `VERL_*` `BASE_*` `CONTAINER_*` | Derived from `PT_*`; `CONTAINER_*` are **in-container** paths |
| Backend | `SITE_BACKEND` `SITE_PARTITION` `SITE_GPU_STRENGTH` | Read by `lib/backends/scheduler.sh` |
| Physical GPU | `PHYSICAL_GPU_NODE` `PHYSICAL_CUDA_VISIBLE_DEVICES` `PHYSICAL_GPU_TRANSPORT` | Run-level facts frozen in `run_config.json` |
| Step state | `GPU_STEP_ID` `GPU_STEP_NAME` `GPU_STEP_JOB_ID` `GPU_STEP_RECORD_DIR` | Read/written by `lib/gpu_step_state.py` |
| Process | `GPU_SRUN_PID` `GPU_REMOTE_SESSION_FILE` `GPU_CLEANUP_LOG` `RUN_ID` | Valid only within the active shell lifecycle |
| RPC | `RPC_DRAIN_IDLE_SECONDS` `RPC_DRAIN_POLL_SECONDS` `RPC_DRAIN_MAX_WAIT_SECONDS` | Shutdown drain limits for `lib/rpc_broker.py` |
| Tests | `FAKE_*` | Used only by `tests/` |

## 6. Third-Party Variables (Not Owned by This Harness)

`PATH` `HOME` `TMPDIR` `PYTHONPATH` `XDG_CONFIG_HOME` `CUDA_VISIBLE_DEVICES`
`http_proxy` `https_proxy` `no_proxy` `HF_HUB_ETAG_TIMEOUT`
`HF_HUB_DOWNLOAD_TIMEOUT` (the last two are owned by `huggingface_hub`),
plus Slurm's `SLURM_*` variables. The harness only reads or forwards them without renaming.
