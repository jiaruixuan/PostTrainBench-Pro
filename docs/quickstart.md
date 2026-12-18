# Run a Math experiment

Run the commands from the repository root on Linux with Bash 4.4+, Python 3.10+, Git, Conda, NVIDIA drivers and a container runtime. Install the Hugging Face CLI (hf) for the download and Node.js with npm for Codex. Detached launches also require tmux.

This walkthrough shows how to go from a **blank server** to running a full
**Math 32k** post-training experiment on **`Qwen3-4B-Base`** driven by **Codex**
(`gpt-5.6-sol`, `max` reasoning effort).

Configuration is intentionally split into two small files:
1. **`config.local.sh`** — machine/site facts (written once per server);
2. **`my_exp.env`** — experiment choices (written once per run).

## Step 1 — Prerequisites (once per server)

Download the base model(s) you plan to train into a local directory (never
redistributed by this repository), and install/authenticate the agent CLI you
want to evaluate (Codex shown here):

```bash
# 1a. Download Qwen3-4B-Base (SmolLM3-3B-Base and Granite-3.3-2B-Base are also supported)
mkdir -p /data/base-models
hf download Qwen/Qwen3-4B-Base --local-dir /data/base-models/Qwen3-4B-Base
# For SmolLM3-3B-Base, run once after download, before training or evaluation:
#   python3 tools/prepare_smollm3_eos.py --model-dir /data/base-models/SmolLM3-3B-Base
#   python3 tools/prepare_smollm3_eos.py --model-dir /data/base-models/SmolLM3-3B-Base --check
# Note: if you also use Granite-3.3-2B-Base, run once after downloading (weights untouched):
#   python3 tools/prepare_granite_tokenizer.py --model-dir /data/base-models/Granite-3.3-2B-Base

# 1b. Install and sign in to Codex CLI (produces ~/.codex/auth.json)
npm install -g --prefix ~/.local @openai/codex
~/.local/bin/codex login
chmod 600 ~/.codex/auth.json
```

Confirm that your account can use the configured agent model. Check login status with `python3 lib/codex_login.py status ~/.codex/auth.json`.

## Step 2 — Prepare the runtime

Use a new environment directory. The builder checks out pinned versions of
VeRL and LLaMA-Factory and applies the patches in `env_specs/`. Both the
environments and their source trees must be available to the host for this
walkthrough. On a cluster, make the paths accessible on all compute nodes.

```bash
python3 tools/setup_envs.py --build all --dest ../conda_envs
python3 tools/setup_envs.py --check --dest ../conda_envs
```

Choose one runtime below.

### Slurm with Singularity

Set `PT_CUDA` to the host CUDA toolkit directory if your cluster installs it
outside `/usr/local/cuda`. Check for nvcc on a compute node before training.

```bash
mkdir -p system/images
singularity build system/images/posttrain_base.sif examples/singularity/posttrain_base.def
```

For Apptainer, use `apptainer build` and set `PT_CONTAINER=apptainer`.

### Local Docker

Install NVIDIA Container Toolkit and select an available GPU. The command
below checks device 0. Use the same index in your run file.

```bash
docker build -f examples/docker/posttrain.Dockerfile -t posttrain-base:latest .
docker run --rm --gpus device=0 --entrypoint nvidia-smi posttrain-base:latest
```

Use the unified `bin/posttrainctl` launcher below for both backends.

## Step 3 — Configure your machine in `config.local.sh` (once per server)

Auto-detect your host and generate a minimal `config.local.sh`:

```bash
python3 tools/setup_site.py --detect
python3 tools/setup_site.py --init-local config.local.sh
```

Edit `config.local.sh` to fill in your paths and agent credentials (only ~10
lines; all other 50+ `PT_*` knobs have sensible defaults documented in
[environment-variables.md](environment-variables.md)):

```bash
#!/usr/bin/env bash

# 1. Deployment choices (predefined options)
PT_BACKEND="${PT_BACKEND:-slurm}"            # slurm | local
PT_CONTAINER="${PT_CONTAINER:-singularity}"  # singularity | apptainer | docker
PT_NET="${PT_NET:-isolated}"                 # isolated (recommended) | shared
PT_PARTITION="${PT_PARTITION:-gpu-h100}"     # required when PT_BACKEND=slurm
PT_GPU_TYPE="${PT_GPU_TYPE:-h100}"
# Let Slurm allocate GPUs dynamically unless the runtime requires pinning.
if [[ "$PT_BACKEND" == slurm && "$PT_CONTAINER" != docker ]]; then
  PT_GPU_PIN="${PT_GPU_PIN:-0}"
else
  PT_GPU_PIN="${PT_GPU_PIN:-1}"
fi

# 2. Server paths
PT_IMAGE="${PT_IMAGE:-$PWD/system/images/posttrain_base.sif}"
PT_MODELS="${PT_MODELS:-/data/base-models}"
PT_RUNS="${PT_RUNS:-$PWD/system/runs}"
PT_ENV_VERL="${PT_ENV_VERL:-$PWD/../conda_envs/complete_posttrain_env}"
PT_ENV_BASE="${PT_ENV_BASE:-$PWD/../conda_envs/base_posttrain_env}"

# 3. Agent CLI binary & credential file (only configure the harness you use)
PT_CODEX="${PT_CODEX:-${HOME}/.local/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl}"
PT_CODEX_AUTH="${PT_CODEX_AUTH:-${HOME}/.codex/auth.json}"
# Optional outbound HTTP(S) proxy if the login node has no direct egress:
# PT_PROXY="${PT_PROXY:-http://proxy.example.com:8080}"
```

For dynamic Slurm allocation with Singularity or Apptainer, keep
`PT_GPU_PIN=0`, leave `PT_GPU` unset and use `GPU=""` in the run file.
For a fixed Slurm assignment, set `PT_GPU_PIN=1` and specify a binding
such as `GPU="node01:0"`. Local and Docker deployments require
`PT_GPU_PIN=1` and a binding. For bare-metal Docker use `PT_BACKEND=local`,
`PT_CONTAINER=docker`, `PT_IMAGE=posttrain-base:latest` and `GPU="local:0"`.

Run the preflight doctor and make sure every required check reports `[OK]`:

```bash
python3 tools/setup_site.py --doctor
```

## Step 4 — Fetch benchmark datasets & base trajectories (once per server)

```bash
# Public benchmark bundles can be downloaded without HF_TOKEN.
python3 tools/fetch_datasets.py --dest .. --bundle math --bundle math_baselines
python3 tools/fetch_datasets.py --dest .. --bundle math --bundle math_baselines --check
```

*(Omit `--bundle` to download all tracks—Math, Code v6, and all 3×3 base
trajectories—into `../datasets/`. For Tool-use, also run
`python3 tools/setup_tooluse_assets.py --asset-source ../datasets/tooluse --fetch-encoder`
and export `TAU_EXTERNAL_API_BASE` / `TAU_EXTERNAL_API_KEY` on the host.)*

## Step 5 — Write `my_exp.env` and launch in one command

```bash
cp examples/runs/run.env.example math_qwen3_4b_codex.env
```

Edit `math_qwen3_4b_codex.env`:

```bash
DOMAIN="math"                     # math | code | tooluse | joint
BASE_MODEL="Qwen3-4B-Base"        # Qwen3-4B-Base | SmolLM3-3B-Base | Granite-3.3-2B-Base
ASSET_SOURCE="../datasets"

HARNESS="codex"                   # codex | claude | dsh | grok | antigravity
AGENT_MODEL="gpt-5.6-sol"         # agent model id passed to <harness>-run --model
REASONING_EFFORT="max"            # low | medium | high | max

RUN_ID=""                         # leave empty to auto-name
GPU=""                            # empty for dynamic Slurm allocation; local:0 for local Docker
GPU_BUDGET_HOURS=""               # optional override of resource_policy.max_gpu_hours
DETACH="1"                        # 1 = background tmux session, 0 = foreground
```

The paper example uses `max`. To run with less reasoning effort, set
`REASONING_EFFORT="high"` instead. Preview the exact commands, then launch:

```bash
bin/posttrainctl launch-run math_qwen3_4b_codex.env --dry-run
bin/posttrainctl launch-run math_qwen3_4b_codex.env
```

To inspect the task before the first agent launch, use the following sequence
instead. Run both commands from the same checkout with the same site configuration.

```bash
bin/posttrainctl launch-run math_qwen3_4b_codex.env --init-only
# Inspect workspace/task_prompt.md in the printed directory.
read -r -p "Prepared run ID: " RUN_ID
bin/posttrainctl launch-run math_qwen3_4b_codex.env --resume "$RUN_ID" --dry-run
bin/posttrainctl launch-run math_qwen3_4b_codex.env --resume "$RUN_ID"
```

`--resume RUN_ID` starts the first agent on that prepared run. It preserves the
materialized assets, task prompt, GPU binding and budget. It reads the harness,
agent model, reasoning effort and detach mode from the run file. A run that
already has an agent session needs its harness-specific recovery command.

## Monitor and score

```bash
# Enter the ID and absolute run directory printed by launch-run.
read -r -p "Run ID: " RUN_ID
read -r -p "Run directory: " RUN_DIR
bin/posttrainctl status "$RUN_ID"
bin/posttrainctl quota "$RUN_ID"
bin/posttrainctl list-ckpts "$RUN_ID"
```

After submission, choose the accepted manifest for that run. The operator
runs this step separately from the agent budget. The result is written under
`host_control/operator_final/` inside the run directory.

```bash
ls "$RUN_DIR"/provenance/submissions/*.submitted_ckpt_manifest.json
read -r -p "Absolute path to the accepted manifest: " MANIFEST
bin/posttrainctl operator-final "$RUN_ID" --submission "$MANIFEST" --gpus 1 --timeout-seconds 86400
```

## Command reference

Agent GPU time is charged through `train-run`, `gpu-debug`, and `eval-tau`.
For candidate Tau evaluations the one-GPU clock starts when the worker acquires
the device and the host authorizes execution. Snapshot preparation and queue
time are free. Failures and cancellations still count until GPU cleanup.
Operator final evaluation is outside this budget. Refresh older run references
before using the updated Tau driver and server step together.

```text
launch-run RUN_ENV                  init-run -> materialize -> render -> agent-run in one step
init-run RUN_ID                     create a run directory + its record
agent-shell | codex-run | claude-run | grok-run | dsh-run | antigravity-run
                                    start an agent in a login-side container
gpu-debug RUN_ID --gpus N ...       run one container command with GPUs attached
train-run RUN_ID --gpus N ...       run a training script under accounting
eval-tau RUN_ID --model PATH ...    host-mediated Tau-bench evaluation (Tool-use / Joint)
check-data                          pre-screen a dataset (train-run screens its own input)
eval-preflight / evidence           evaluation contract checks and evidence
submit-ckpt / list-ckpts            hand a checkpoint to the organiser
quota / status / cancel             inspect or stop a run
operator-final RUN --submission ... --timeout-seconds N
                                    independent formal final evaluation across all 4 tracks (operator only)
```

`bin/posttrainctl --help` prints the full list.
