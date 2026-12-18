# Run PostTrainBench-Pro with Harbor

Run these Bash commands from the release root on a Linux GPU host or Slurm
login node. Harbor schedules one trial per invocation. The host manages
GPU jobs, accounting, checkpoint submission and independent evaluation.
The agent edits files in a GPU-free login container. Use a shared filesystem
visible at the same paths on login and compute nodes.

## Prepare a fresh host

Install Git, Python 3.12 with venv, Conda (including Python 3.10 support for
Code), NVIDIA drivers and the container runtime for your site. Use new
directories for the environments because the builder resets its source
checkouts to pinned commits. Keep the following shell open.

```bash
python3.12 -m venv ../harbor-env
source ../harbor-env/bin/activate
python -m pip install 'harbor==0.28.0' huggingface_hub
export PT_MODELS="$PWD/../base-models" PT_RUNS="$PWD/../runs"
export PT_ENV_VERL="$PWD/../conda_envs/complete_posttrain_env"
export PT_ENV_BASE="$PWD/../conda_envs/base_posttrain_env"
mkdir -p "$PT_MODELS" "$PT_RUNS"
hf download Qwen/Qwen3-4B-Base --local-dir "$PT_MODELS/Qwen3-4B-Base"
python tools/setup_envs.py --build all --dest ../conda_envs
python tools/setup_envs.py --check --dest ../conda_envs
python tools/setup_site.py --detect
```

Choose **one** backend. For Docker install NVIDIA Container Toolkit and
choose a free GPU index. This example reserves device 0 for the run.

```bash
docker build -f examples/docker/posttrain.Dockerfile -t posttrain-base:latest .
docker run --rm --gpus device=0 --entrypoint nvidia-smi posttrain-base:latest
python tools/setup_site.py --init-local config.local.sh --backend local \
  --container docker --gpu local:0 --image posttrain-base:latest \
  --models "$PT_MODELS" --runs "$PT_RUNS" --env-verl "$PT_ENV_VERL" --env-base "$PT_ENV_BASE"
```

For Slurm with Singularity, set the partition and host CUDA toolkit directory
to match your cluster. Check that compute nodes can access the toolkit.

```bash
export PT_PARTITION="${PT_PARTITION:-gpu}" PT_CUDA="${PT_CUDA:-/usr/local/cuda}"
test -x "$PT_CUDA/bin/nvcc" && "$PT_CUDA/bin/nvcc" --version
mkdir -p system/images
singularity build system/images/posttrain_base.sif examples/singularity/posttrain_base.def
python tools/setup_site.py --init-local config.local.sh --backend slurm \
  --container singularity --partition "$PT_PARTITION" --image "$PWD/system/images/posttrain_base.sif" \
  --models "$PT_MODELS" --runs "$PT_RUNS" --env-verl "$PT_ENV_VERL" --env-base "$PT_ENV_BASE"
```

Keep site-specific variables such as PT_CUDA set for each launch. Review
[site configuration](../../docs/site-config.md) and resolve required doctor failures.

## Install data and evaluation dependencies

The five bundles in the release manifest require read access to the dataset
repository. Set HF_TOKEN in the host shell via your secret manager. A 401 or
403 requires checking repository access. For a local mirror, stage the same
directory tree and start at the checksum check.

```bash
python tools/setup_site.py --doctor
python tools/fetch_datasets.py --dest ..
python tools/fetch_datasets.py --dest .. --check
export POSTTRAIN_CODE_ASSETS="$PWD/../datasets/code"
export POSTTRAIN_TOOL_ASSETS="$PWD/../datasets/tooluse"
python tools/setup_code_assets.py --asset-source "$POSTTRAIN_CODE_ASSETS" --build-runtime --bootstrap-vendor
python tools/setup_code_assets.py --asset-source "$POSTTRAIN_CODE_ASSETS" --check
python tools/setup_tooluse_assets.py --asset-source "$POSTTRAIN_TOOL_ASSETS" --fetch-encoder --check
```

Stop on any error. The Code setup needs network access for pinned vendor
repositories. Keep the baselines under each domain's baselines directory.
Use --datasets to relocate the dataset tree and unset the two asset overrides
when moving the whole tree. Joint requires Qwen3-4B-Base. For other single
track models, follow the tokenizer preparation in the [worked example](../../docs/quickstart.md) and pass
--base-model with the installed model directory name.

## Check an installation without training

```bash
python integrations/harbor/launch.py math --smoke
python integrations/harbor/launch.py code --smoke
python integrations/harbor/launch.py tooluse --smoke
python integrations/harbor/launch.py joint --smoke
```

Each run checks task installation, the rendered prompt, mounted inputs,
model configuration, quota RPC, eval-preflight and the verifier. Expect
**Smoke passed**, no submission and reward 0. These checks do not load the
weights, allocate a GPU, call a model API or test final scoring.

## Run a training experiment

Install and authenticate the native Codex CLI as described in the
[worked example](../../docs/quickstart.md). Check access to the default gpt-5.6-sol
model or supply --model with a model available to your account. For Tool-use
and Joint set TAU_EXTERNAL_API_BASE and TAU_EXTERNAL_API_KEY on the host
and run the following check before launching.

```bash
python tools/setup_tooluse_assets.py --asset-source "$POSTTRAIN_TOOL_ASSETS" --check --require-tau-api
```

Choose a single command below. Each starts a fresh experiment and can incur
model API charges and up to 32 GPU-hours for a single domain or 100 for Joint,
plus independent evaluation. Append --dry-run to preview the arguments
without launching. Harbor allows 72 hours for each single-domain agent,
168 hours for Joint and 24 hours for each verifier. These elapsed-time limits
include scheduling delays and are separate from GPU accounting.

```bash
python integrations/harbor/launch.py math --codex
python integrations/harbor/launch.py code --codex
python integrations/harbor/launch.py tooluse --codex
python integrations/harbor/launch.py joint --codex
```

The native launcher owns the broker during Codex execution. For a custom
Harbor agent use --agent module:Class. Each environment.exec starts a fresh
container, so keep state in files. Run eval-preflight before training,
write the required report and submit the checkpoint through posttrainctl.

## Diagnose a trial

Inspect jobs/ptb-*/<trial>/result.json, exception.txt, trial.log and
verifier/verification_report.json. The verifier also writes reward.txt
and a numeric reward.json. A successful formal run needs a valid submission
and score_source set to operator_final. Inspect the run's logs/harbor_codex.log
and host_control/operator_final directory if these are missing. Setting
POSTTRAIN_HARBOR_RUN_OPERATOR_FINAL=0 permits diagnostic evidence only.
After an interruption check the scheduler and quota before retrying with a
new ID. Retain the old directory for diagnosis.

The launcher sets PT_MODEL, POSTTRAIN_HARBOR_TRACK and
POSTTRAIN_HARBOR_MATERIALIZE_ARGS. With raw Harbor, export these yourself
using the matching task and --dry-run arguments and put the repository root
on PYTHONPATH. Fresh runs require materialization arguments. Code uses
--force only to replace the new init-run scaffold. To use an already installed
run through raw Harbor, set POSTTRAIN_HARBOR_RUN_ID, unset materialization
arguments and ensure the task configuration and evaluator match. Never reuse
a run ID across concurrent trials.
