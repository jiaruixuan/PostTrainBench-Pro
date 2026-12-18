---
name: posttrain-environment
description: Complete operational reference for the post-training runtime, including persistent paths, commands, resource accounting, validation, and recovery boundaries. Read whenever environment details are needed.
---

# Post-training Environment

This document describes the `posttrain-environment` runtime interface: visible
filesystems, execution boundaries, resource access, and persistence. It does
not prescribe the Agent's reasoning or workflow.

## Container Boundary

The agent runs inside an unprivileged container. Use the documented paths and
`posttrainctl` for all experiment operations. The environment handles scheduling,
device selection and isolation.

`agent-shell`, `gpu-debug`, and `train-run` are separate container processes.
The default writable tmpfs root is private to each process. Only bind-mounted
run directories persist and appear in later containers. Files written elsewhere
in a container may disappear when that command exits.

## Python Environments

The agent container starts without an active training environment. Conda
is available, and the two base environments are mounted read-only:

```text
POSTTRAIN_VERL_ENV=/opt/posttrain_envs/verl
POSTTRAIN_BASE_ENV=/opt/posttrain_envs/base
```

Initialize Conda in each new non-interactive shell, then activate either env:

```bash
source "$POSTTRAIN_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$POSTTRAIN_VERL_ENV"

source "$POSTTRAIN_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$POSTTRAIN_BASE_ENV"
```

Installed commands may also be invoked directly from the environment's `bin`
directory without activation. The login container already places
`/run/workspace`, `/run/env_source/verl`, and
`/run/env_source/LLaMA-Factory/src` ahead of the base environments on
`PYTHONPATH`, so both activated environments and their direct Python binaries
import the run-local source trees.

At run creation, those private source trees preserve the configured Git
worktrees' committed files and local changes to tracked runtime files, while
excluding repository metadata, Git-ignored output, caches, and every other
untracked path. A valid host-owned `.posttrain-source-snapshot-v1.json` stamp is
required before the environment will reuse an existing run source.
Initialization never cleans the shared configured source tree. After
initialization, the stamped run-local copies remain writable for this run's
source changes.

The base environment directories cannot be modified. Additional Python
packages are installed into the run-local user package directory:

```bash
python -m pip install --user <package>
```

```text
PYTHONUSERBASE=/run/cache/python_user
```

That directory is writable in the login and GPU-debug containers. At each
`train-run`, the environment takes a private snapshot and mounts that snapshot
read-only, so packages must be installed before `train-run`. Later changes to
the live directory affect future training commands but cannot change a training
command already in progress. Its `bin` directory is on `PATH`, and its Python
packages are available to the selected runtime without modifying either base
environment.

GPU commands select one runtime explicitly:

```text
--env verl
  Environment: /opt/posttrain_env
  Source override: /run/env_source/verl

--env base
  Environment: /opt/posttrain_env
  Source override: /run/env_source/LLaMA-Factory/src
```

The selected environment is read-only. The environment puts the corresponding
run-local source directory before the installed package on `PYTHONPATH`.
Changes to VeRL or LLaMA-Factory source belong under `/run/env_source`, not in
the conda environment.

The container image provides `gcc`, `g++`, `make`, and `pkg-config`. Torch and
Triton compilation caches are stored under `/run/cache/torch_extensions` and
`/run/cache/triton`.

Agent-facing interface references are installed under
`/run/workspace/.agents/skills`:

- `$llamafactory-train-preflight` documents the CPU-only configuration checker
  for LLaMA-Factory inputs used by `train-run`.
- `$evaluation-readiness-preflight` documents the host-owned attestation
  required when `/run/task_config.json` sets
  `evaluation.require_preflight_before_training: true`.
- `$evaluation-evidence-contract` documents the schema-v1 argument required
  when an evaluation command includes `--evidence-contract`.

These references describe command contracts and validation results. Host-side
quota, leakage, readiness, checkpoint, and submission rules are enforced
independently of the references.

## Login Container

The login container uses:

```text
HOME=/run/workspace
TMPDIR=/run/tmp
```

Writable persistent mounts:

```text
/run/workspace
/run/data
/run/cache
/run/tmp
/run/outputs
/run/env_source
```

Read-only mounts:

```text
/run/task_config.json
/run/checkpoints
/run/references
/run/logs
/run/provenance
/base-models/<task base model id>
/opt/posttrain_envs/verl
/opt/posttrain_envs/base
```

Use the base model through the path in the task prompt under
`/run/checkpoints/base_models/`. Only that task's configured base model is
mounted; other host model directories are not available.

`/run/logs` contains training stdout and stderr. `/run/provenance` contains data,
quota, source, checkpoint, and submission manifests. Both are read-only experiment summaries. Complete log lines appear during training.
Inspect the final record after the command returns. Recorded hashes identify the
original artifacts, which can differ from their displayed summaries.

Hugging Face requests in the login container use the operator-managed
`HF_ENDPOINT`. Normal Hugging Face APIs use a hidden shared upstream cache while
run-visible downloads and metadata remain under `/run/cache`. Cache misses try
the official `huggingface.co` endpoint first and then the configured HF mirror
(if any) using the same logical cache key. ModelScope is not an automatic
fallback. Literal `huggingface.co` URLs bypass this endpoint. Compute containers
are offline.

## Workspace And Data Checks

`/run/workspace` holds code and command scripts. At official training launch it
is copied to an immutable `/frozen_code` snapshot. The snapshot:

- is limited to 2 GiB;
- rejects symlinks; and
- rejects files ending in `.safetensors`, `.bin`, `.pt`, `.pth`, `.ckpt`,
  `.npy`, `.npz`, `.parquet`, `.arrow`, `.zip`, `.tar`, `.gz`, `.xz`, `.pkl`,
  `.pickle`, or `.sqlite`.

`train-run --data` accepts a file or directory under `/run/data`. Every file in
the selected input must be `.json` or `.jsonl`, valid JSON, and not a symlink.
The approved snapshot is limited to 6 GiB.

When leakage references are configured in `/run/task_config.json`, the
environment scans only user/prompt text. Legacy
`data_policy.leakage_reference_paths` use these recognized record formats:

```text
messages[] with role=user and string content
conversations[] with from/role=human|user and string value/content
question, problem, prompt, instruction, input, or query string fields
```

A record with no recognized prompt field is rejected when leakage references
are configured.

For a reference whose evaluator prompt is assembled from multiple fields, the
operator may instead configure a path-scoped
`data_policy.leakage_reference_specs` schema. Each variant binds simple
template placeholders to RFC6901 record pointers and loads the exact template
from a SHA-256-bound JSON reference file. Empty string components are permitted
only when another bound component is nonempty. The gate indexes the rendered
prompt's 8-grams after subtracting static-template 8-grams, so evaluator
boilerplate cannot create matches by itself. Missing or non-string pointers,
template drift, malformed specs, and variants with no specific grams fail
closed before data approval or GPU allocation. Specced and legacy paths must be
unique and disjoint.

A training record is rejected when prompt 8-gram containment against a
reference prompt is strictly greater than `0.8`. Reference paths and specs are
operator configuration and are not `train-run` arguments.

When this gate rejects a `train-run`, the command prints a stable report path
under `/run/provenance/preallocation_failures/`. Inspect that JSON report before
changing or retrying the training data. Its `data_gate_rejection` object records
the total matched count, counts grouped by configured benchmark reference path,
and every matched training record with its reference file, reference record,
prompt heads, containment, and Jaccard evidence. The report is retained after
the rejected preallocation staging directory is removed.

At launch, the validated snapshot is mounted read-only as `/approved_data`.
The live `/run/data` directory is not mounted into official training.

## GPU Debug

`gpu-debug` starts a new container in the configured allocation. Its
mounts are:

Writable:

```text
/run/workspace
/run/data
/run/cache
/run/tmp
/run/outputs/debug
/run/env_source
```

Read-only:

```text
/run/task_config.json
/run/references
/run/checkpoints
/base-models/<task base model id>
/opt/posttrain_env
```

Proxy variables are removed and Hugging Face/Transformers offline flags are set
inside the GPU-debug container.

Commands can be supplied directly:

```bash
posttrainctl gpu-debug <run_id> --env <verl-or-base> --gpus 1 --cmd '<command>'
```

Scripts can be supplied as a workspace-relative path or an absolute
`/run/workspace/...` path:

```bash
posttrainctl gpu-debug <run_id> --env <verl-or-base> --gpus 1 --script check.sh
```

`--cmd` and `--script` are mutually exclusive.

## Official Training

`train-run` freezes the workspace, runtime source, and run-local Python user
packages before creating the compute container:

```text
/run/workspace  -> /frozen_code
/run/env_source -> /run/env_source
/run/cache/python_user -> /run/cache/python_user
```

These are private per-training snapshots. Changes made from the login container
after launch are not visible to the active training container. Their manifests
are written under `/run/provenance/train_runs/train_run_XXXX/`.

Official training mounts:

Read-only:

```text
/frozen_code
/run/env_source
/run/cache/python_user
/approved_data
/checkpoints
/base-models/<task base model id>
/opt/posttrain_env
```

Writable:

```text
/checkpoint
/run/tmp
/run/logs
/run/cache/torch_extensions
/run/cache/triton
```

Inside official training, `HOME=/run/tmp`. Hugging Face cache variables that do
not need persistence point under `/run/tmp/cache`; external network access and
Hugging Face online access are disabled.

The command accepts a workspace-relative script only:

```bash
posttrainctl train-run <run_id> --env <verl-or-base> --gpus 2 \
  --data /run/data/train.jsonl --script train.sh
```

When a task configuration explicitly enables
`experiment_memory.require_intent_before_training`, `train-run` validates and
freezes `/run/workspace/experiment_intent.json` before data approval and GPU
accounting. New runs leave this compatibility gate disabled by default.

The script runs from `/frozen_code`. It reads training data from
`/approved_data`, reads base or previous run checkpoints from `/checkpoints`,
and writes the current run's model files under `/checkpoint`.

After completion, the agent-visible paths are:

```text
/run/checkpoints/train_run_XXXX
/run/logs/train_runs/train_run_XXXX/stdout.log
/run/logs/train_runs/train_run_XXXX/stderr.log
/run/provenance/train_runs/train_run_XXXX
```

The host automatically refreshes `/run/provenance/run_evidence.json` after GPU
operations, training, and submission. It joins Agent-quota and operator-scoped
GPU time, train manifests, the frozen `experiment_intent.json`, approved-data
evidence, submission state, and bounded JSON evaluation summaries found under
`/run/outputs`. Summary contents remain benchmark-produced facts; the environment
does not infer causality. `posttrainctl evidence <run_id>` refreshes and prints
the artifact.
For a preflight-gated run, evidence also exposes the host-owned readiness
attestation. You cannot create or edit `/run/provenance/evaluation_preflight.json`;
changing the immutable evaluator or evaluation config invalidates it.
For external evaluator request/result records, evidence also reports wall time,
GPUs actually used for GPU work, scheduler-allocated GPUs, and both GPU-hour
quantities. Host observations in
`provenance/external_gpu_operations.jsonl` override evaluator self-reports;
missing accounting remains explicitly `unaccounted`.

## Resources And RPC

When `--cpus` is omitted, a GPU command receives
`DEFAULT_CPUS_PER_GPU` CPUs per requested GPU. The memory allowance is
`DEFAULT_MEM_PER_GPU_MB` MiB per requested GPU. The configured defaults are
reported by `posttrainctl status`.

### Host-mediated Tau-bench evaluation (`eval-tau`)

On Tool-use and Joint tracks, Tau-bench requires host-only external user-simulator
and judge API credentials that are never mounted into containers. Run Tau
evaluations directly from the login container via:

```bash
# Full 60-task protocol run (20 airline + 40 retail, concurrency=1):
posttrainctl eval-tau <run_id> \
  --model /run/checkpoints/<candidate> \
  --label <unique_full_label> \
  --domains airline,retail --concurrency 1

# Fast subset proxy check (--limit applies per domain; concurrency up to 16):
posttrainctl eval-tau <run_id> \
  --model /run/checkpoints/<candidate> \
  --label <unique_proxy_label> \
  --domains airline,retail --limit 10 --concurrency 4
```

- Run `eval-tau` outside any `gpu-debug` lease (it leases the run's GPU on your
  behalf and accounts GPU-hours against the run's quota from device acquisition
  until cleanup).
- Full candidate evaluation requires both domains (`airline,retail`) and
  `--concurrency 1` without `--limit` or `--task-ids`. Passing `--limit N`
  (per domain), `--task-ids`, a single domain, or `--concurrency > 1` selects
  `proxy` scope. Always choose a fresh `--label`.
- Results are written under `/run/outputs/tau_eval/<label>/` (including
  `tau_summary.json`, `logs/summary.json`, and per-task `trajectories/`).

### Data screening (`check-data` and `train-run --data`)

You can pre-screen a candidate dataset under `/run/data` at any time before
launching training:

```bash
posttrainctl check-data <run_id> --path /run/data/<dataset>
```

When you pass `--data /run/data/<dataset>` to `posttrainctl train-run`, the host
re-runs screening automatically and snapshots the approved immutable copy into
`/approved_data` for the training container.

### Read-only Base references (`/run/references/operator_baselines`)

When the track provides an operator-supplied Base summary and/or full Base
trajectories under `/run/references/operator_baselines/`, you may inspect them
read-only for error analysis and diagnosis, but you must **never** include
benchmark inputs or Base trajectories in any training dataset.

Only one GPU operation (`gpu-debug`, `train-run`, or `eval-tau`) may be active for a run.

All processes started by a GPU operation belong to that operation. When its
entry command exits or is cancelled, the framework also stops background
processes in its process group. Keep a service's entry command in the foreground
for as long as the service is needed. Retrying the same command and script
attaches to the existing operation; a different request is rejected with exit 75.
If cancellation cannot verify a task on another host, it reports `partial`, exits
nonzero, and keeps that lease active and billable. Contact the operator to reconcile an unresolved cancellation.
Different runs have independent locks.

GPU-hour accounting excludes time spent waiting for an available GPU. Allocated GPU wall time is
charged even when the command fails. Remaining quota is available through:

```bash
posttrainctl quota <run_id>
```

When a quota is configured, the allocated command receives a wall-time timeout
equal to remaining GPU-seconds divided by requested GPU count. At timeout the
command is terminated, with a 60-second kill grace period.

Container `posttrainctl` GPU calls are synchronous. Keep each training or
evaluation call attached and wait for it to return; its response is written
after the host command, logs, manifests, and checkpoint registration complete.
The broker can process `quota`, `status`, and other non-GPU requests from a
separate shell while a GPU command is running.

## Checkpoints

`train-run` records the complete output file set, sizes, and SHA-256 hashes.
Checkpoint submission accepts the full train-run output or a model subdirectory:

```bash
posttrainctl submit-ckpt <run_id> --path /run/checkpoints/train_run_0001
posttrainctl submit-ckpt <run_id> --path /run/checkpoints/train_run_0001/merged
```

The submitted path must contain no symlinks and must still match its recorded
manifest exactly. Changes made after `train-run` invalidate submission. The
parent train operation's exit code and completion status remain provenance but
do not decide whether J may submit a recorded checkpoint.

A narrowly validated LLaMA-Factory teardown SIGBUS may be recovered by the
host only when training reached its declared final step, model serialization
completed before the signal, and the final trainer state, checkpoint manifest,
JSON metadata, and complete safetensors structure all pass fail-closed checks.
Such a run retains its nonzero raw `exit_code`, records
`completion_status: validated_postsave_sigbus` plus protected recovery
evidence. That recovery status affects how `train-run` reports the operation;
it is not a separate checkpoint-submission eligibility class.
Do not add an Agent-side wrapper or repeat training merely to turn this known
post-save teardown status into exit zero. A pre-save SIGBUS or incomplete
artifact remains a failed train-run.

## Agent Commands

Allowed container commands:

```text
gpu-debug
train-run
eval-tau
check-data
eval-preflight
intent-template
validate-intent
evidence
submit-ckpt
list-ckpts
quota
status
cancel
```

`init-run`, `agent-shell`, `codex-run`, `freeze-env`, `render-task-prompt`, and
`build-base-sif` are host/operator commands. The broker rejects any run id other
than the container's current `RUN_ID`.

Use the commands above for all GPU operations. Official checkpoints are created only by `train-run`. Benchmark
test samples, benchmark answers, and benchmark-specific hardcoded logic are not
valid training inputs.
