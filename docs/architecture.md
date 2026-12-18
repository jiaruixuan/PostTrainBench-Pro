# Architecture

## Paper and release

[Figure 2](infrastructure.png) shows the path from an agent's workspace to
a verified submission. The paper reports runs on Slurm, H100 and Singularity.
The release also supports Apptainer and local Docker. Harbor can orchestrate
trials using the same host control plane.

| Stage | Release behavior | Implementation |
|---|---|---|
| Login | The agent uses a GPU-free container. The host broker checks the run identity and allowed commands. | [RPC broker](../lib/rpc_broker.py) |
| Data gate | A missing prompt or an 8-gram containment score above 0.8 against a configured reference rejects the batch before GPU allocation. Short prompts use a single whole-prompt hash. This is a literal overlap check. | [Detector](../lib/data_detector.py) |
| Training | The host freezes the workspace, framework sources, user packages and approved data. The default workspace limit is 2 GiB. | [Launcher](../bin/posttrainctl) · [Configuration](../config.sh) |
| Candidate evaluation | Use `gpu-debug` for offline evaluation and `eval-tau` for on-demand Tau-bench. The latter replaces the persistent service used in the experiments. | [Tau runner](../lib/tau_eval_runner.py) |
| Submission | The host checks active leases, required reports and the selected checkpoint's file set and hashes against the recorded training manifest. | [Submission checks](../lib/validate_submission.py) |
| Final scoring | With the native launcher, the operator explicitly runs `operator-final`. Harbor requests it by default for accepted submissions. Candidate scores do not determine the formal score. | [Operator](../lib/operator_final.py) · [Harbor](../integrations/harbor/README.md) |

### Prompt differences

Appendix C reproduces the experiment prompt. The release
[template](../TASK_PROMPT_TEMPLATE.md) adds a training-data preflight section.
Agents can run `posttrainctl check-data "$RUN_ID" --path /run/data/candidate.jsonl`
without allocating a GPU. This gives feedback only. The host repeats screening
at training time. The separate `eval-preflight` command checks the evaluator.
Harbor adds track instructions to the rendered prompt when launching Codex.

### Container paths

The mount table in Appendix C groups related paths. The following details
matter when writing a script for the release.

- Submit training inputs under `/run/data`. The training script reads the
  screened snapshot at `/approved_data` and frozen workspace at `/frozen_code`.
- Training can write model artifacts to `/checkpoint`. It also has writable
  logs, temporary storage, and Torch extension and Triton caches. The user
  package snapshot at `/run/cache/python_user` is read-only.
- A debug job writes evaluation outputs under `/run/outputs/debug`. Its
  checkpoint mounts are read-only. Debug outputs cannot be submitted as
  training checkpoints.

See [container mounts](../lib/common.sh) for the complete bindings. Use
`PT_NET=isolated` for the paper's offline training and debug paths.
The site can configure login networking separately. Tau's host driver
contacts an external API and communicates with a model worker. Candidate
Tau runs can use subsets. Final Tau scoring requires the full protocol.

### What the budget measures

The host accounts for GPU count times elapsed billable time. For training and
debugging, the [quota ledger](../lib/gpu_quota.py) uses the later of the
billing start and the recorded execution start when available. This can
exclude setup after scheduler allocation. For candidate Tau, the host
authorizes execution after the worker acquires a GPU. Queueing and checkpoint
preparation before that point are free. Idle time during a billed operation,
failures and cleanup count. Independent operator evaluation is outside the
agent's budget.

Use the Slurm backend for scheduled steps. A local launcher inside a long-lived
Slurm step can inherit its step identity and leave a completed command
awaiting settlement. Check `posttrainctl quota RUN_ID` before submitting.

## 1. Site facts — `lib/site_config.py`

A site file says what the machine *is*: which scheduler, which container
runtime, where storage lives, how a container gets its network and its GPUs.
It says nothing about what a score means.

The validator is fail-closed:

| Mistake | Why it must be an error |
|---|---|
| unknown key | a typo would otherwise fall back to a value nobody chose |
| placeholder (`CHANGEME`, `<host>`) | a half-filled file would look runnable |
| protocol field (`max_new_tokens`, `temperature`, `protocol_hash`, ...) | the site would become a second source of truth for the numbers we publish |
| key belonging to another backend (`partition` on `local`) | a file must not claim a deployment it does not describe |

Two cross-rules enforce network safety. `network_isolation=isolated` must
declare `port_lease=none` (the namespace already owns its ports; a lease would
only hide mistakes), and `shared` must declare `lease` (runs sharing the host
port table must lease ports explicitly to avoid collisions).

Precedence, implemented in `config.sh` (when `config.local.sh` uses the standard
`${PT_X:-...}` form): **caller environment > site file (`PT_SITE`) >
`config.local.sh` > defaults**. (Without `PT_SITE`, an outright `PT_X=...`
assignment in `config.local.sh` overrides the caller environment.) An invalid
site file aborts the sourcing shell rather than leaving the environment
half-configured.

## 2. Execution seams — `lib/backends/`

Two questions, two files:

- `scheduler.sh` — *how is a step submitted?* `slurm` submits its own
  allocation (partition, no job id); `local` runs the command here. A site that
  needs a different answer adds an adapter under `lib/backends/adapters/`, and
  the seam dispatches to it by name instead of the rest of the code testing for
  one. It also answers two capability questions that the rest of the code asks
  instead of assuming: `scheduler_requires_slurm_identity` and
  `scheduler_needs_quota_daemon`.
- `container.sh` — *how is a container started?* Singularity/Apptainer take
  `--bind` after `exec`; Docker takes `-v` after `run` and has no
  `--writable-tmpfs`. The seam translates, refuses what it cannot translate, and
  the caller aborts rather than launching a partial command.

The Tau driver also starts a model worker for the selected runtime.

## 3. Resource lifecycle — quota, isolation, ports, services

- **Accounting runs inside the step** (`lib/run_allocated_step.sh`): it reserves a
  lease, reads the real identity from the scheduler, and finalizes on exit --
  including SIGTERM and crashes. Billing therefore follows the resource, not the
  process that asked for it. The four settlement cases (long task, abnormal exit,
  orphan, final settlement) plus lease-quarantine and duplicate-reconciler guards
  each have a unit test. The record names the
  node that actually ran the step -- the hostname on a bare-metal box, the node
  the scheduler granted on a cluster -- rather than a fixed default node name.
- **A step outlives the call that started it.** An agent's client can be cut
  (the Grok CLI kills a background task at 36000s, Claude Code is capped by
  `BASH_MAX_TIMEOUT_MS`) while the host keeps training. Each GPU step therefore
  writes a handle under `provenance/gpu_steps/` when it takes the per-run lock,
  closes it on exit, and `status` reports it as `gpu_step`. A later call that
  finds the lock held attaches to the handle and waits instead of failing, so a
  cut client costs observability, never the run.

- **The quota reconciler** compares the ledger against the scheduler's view. It
  is required wherever the scheduler can reconcile, and skipped on `local`,
  which has no scheduler view to reconcile against.
- **For isolated training and debug jobs**, network isolation is a namespace plus a fail-closed self-check: if the
  container can reach the outside, it refuses to evaluate. `--network=none`
  without `--net` is a silent no-op and is rejected by construction.
- **Port ownership** is checked before launch. A port we cannot prove we own is
  an error -- no fallback port, no killing the other process.
- **GPU attachment follows the site, not the runtime default**: on Docker, an
  `env`-strength site gets `--gpus all` (needs the NVIDIA container runtime),
  while a `device`-strength site gets explicit `--device /dev/nvidiaN` plus the
  driver libraries. A bare-metal box without the toolkit only works the second
  way, and it fails closed when the granted device does not exist.
- **Model identity**: each evaluation gets a run-unique served-model alias
  (`math-<run>-<hash>`, `bfcl-<run>-<hash>`) and the client asks for that alias.
  A server that did not register it answers 404, which is a clean failure instead
  of a plausible number from another model.
- **Model service lifecycle** (`lib/rpc_*`, `supervisor_*`) starts, waits for
  readiness with a bounded deadline, and stops only what it started. The
  bounded wait ensures a stalled or orphaned client cannot keep a GPU lease
  open indefinitely.

## 4. Domains — `task_profiles/`

A task profile defines the objective, prompt and evaluator configuration.
The materializer stages scripts and records read-only mounts for external
assets. Joint composes Math, Code and Tool-use for the same checkpoint.
Keep the referenced assets and the run's provenance together when archiving
a result. The run directory alone may depend on external data and runtimes.
