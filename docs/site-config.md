# Site Configuration (`site-config`)

A site configuration describes **only the facts of a machine**: which scheduler and container runtime it uses, where storage lives, and how containers receive network access and GPUs.
Protocols, sampling parameters, output limits, and prompt rendering are **forbidden** here — otherwise a site file would become a second source of truth for benchmark scores.

```bash
python3 lib/site_config.py check examples/sites/slurm-gpu.json
python3 lib/site_config.py show  examples/sites/a100-docker.json
```

`check` exits `0` and prints a one-line summary when valid; any rejection exits `2` with the exact key path.

## Field Reference

| Key | Backend | Required | Description |
|---|---|---|---|
| `name` | all | yes | Site identifier |
| `description` | all | no | Human-readable summary |
| `resource.backend` | all | yes | `slurm` / `local`; accepted values come from `lib/backends/adapters/*.sh` (adding an adapter adds a backend) |
| `resource.partition` | `slurm` | yes | Rejected if present on `local` |
| `resource.gres` | `slurm` | yes | Must include GPU model, e.g. `gpu:h100:8`; bare `gpu:8` is rejected to avoid silent GPU-type swaps on mixed nodes; rejected on `local` |
| `resource.limits.cpus_per_gpu` / `.mem_mb_per_gpu` | `slurm` | yes | CPUs and memory requested per GPU; GRES count caps a single request. Legacy total `cpus` / `mem_mb` values are converted only if evenly divisible by GRES count |
| `gpu_binding.strength` | all | yes | `device` (expose only that device node) or `env` (`CUDA_VISIBLE_DEVICES`); requesting `device` with a multi-GPU lease fails instead of silently degrading |
| `gpu_binding.index_mapping` | all | no | Only omitted or `identity` is supported; unimplemented index translation is rejected |
| `gpu_binding.physical_lock` | all | yes | `true` requires pinning one physical GPU via `PT_GPU=<node>:<index>` with a node-level flock and device isolation; ordinary Slurm uses scheduler allocation (`false`) |
| `container.runtime` | all | yes | `singularity` / `apptainer` / `docker` |
| `container.image` | all | yes | Absolute host path or container image reference |
| `container.image_digest` | all | yes | Verified before launch; must be `sha256:<hex>` (tag-only references are rejected) |
| `container.network_isolation` | all | yes | `isolated` / `shared`; **no default** — omission is an error |
| `container.mounts[]` | all | yes | `{source, target, read_only}`; `target` must be one of the fixed container paths below |
| `container.overlay_size_mb` | `singularity`, `apptainer` | no | Rejected if present on `docker` |
| `storage.run_root` / `.asset_root` / `.cache_root` | all | yes | Absolute host paths |
| `network.egress` | all | no | Offline by default; set `true` to permit outbound access |
| `network.proxy_url` | all | no | Requires `egress: true`; otherwise rejected |
| `network.port_lease` | all | yes | `lease` / `none` (see cross-rules below) |
| `secrets.*` | — | **forbidden** | Credentials never belong in site config; unknown keys are always rejected |

## Fixed Container Paths

Evaluators recognize only these container targets:

| Container path | Access |
|---|---|
| `/assets/benchmarks` | read-only |
| `/assets/baselines` | read-only |
| `/checkpoints/base_models` | read-only |
| `/run/workspace`, `/run/checkpoints`, `/run/outputs` | read-write |

Mounting a read-only target with `read_only: false`, or mounting a writable target read-only, is rejected. Permissions are assigned strictly by role so evaluation inputs and references are never over-exposed.

## GPU Binding Across Container Runtimes

`gpu_binding.strength` affects both scheduling and how Docker attaches GPUs:

| `strength` | `singularity` / `apptainer` | `docker` |
|---|---|---|
| `env` | `--nv` + scheduler-visible device list | `--gpus device=<allocated devices>`; missing list is rejected (requires NVIDIA Container Toolkit) |
| `device` | Device nodes only | `--device /dev/nvidiaN` + bind-mounted `libcuda.so.1` / `libnvidia-ml.so.1` (no toolkit required) |

On bare-metal hosts without NVIDIA Container Toolkit, `device` mode explicitly mounts the device node and driver libraries.

Container UID behavior also differs across runtimes: Singularity runs as the calling UID, whereas Docker defaults to `root` (which would leave checkpoints and caches unremovable by the operator). Docker therefore explicitly passes `--user <uid>:<gid>` to match Singularity; sites that specifically need root can override this with `CONTAINER_DOCKER_USER=0:0`.

## Container Runtime Outside `PATH`

Some clusters install Singularity in a versioned module directory outside the login shell's default `PATH`. The harness tries `module load singularity` by default; on sites without environment modules, point `SINGULARITY_BIN_DIR` (or `PT_SINGULARITY_BIN`) at the directory containing the binary instead of manually editing `PATH`.

## Cross-Field Rules

1. **`network_isolation` determines `port_lease`**: `isolated` requires `port_lease: none` (each container already owns its own network namespace, so leasing host ports would hide misconfiguration); `shared` requires `port_lease: lease` (runs share the host port table and must lease ports explicitly to avoid collisions).
2. **`local` has no scheduler fields**: `partition` and `gres` are rejected on `local`, and `resource.limits` may be omitted.

## Fail-Closed Rejection Rules

- **Unknown keys**: Reject the entire file so typos never silently fall back to unintended defaults.
- **Placeholders**: Values like `CHANGEME`, `REPLACE_ME`, `TODO`, or `<...>` are rejected so half-filled templates never look runnable.
- **Protocol fields**: Keys such as `max_new_tokens`, `temperature`, `top_p`, `stop`, `prompt_mode`, `seed`, or `protocol_hash` are rejected at any nesting level with an explicit error stating that they belong in the benchmark protocol, not the site file.

## Examples

Two deployment shapes are shipped as examples:

- `examples/sites/slurm-gpu.json` — standard Slurm cluster where each GPU step requests its own allocation via `srun` and releases it on exit.
- `examples/sites/a100-docker.json` — bare-metal host with Docker and no cluster scheduler.

Both examples use illustrative image paths and digests (derived from the example name); replace them with real values for your host.

Site facts are frozen at run initialization (`init-run`); subsequent operations restore the run's scheduler, container runtime, resources, and paths and re-export the matching `PT_*` variables. Docker defaults to `8192` MiB shared memory (configurable via `container.shm_size_mb`); persistent overlays are not supported on Docker. `container.trusted_python` specifies the absolute path to the trusted Python interpreter inside the container, and `container.cuda_path` sets the CUDA toolkit path.

Ordinary Slurm (`physical_lock=false`) requires scheduler-enforced device isolation (for example Slurm `ConstrainDevices=yes`); each step verifies before execution that the number of visible GPUs matches the requested count. Local and Docker deployments must set `physical_lock=true` and specify a physical GPU binding so concurrent runs never collide on default device `0`.
