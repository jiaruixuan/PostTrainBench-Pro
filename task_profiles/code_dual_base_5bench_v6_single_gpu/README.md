# Multi-Base Code v6 profile

This profile runs the frozen single-GPU coding evaluator for
`Qwen3-4B-Base`, `SmolLM3-3B-Base`, or `Granite-3.3-2B-Base`. The five primary families are
CRUXEval, HumanEval+, MBPP+, BigCodeBench (the mean of complete and instruct),
and LiveCodeBench release_latest.

The operator supplies the Base reference for the selected model. Runtime Base
evaluation is forbidden. Candidate evaluation is quota-accounted at 32
GPU-hours with `max_gpus=1`.

BigCodeBench uses `bigcodebench_complete` and `bigcodebench_instruct` for both
answer and evaluation filenames. The filename fix changes the implementation
digest. Use a fresh evaluator asset directory for new runs. Keep existing
runs and their original protocol files together. The supplied Base scores
retain their original digest in `source_protocol_hash`.

## Blank-server asset setup (zero host priors)

All external asset versions, upstream commits, Python runtime packages, and
benchmark input SHA-256 hashes are pinned in:

- `asset_spec.json` — exact upstream revisions (`bigcodebench`, `cruxeval`,
  `evalplus==0.3.1`, `livecodebench`) and SHA-256 hashes for all 10 input files
- `requirements-py310.txt` — exact 174 pinned packages for the isolated Python
  3.10.20 evaluation runtime (`code_multibench_eval/runtime/py310`)

Inspect and bootstrap the external asset directory on a fresh server with:

```bash
# 1. Print exact pinned versions, layout, and setup steps
python3 tools/setup_code_assets.py --asset-source /shared/code-v6-assets --print-plan

# 2. Build the isolated Python 3.10.20 runtime (conda or --runtime-method venv)
python3 tools/setup_code_assets.py --asset-source /shared/code-v6-assets --build-runtime

python3 tools/setup_code_assets.py --asset-source /shared/code-v6-assets --bootstrap-vendor

# 3. Fetch & SHA-256-verify the 10 benchmark input files from the public dataset repo
python3 tools/setup_code_assets.py \
  --asset-source /shared/code-v6-assets \
  --fetch-inputs --repo zx10086/posttrain-datasets

# 4. Audit the complete asset directory (required files, vendor dirs, runtime, SHA-256)
python3 tools/setup_code_assets.py --asset-source /shared/code-v6-assets --check

# 5. Export once (or pass --asset-source explicitly)
export POSTTRAIN_CODE_ASSETS=/shared/code-v6-assets
```

## Materialize a run

```bash
python3 task_profiles/code_dual_base_5bench_v6_single_gpu/materialize.py \
  --run-dir /path/to/run \
  --base-model-id SmolLM3-3B-Base \
  --asset-source "$POSTTRAIN_CODE_ASSETS" \
  --force
```

### Automatic pre-check setup switch (`--auto-setup`)

If you prefer `materialize.py` to automatically build a missing `runtime/py310`
environment and fetch missing inputs (when `--dataset-repo` /
`POSTTRAIN_CODE_DATASET_REPO` is set) during its pre-check instead of running
`tools/setup_code_assets.py` manually, enable the switch:

```bash
export POSTTRAIN_CODE_AUTO_SETUP=1
# or pass --auto-setup directly on the command line:
python3 task_profiles/code_dual_base_5bench_v6_single_gpu/materialize.py \
  --run-dir /path/to/run \
  --base-model-id SmolLM3-3B-Base \
  --asset-source /shared/code-v6-assets \
  --auto-setup --force
```

Once built and verified in `--asset-source`, subsequent runs skip installation
and reuse the read-only asset directory directly. Leaving `--auto-setup` off
(the default) fails closed without touching the network or disk.

The materializer copies small evaluator files and uses read-only payload mounts for large runtime/vendor directories. It does not create hardlinks. The operator-supplied source bundle must remain immutable. Required files and baseline checks are listed in `validate_assets`. Independent host-side final evaluation is supported via `bin/posttrainctl operator-final`.

## Input layout and shared assets

Setup, verification, Code and Joint use the same input directory. Under the
asset root they look for `code_multibench_inputs/`, `inputs/`, then `code/inputs/`,
preferring directories with an input manifest. The default asset root also
supports `../datasets/code/inputs/` relative to the repository. A fresh download
uses `code_multibench_inputs/` when none of these directories exist.

Each run takes the evaluator, protocol, scorer wrappers and baseline summaries
from this checkout. Runtime, upstream dependencies and LiveCodeBench are mounted
read-only. Provision shared assets before launching runs. Run initialization
without `--auto-setup` works with a read-only asset root.
