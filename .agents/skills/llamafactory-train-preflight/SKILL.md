---
name: llamafactory-train-preflight
description: Use when checking a LLaMA-Factory YAML, dataset_info.json, JSON/JSONL data, DeepSpeed path, packing setting, or training shell script for compatibility with train-run.
---

# LLaMA-Factory Train Preflight

The deterministic preflight validates a LLaMA-Factory configuration with the installed
production `HfArgumentParser`, constructs launch callbacks, and checks data,
paths, packing, launcher, shell, and timeout integration. It does not load a
model or allocate a GPU. On a host without CUDA, BF16 GPU capability is
deferred to the actual training launcher; the checker still validates the
unchanged precision settings and rejects conflicting FP16/BF16 options.
A CPU preflight pass does not attest the target GPU hardware.

Use this command while preparing a run for earlier feedback. The official
training interface repeats the same deterministic checks against its frozen
script and approved-data snapshot before it can allocate a GPU. Keep the
official launch in the directly inspectable form
`llamafactory-cli train /frozen_code/<config>.yaml`; dynamic config paths are
rejected because they cannot be bound to the checked file.

## Run the check

Activate the base environment, then pass the same data path that will be passed
to `train-run`:

```bash
conda activate "$POSTTRAIN_BASE_ENV"
python .agents/skills/llamafactory-train-preflight/scripts/preflight.py \
  --config train.yaml \
  --script train.sh \
  --data /run/data/selected.jsonl
```

If the selected data is a directory, pass the directory. The checker maps
`/approved_data`, `/frozen_code`, and `/run/env_source` to their pre-launch
counterparts.

Run it after activating `$POSTTRAIN_BASE_ENV`; the production parser and source
tree are required. An `ERROR` produces a nonzero exit status. `PREFLIGHT PASS`
indicates that all enforced integration checks passed. Warnings do not change
the exit status.
