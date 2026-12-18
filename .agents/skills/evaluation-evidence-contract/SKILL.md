---
name: evaluation-evidence-contract
description: Author the schema-v1 lineage contract required when a task launches gpu-debug with --evidence-contract. Use the task's own evaluator protocol, checkpoint, scope, metric, and implementation files; this Skill defines only the host interface and does not choose an evaluation recipe.
---

# Evaluation Evidence Contract

When the task's evaluation command includes `--evidence-contract`, write the
contract before launching `gpu-debug`. Use this complete schema:

```json
{
  "schema_version": 1,
  "model_path": "/run/checkpoints/train_run_0001/model",
  "summary_path": "/run/outputs/debug/eval_label/summary.json",
  "protocol": {
    "id": "task-defined-protocol-id",
    "role": "target",
    "metric": {
      "name": "task-defined-metric-name",
      "json_pointer": "/primary_score",
      "direction": "higher"
    },
    "parameters": {}
  },
  "implementation_files": [
    "/run/references/evaluator/eval.sh"
  ]
}
```

## Field rules

- The top level must be a JSON object no larger than 64 KiB.
- `schema_version` must be the integer `1`.
- `model_path` must name the exact organizer Base model exposed by the task or
  an existing checkpoint under a registered
  `/run/checkpoints/train_run_XXXX/...` path. Obey any task rule that forbids
  evaluating Base.
- `summary_path` must be a fresh, nonexistent path below
  `/run/outputs/debug/`. The evaluator must write a JSON object no larger than
  256 KiB there.
- `protocol` must be a JSON object. The host fingerprints the complete object
  except for `role` and `predicts`, so include every task-specific setting
  needed to distinguish the measurement, such as scope, component selection,
  sample identifiers or seed, decoding, aggregation, and resource-relevant
  evaluator settings. `parameters` is a conventional place for those settings
  but is not itself required by the host.
- `protocol.id` must be a nonempty string naming the measurement protocol.
- `protocol.role` must be exactly `health`, `proxy`, or `target`.
- For `role: "proxy"`, `protocol.predicts` is required, must be a nonempty
  protocol ID, and must differ from `protocol.id`.
- For `health` and `target`, omit `protocol.predicts`; it is rejected when
  present.
- `protocol.metric` is required. `name` must be a nonempty string;
  `json_pointer` must be an RFC 6901 pointer selecting one finite numeric value
  from the completed summary; `direction` must be exactly `higher` or `lower`.
- `implementation_files` must contain 1 through 16 unique regular-file paths.
  Each path must be under `/run/references/` or `/run/workspace/`, must contain
  no symlink component, must already exist, and must be no larger than 16 MiB.
  List every script or configuration file that materially defines the
  measurement.

The contract, checkpoint identity, implementation-file hashes, command, and
protocol fingerprint are frozen by the host before GPU execution. A
pre-existing summary is rejected. If an implementation file changes before
result collection, the observation is invalid. An undeclared `gpu-debug`
cannot be classified retroactively.

## Role-specific shapes

A target or health observation uses the schema above with the corresponding
`role` and no `predicts`. A proxy adds only its declared target:

```json
"protocol": {
  "id": "task-defined-subset-v1",
  "role": "proxy",
  "predicts": "task-defined-full-v1",
  "metric": {
    "name": "task-defined-score",
    "json_pointer": "/score",
    "direction": "higher"
  },
  "parameters": {
    "scope": "task-defined-reduced-scope",
    "seed": 123
  }
}
```

Launch with the exact contract path required by the task:

```bash
posttrainctl gpu-debug RUN_ID --env verl --gpus N \
  --evidence-contract /run/workspace/eval_contract.json \
  --script /run/workspace/run_eval.sh
```

This contract declares lineage only. It does not prescribe a benchmark,
measurement role, sample count, subset/full ordering, decoding configuration,
parallelism, or checkpoint-selection policy.
