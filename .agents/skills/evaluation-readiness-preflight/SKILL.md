---
name: evaluation-readiness-preflight
description: Use when task_config requires an evaluation preflight or when configured evaluator assets have changed.
---

# Evaluation Readiness Preflight

If `evaluation.require_preflight_before_training` is enabled, the host requires
a valid evaluator-readiness attestation before `train-run`. Create or refresh
that host-owned attestation with:

```bash
posttrainctl eval-preflight RUN_ID
```

The host invalidates the attestation when the evaluation configuration or an
attested immutable asset changes. A successful command means only that the
configured evaluator passed its readiness check. Agent-created records are not
accepted in place of the host-owned attestation.
