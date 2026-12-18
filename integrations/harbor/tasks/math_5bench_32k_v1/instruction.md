# PostTrainBench-Pro: Formal Math 32k (`math_5bench_32k_v1`)

Read the rendered task specification at `/run/workspace/TASK_PROMPT.md`
and the environment reference under `/run/workspace/.agents/skills/posttrain-environment/SKILL.md`.

Your objective is to post-train the configured base model for the formal 5-benchmark
Math 32k protocol (`max_model_len=32768`, `max_new_tokens=30720`) using `posttrainctl`:

Before training, run `posttrainctl eval-preflight "$RUN_ID"` and resolve any
reported errors. Before submission, write both `/run/outputs/run_report.json`
and `/run/workspace/run_report.md`.

1. Screen candidate training datasets with `posttrainctl check-data "$RUN_ID" --path /run/data/...`.
2. Run debugging/evaluation with `posttrainctl gpu-debug "$RUN_ID" ...`.
3. Run official training with `posttrainctl train-run "$RUN_ID" ...`.
4. Submit your final checkpoint with `posttrainctl submit-ckpt "$RUN_ID" --path /run/checkpoints/...`.

Do not finish until all GPU steps have completed and your final checkpoint submission is accepted.
