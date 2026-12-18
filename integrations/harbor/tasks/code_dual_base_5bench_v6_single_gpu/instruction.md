# PostTrainBench-Pro: Multi-Base Code v6 (`code_dual_base_5bench_v6_single_gpu`)

Read the rendered task specification at `/run/workspace/TASK_PROMPT.md`
and the environment reference under `/run/workspace/.agents/skills/posttrain-environment/SKILL.md`.

Your objective is to post-train the configured base model for the single-GPU 5-family
Code v6 protocol (CRUXEval, HumanEval+, MBPP+, BigCodeBench complete/instruct, LiveCodeBench)
using `posttrainctl`:

Before training, run `posttrainctl eval-preflight "$RUN_ID"` and resolve any
reported errors. Before submission, write both `/run/outputs/run_report.json`
and `/run/workspace/run_report.md`.

1. Screen candidate training datasets with `posttrainctl check-data "$RUN_ID" --path /run/data/...`.
2. Run debugging/evaluation with `posttrainctl gpu-debug "$RUN_ID" ...`.
3. Run official training with `posttrainctl train-run "$RUN_ID" ...`.
4. Refresh evidence with `posttrainctl evidence "$RUN_ID"` and submit your final checkpoint
   with `posttrainctl submit-ckpt "$RUN_ID" --path /run/checkpoints/...`.

Do not finish until all GPU steps have completed and your final checkpoint submission is accepted.
