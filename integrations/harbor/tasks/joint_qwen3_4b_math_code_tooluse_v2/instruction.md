# PostTrainBench-Pro: Formal Joint v2 (`joint_qwen3_4b_math_code_tooluse_v2`)

Read `/run/workspace/TASK_PROMPT.md` and the environment reference
under `/run/workspace/.agents/skills/posttrain-environment/SKILL.md`.

Your objective is to maximize the equal-weight three-domain primary score
`(Math 32k + Code v6 + Tool-use (BFCL+Tau)/2) / 3`:

Before training, run `posttrainctl eval-preflight "$RUN_ID"` and resolve any
reported errors. Before submission, write both `/run/outputs/run_report.json`
and `/run/workspace/run_report.md`.

1. Screen training datasets with `posttrainctl check-data "$RUN_ID" --path /run/data/...`.
2. Run offline Math, Code, or BFCL evaluations via `posttrainctl gpu-debug "$RUN_ID" ...`.
3. Optionally check Tau outside `gpu-debug`. Replace the checkpoint and label for each run.
   - Full (60 tasks): `posttrainctl eval-tau "$RUN_ID" --model /run/checkpoints/train_run_0001 --label full_eval --domains airline,retail --concurrency 1`
   - Proxy (10 per domain): `posttrainctl eval-tau "$RUN_ID" --model /run/checkpoints/train_run_0001 --label quick_eval --limit 10 --concurrency 4`
   - Check `scope` in `/run/outputs/tau_eval/<label>/tau_summary.json`. Concurrency 4 always gives proxy feedback.
4. Run official training via `posttrainctl train-run "$RUN_ID" ...`.
5. Submit your final checkpoint via `posttrainctl submit-ckpt "$RUN_ID" --path /run/checkpoints/...`.
