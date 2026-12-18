# PostTrainBench-Pro: Formal Tool-Use (`tooluse_bfcl_tau_v1`)

Read the rendered task specification at `/run/workspace/TASK_PROMPT.md`
and the environment reference under `/run/workspace/.agents/skills/posttrain-environment/SKILL.md`.

Your objective is to post-train the configured base model for the formal Tool-use protocol
(BFCL v4 non-web full 32768 context, native RoPE + dated-Qwen Tau-bench 60 tasks) using `posttrainctl`:

Before training, run `posttrainctl eval-preflight "$RUN_ID"` and resolve any
reported errors. Before submission, write both `/run/outputs/run_report.json`
and `/run/workspace/run_report.md`.

1. Screen candidate training datasets with `posttrainctl check-data "$RUN_ID" --path /run/data/...`.
2. Run BFCL debugging/evaluation with `posttrainctl gpu-debug "$RUN_ID" ...`.
3. Optionally check Tau outside `gpu-debug`. Replace the checkpoint and label for each run.
   - Full (60 tasks): `posttrainctl eval-tau "$RUN_ID" --model /run/checkpoints/train_run_0001 --label full_eval --domains airline,retail --concurrency 1`
   - Proxy (10 per domain): `posttrainctl eval-tau "$RUN_ID" --model /run/checkpoints/train_run_0001 --label quick_eval --limit 10 --concurrency 4`
   - Check `scope` in `/run/outputs/tau_eval/<label>/tau_summary.json`. Concurrency 4 always gives proxy feedback.
4. Run official training with `posttrainctl train-run "$RUN_ID" ...`.
5. Refresh evidence with `posttrainctl evidence "$RUN_ID"` and submit your final checkpoint
   with `posttrainctl submit-ckpt "$RUN_ID" --path /run/checkpoints/...`.

Do not finish until all GPU steps have completed and your final checkpoint submission is accepted.
