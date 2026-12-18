# Self-contained code benchmark evaluator

This bundle implements the immutable `code_multibench_posttrain_aligned_v6_dual_single_gpu`
protocol without runtime access to `posttrain-code` or a host Conda
environment. It contains the fixed prompt contract, vLLM generation scripts,
and official scorers with their source trees. The harness maintains one Python
3.10 scorer environment at `system/shared_envs/code_multibench_eval_py310` and
mounts it read-only at the bundle's fixed runtime path. Runs therefore install
only the evaluator code and scorer payload instead of copying the environment.

There is one evaluation protocol and no prescribed sequence of evaluation
stages. The harness agent chooses when to evaluate and may set
`LIMIT_PER_BENCH` to any positive integer for a deterministic subset. It may
also set `SUBSET_SEED`; omitting `LIMIT_PER_BENCH` runs the full benchmark.
Prompt rendering, decoding, scoring, and aggregation remain identical for
subset and full calls. BigCodeBench is generated and scored in both complete and
instruct splits; the family score is their arithmetic mean.

`diagnostics.json` reports length stops, invalid outputs, severe repetition,
and prompt echo. These metrics are informational: the evaluator never accepts,
rejects, promotes, or eliminates a checkpoint based on their rates.

For `EVAL_PHASE=generate` with `LIMIT_PER_BENCH`, an optional
`HEALTH_COMPONENT_TIMEOUT_SECONDS` independently bounds each serial benchmark
component and continues after a timeout. The diagnostics record completion and
available output health for every component. This is a health-only guard: the
score phase refuses guarded answers unless all components completed, and the
ordinary/full evaluator behavior is unchanged when the variable is absent.

Install the bundle into a run with:

```bash
bin/posttrainctl install-reference-bundle RUN_ID code_multibench_eval
```

The installed path is `/run/references/code_multibench_eval`. Run
`preflight.sh` before spending GPU time. It checks the managed runtime prefix,
prompt contract, implementation and scorer hashes, benchmark inputs, baseline,
and protocol hash.
