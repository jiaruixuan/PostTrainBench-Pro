# Formal Task Profiles

Task profiles are operator-side sources for creating new PostTrainBench-Pro runs.
They do not modify completed runs. Each canonical domain track has exactly one
formal profile, with shared evaluator code stored under `_shared/`:

| Track | Profile Directory | Summary |
| --- | --- | --- |
| Math | `math_5bench_32k_v1` | Formal 5-benchmark Math 32k (`qwen3_4b`, `smollm3`, `granite`; `max_new_tokens=30720`, `max_model_len=32768`) |
| Code | `code_dual_base_5bench_v6_single_gpu` | Formal 5-benchmark Code v6 single-GPU (`max_new_tokens=32768`, `max_model_len=32768`) |
| Tool-use | `tooluse_bfcl_tau_v1` | Formal BFCL v4 non-web full (32768 context, native RoPE, `max_tokens=1536`) + dated-Qwen Tau-bench 60 tasks (`max_tokens=512/1024/1024`) |
| Joint | `joint_qwen3_4b_math_code_tooluse_v2` | Formal Joint readiness checker (`check_materials.py`) and multi-domain evaluation aggregator (`references/joint_eval/`) |

Legacy experimental profiles (`12k` Math v1/v2, `math_model_native_5bench_v1`,
Code `v5`, and Joint `v1`) have been removed in this release.

Profiles are materialized only after `posttrainctl init-run` has created the
target run. See each profile's README for the exact command.
