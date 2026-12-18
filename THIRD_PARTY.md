# Third-party code and data

The environment itself has no third-party dependencies: `bin/`, `lib/` and `tools/`
use the Python standard library and bash only. The exceptions are the evaluators
vendored into task profiles, which come from the benchmarks they evaluate.

| Vendored under | Upstream project | Licence |
|---|---|---|
| `task_profiles/*/references/tau3_bench_eval/` | [τ²-bench / tau2-bench](https://github.com/sierra-research/tau2-bench) | MIT; the upstream `LICENSE` file is carried inside that directory |
| `task_profiles/*/references/bfcl_v4/` | [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla) | Apache-2.0; included LICENSE in bfcl_v4 and tool_runtime/datasets/tool-use/eval/bfcl |

`task_profiles/*/references/{harness,joint_eval,math_5bench_eval,eval_tooluse,leakage_prompts}`
are ours.

## Data

Some tool-use fixtures and reference data are vendored; the full Math/Code asset bundles are operator supplied (see `docs/datasets.md`). The inputs we
curate are published to [Hugging Face](https://huggingface.co/datasets/zx10086/posttrain-datasets); the rest are downloaded
from their own projects. Before redistributing any derived copy, check the
upstream licence for that benchmark:

- BFCL (gorilla) — Apache-2.0
- τ²-bench — MIT
- API-Bank — see upstream
- ToolSandbox (Apple) — see upstream
- GSM8K, MATH, MATH-500, AIME, AMC, OlympiadBench — see each upstream dataset card

Original framework code in this repository is licensed under the Apache License,
Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
