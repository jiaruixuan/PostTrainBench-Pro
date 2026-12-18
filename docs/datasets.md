# Datasets

The repository carries the logic and the manifest; the bytes live outside it, in
the public [Hugging Face dataset repository](https://huggingface.co/datasets/zx10086/posttrain-datasets). No token is required for downloads.

| What | Where |
|---|---|
| Curated benchmark inputs | `datasets/manifest.json` → public dataset repo |
| Third-party benchmarks | upstream repositories, pinned by revision |
| Base models | the site (`PT_MODELS`), never redistributed |
| Container image | the site (`PT_IMAGE`) |

Every file is pinned by sha256. The materialiser
(`task_profiles/math_5bench_32k_v1/materialize.py`) refuses to stage a benchmark whose
sha256 or row count differs from
`task_profiles/math_5bench_32k_v1/references/math_5bench_eval/protocol.template.json`, so
a stale or partial download fails loudly instead of moving a score.

## Get the data

```bash
python3 tools/fetch_datasets.py --dest ..        # ../datasets/ beside this checkout
python3 tools/fetch_datasets.py --dest .. --check # verify only, write nothing
```

`--dest` is the *asset root*: a bundle's `dest` field in the manifest is appended
to it. The default is this checkout's parent, because a task profile resolves its
inputs as `<repo>/../datasets/...`.

Files are downloaded only when missing or when their sha256 differs; `--force`
re-downloads. If
the machine has no direct egress, point `HTTPS_PROXY` at the site proxy.

## What is in the public repository

Five bundles are published in `datasets/manifest.json`: `math`,
`math_baselines`, `code`, `code_baselines`, and `tooluse_baselines` (see the
bundle table below). The curated `math` input bundle contains:

| Path | Rows | Used by |
|---|---|---|
| `aime24/test.jsonl` | 30 | Math 5-bench |
| `aime25/test.jsonl` | 30 | Math 5-bench |
| `amc23/test.jsonl` | 83 | Math 5-bench |
| `math500/test.jsonl` | 500 | Math 5-bench |
| `gsm8k/test.jsonl` | 1319 | Math 5-bench |
| `gsm8k/train.jsonl` | 7473 | training data (screened) |
| `hendrycks_math/train.jsonl` | — | training data (screened) |
| `hendrycks_math_plus_aime_historical/train.jsonl` | — | training data (screened) |
| `olympiadbench/test.jsonl` | 674 | leakage reference only |

`olympiadbench` is a *leakage reference*: it is never trained on, it is the thing
training data is checked against.

The project's Apache-2.0 license covers the original framework code. Each
benchmark retains its own terms. Check the upstream terms before reusing
or redistributing data.

## Publish (maintainer)

```bash
# rebuild the manifest from what is on disk (no network, no token)
python3 tools/publish_datasets.py --source-root ../datasets --repo zx10086/posttrain-datasets --public

# --public labels bundles and applies to newly created repos. Existing visibility is set on the Hub.
export HF_TOKEN=hf_...
python3 tools/publish_datasets.py --source-root ../datasets \
    --repo zx10086/posttrain-datasets --public --upload
```

The publisher uses the Hub's HTTP API directly (no `huggingface_hub`
dependency). Files under 5 MB go through the commit API as base64; larger ones go
through the LFS batch endpoint and are committed as pointer files, which is what
the Hub's own client does.

The bundle table lives in `tools/publish_datasets.py` (`BUNDLES`) and supports
all four track asset bundles under a single `--source-root ../datasets` tree:

| Bundle | Directory under `--source-root` | Destination under `--dest` | Contents |
|---|---|---|---|
| `math` | `math/data` | `datasets/math/data` | Math 5-bench test/train JSONLs + `olympiadbench` leakage ref |
| `math_baselines` | `math/baselines` | `datasets/math/baselines` | Per-variant baseline archives (`<variant>/{baseline.json,trace/,protocol.json,summary.sha256}`) |
| `code` | `code/inputs` | `datasets/code/inputs` | Code v6 benchmark input files |
| `code_baselines` | `code/baselines` | `datasets/code/baselines` | Code v6 base-model traces & baselines (`qwen3_4b`, `smollm3`, `granite`) |
| `tooluse_baselines` | `tooluse/baselines` | `datasets/tooluse/baselines` | Tool-use BFCL+Tau base-model traces & baselines (`qwen3_4b`, `smollm3`, `granite`) |
| `tooluse` *(optional)* | `tooluse` | `datasets/tooluse` | Optional operator-staged offline Tool-use assets (not currently in `manifest.json`; fetch the pinned MiniLM encoder via `tools/setup_tooluse_assets.py --fetch-encoder`) |

When `--bundle` is omitted, `publish_datasets.py` publishes every bundle whose
directory is present under `--source-root` and skips absent optional ones.

## Third-party benchmarks

These are not redistributed here; fetch them from their own repositories and
place them where the profile expects them. Check each licence before shipping a
derived copy.

| Benchmark | Upstream | Notes |
|---|---|---|
| BFCL v3/v4 | `ShishirPatil/gorilla` (Berkeley Function Calling Leaderboard) | evaluator code is vendored under `task_profiles/*/references/bfcl_v4` |
| τ-bench / τ²-bench | `sierra-research/tau2-bench` | evaluator code is vendored under `task_profiles/*/references/tau3_bench_eval`, licence included there |
| API-Bank | `AlibabaResearch/DAMO-ConvAI/api-bank` | |
| ToolSandbox | `apple/ToolSandbox` | |

## Verify without the network

```bash
python3 -m unittest tests.test_dataset_manifest
```

That test checks the manifest against the protocol template: same files, same
sha256, every entry well-formed. It does not need the bytes.
