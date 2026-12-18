# Assets and validation

The release carries framework code, evaluator definitions, protocol files and selected tool-use fixtures. Images, model weights, complete benchmark inputs, Code runtime/vendor bundles and operator baselines are supplied by the operator. `RELEASE_MANIFEST.json` records every shipped file; internal import inventories are not distributed.

| Asset | Operator supplies | Verification |
|---|---|---|
| Container | image and read-only runtime environment | site image digest checked before execution; installed libraries still require real container verification |
| Base model | selected model directory | only that model is exposed read-only to the run |
| Formal Math | benchmark data, original baseline JSON, full trace, original protocol, summary SHA-256 | materializer checks counts, input hashes, response scores and semantic agreement; final repeats evidence/bundle checks |
| Code v6 | immutable evaluator, inputs, runtime/vendor tree, prompt contract and baselines | `validate_assets` checks required files, protocol identity, prompt hash and model-specific baseline identity; this does not replace independent final scoring |
| Tool-use | operator task/cache assets (including pinned `all-MiniLM-L6-v2` encoder) and host Tau API credentials | frozen Tau descriptor, host-mediated `posttrainctl eval-tau`, task counts and readiness checks |

## Formal Math

Follow [the formal profile](../task_profiles/math_5bench_32k_v1/README.md). Use `tools/fetch_datasets.py --bundle math_baselines` to obtain 5,570 samples per model. The 32k task uses a matching Qwen 32k baseline and archived 16k SmolLM3 and Granite historical references (pinned by model and SHA-256; candidates and final evaluation always run at 32k). Each trace is validated offline.

Benchmark data can be installed and checked using `tools/fetch_datasets.py`; see [datasets.md](datasets.md). For Formal Math, never update a historical baseline's `protocol_hash` to match a newer profile (historical 16k controls remain pinned to `historical_16k.json`).

## Code v6

Code v6 pins its full external asset contract in
[asset_spec.json](../task_profiles/code_dual_base_5bench_v6_single_gpu/asset_spec.json)
and
[requirements-py310.txt](../task_profiles/code_dual_base_5bench_v6_single_gpu/requirements-py310.txt)
(Python 3.10.20, pinned `bigcodebench`/`cruxeval`/`livecodebench` commits,
`evalplus==0.3.1`, and SHA-256 hashes for all 10 benchmark input files).

On a fresh server, bootstrap and verify the asset directory using
[tools/setup_code_assets.py](../tools/setup_code_assets.py):

```bash
python3 tools/setup_code_assets.py --asset-source /shared/code-v6-assets --print-plan
python3 tools/setup_code_assets.py --asset-source /shared/code-v6-assets --build-runtime --bootstrap-vendor
python3 tools/setup_code_assets.py --asset-source /shared/code-v6-assets --check
export POSTTRAIN_CODE_ASSETS=/shared/code-v6-assets
```

Then pass `--asset-source "$POSTTRAIN_CODE_ASSETS"` (or rely on
`POSTTRAIN_CODE_ASSETS`) to
[the Code materializer](../task_profiles/code_dual_base_5bench_v6_single_gpu/materialize.py).
Required paths are enumerated in `validate_assets`, and the selected Base
reference must match the shipped canonical Code v6 `protocol_hash`
(`59a08435...`, updated after the BigCodeBench `answers/bigcodebench_*.jsonl`
path compatibility fix) and model identity. Each shipped Code v6 baseline JSON
explicitly preserves `source_protocol_hash` (`8f02d742...`, recording the
original historical sampling protocol before the path-name alignment) alongside
the compatibility `protocol_hash` (`59a08435...`).

Small evaluator files are copied. Large runtime/vendor directories are exposed by read-only payload mounts, not hardlinks. The operator must keep the source bundle immutable while runs use it. Code v6 supports independent host-side `bin/posttrainctl operator-final` evaluation.

## Legacy and unavailable entries

Legacy experimental profiles (Math 12k, Code v5, and Joint v1) were removed so each track has one canonical formal profile. Joint v2 (`joint_qwen3_4b_math_code_tooluse_v2`) is composable across Math 32k, Code v6, and Tool-use, including multi-track `operator-final`.

## Replay scope

Archived Math scoring replay compares fixed responses without a model. LiveCodeBench replay is an opt-in execution test. BigCodeBench has environment dependencies such as NLTK corpora and date-sensitive tests; a passing generic unit suite does not verify a site's full evaluator bundle. Tau's historical rewards are frozen inputs when testing aggregation, because recomputing model-judged rewards requires external calls.

## Training & evaluation Python environments

Pinned package lists and patches for `PT_ENV_VERL` (`complete_posttrain_env`) and
`PT_ENV_BASE` (`base_posttrain_env`) live in `env_specs/` and can be built or
verified on any blank server via `tools/setup_envs.py`:

```bash
python3 tools/setup_envs.py --print-plan
python3 tools/setup_envs.py --build all --dest ../conda_envs
python3 tools/setup_envs.py --check --verl ../conda_envs/complete_posttrain_env --base ../conda_envs/base_posttrain_env
```

Container recipes are shipped under `examples/singularity/posttrain_base.def`
(Slurm + Singularity) and `examples/docker/posttrain.Dockerfile` (bare-metal Docker).

## Base model preparation (`Granite-3.3-2B-Base` and `SmolLM3-3B-Base`)

`Qwen3-4B-Base` works out of the box as downloaded from Hugging Face.

1. **`Granite-3.3-2B-Base`**: IBM's `ibm-granite/granite-3.3-2b-base` weight matrix already
   reserves `vocab_size = 49159` for IBM's 7 official role/tool tokens (`49152..49158`),
   but the raw Base repo omits them and `chat_template.jinja`. Run once after downloading
   (weights are untouched):

   ```bash
   python3 tools/prepare_granite_tokenizer.py --model-dir "$PT_MODELS/Granite-3.3-2B-Base"
   python3 tools/prepare_granite_tokenizer.py --model-dir "$PT_MODELS/Granite-3.3-2B-Base" --check
   ```

2. **`SmolLM3-3B-Base`**: Upstream `HuggingFaceTB/SmolLM3-3B-Base` ships scalar
   `eos_token_id: 128001` (`<|end_of_text|>`) only in `config.json` and
   `generation_config.json`, omitting `128012` (`<|im_end|>`). Because vLLM strips
   special tokens before string stop matching when `skip_special_tokens=True`, SmolLM3
   runs require `eos_token_id: [128001, 128012]` in both `config.json` and
   `generation_config.json` (matching the experimental server configuration). Run once
   after downloading (weights and tokenizer files are untouched):

   ```bash
   python3 tools/prepare_smollm3_eos.py --model-dir "$PT_MODELS/SmolLM3-3B-Base"
   python3 tools/prepare_smollm3_eos.py --model-dir "$PT_MODELS/SmolLM3-3B-Base" --check
   ```
