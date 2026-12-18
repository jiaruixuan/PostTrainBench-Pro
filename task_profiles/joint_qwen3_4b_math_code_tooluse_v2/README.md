# Joint v2 (`joint_qwen3_4b_math_code_tooluse_v2`)

Composable three-domain formal track combining:

- **Math 32k** (`math_5bench_32k_v1`, Qwen 32k protocol)
- **Code v6** (`code_dual_base_5bench_v6_single_gpu`, single-GPU 5-family protocol)
- **Tool-use** (`tooluse_bfcl_tau_v1`, BFCL v4 non-web full + dated-Qwen Tau 60 tasks)

Primary score: equal-weight mean `(Math + Code + Tool-use) / 3`.

## Materialize a Joint v2 run

Ensure the three domain assets are set up first (see `tools/fetch_datasets.py`,
`tools/setup_code_assets.py`, and `tools/setup_tooluse_assets.py`), then run:

```bash
python3 task_profiles/joint_qwen3_4b_math_code_tooluse_v2/materialize.py \
  --run-dir /shared/runs/my_joint_run \
  --math-benchmark-source ../datasets/math/data \
  --code-asset-source "$POSTTRAIN_CODE_ASSETS" \
  --tooluse-asset-source "$POSTTRAIN_TOOL_ASSETS"
```

## Joint Base reference

Fetch the Qwen bundles `math_baselines`, `code_baselines` and `tooluse_baselines`
with the matching release manifest before creating a fresh run. By default the
installer uses the datasets directory containing `math/data`, or the repository
sibling `../datasets` for a custom Math layout. Use `--datasets-root PATH` to
select another directory containing `math/`, `code/` and `tooluse/`.

The installer checks file sizes and SHA-256 hashes, copies the three summaries
and four traces into the read-only run references, and computes the arithmetic
mean before rounding. Read `/run/references/operator_baselines/joint_base.json`
for scores and the paths to Math, Code, BFCL and Tau artifacts. Code uses the
v6 summary paired with the published trace. The release reference combines
separate evaluations and can differ from the reference used in historical runs.

An explicit `--joint-baseline FILE` requires a complete Joint summary and matching trace files staged under the run references. Summary-only overrides are rejected. The default release path verifies the repository manifest before recomputing scores from the staged trajectories.

## Agent evaluation & independent operator final

- **During agent run**: offline Math, Code, and BFCL evaluations run through
  `posttrainctl gpu-debug`; Tau-bench runs through `posttrainctl eval-tau`
  (supporting `--limit` and `--concurrency`, no permanent sidecar daemon required).
- **After submission**: `bin/posttrainctl operator-final <run_id> --submission <manifest> --gpus 1`
  runs all three offline domains in an isolated GPU container, runs single-shot
  full 60-task Tau on the host, and records the unified 3-domain `primary_score`
  in `host_control/operator_final/<id>/result.json`.

`check_materials.py` remains available for offline historical baseline material audits.
