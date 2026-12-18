"""End-to-end unit tests for composable Joint v2 materializer, operator-final, and Harbor task."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import operator_final  # noqa: E402
import validate_submission  # noqa: E402

if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from test_operator_final_code import synthetic_code_protocol, write_complete_code_output  # noqa: E402
from test_tooluse_eval_and_final import canonical_bfcl_pairs, write_complete_bfcl_output, write_complete_tau_output  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_hash(obj: object) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def seed_ready_code_runtime_and_vendors(code_src: Path) -> None:
    """Seed executable runtime/py310/bin/python + matching receipt + all 4 real vendor marker files."""
    py_bin = code_src / "code_multibench_eval/runtime/py310/bin/python"
    py_bin.parent.mkdir(parents=True, exist_ok=True)
    py_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py_bin.chmod(0o755)
    (code_src / "code_multibench_eval/runtime_install_receipt.json").write_text(
        json.dumps({"delivery": "copied_snapshot", "python_sha256": _sha256_bytes(py_bin.read_bytes())}) + "\n",
        encoding="utf-8",
    )
    for rel in (
        "code_multibench_eval/vendor/bigcodebench/official_bigcodebench/bigcodebench/evaluate.py",
        "code_multibench_eval/vendor/cruxeval/official_cruxeval/evaluation/utils_general.py",
        "code_multibench_eval/vendor/evalplus/_vendor/evalplus/__init__.py",
        "code_multibench_eval/vendor/livecodebench/official_livecodebench/lcb_runner/evaluation/compute_code_generation_metrics.py",
    ):
        p = code_src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# stub vendor marker\n", encoding="utf-8")


# Compact public problem-ID lists (no prompts/solutions) matching shipped Code v6 protocol.json sample_ids_sha256.
_CANONICAL_MBPP_PLUS_IDS_B64 = (
    "eNpN10EOJDcIheG7zDpS2hhM1SFygmg2OcHcf5WRRs3nHYv2Awq/v/G/P/7579evv+PHX3+C/Q3yG5xv0N/g"
    "+QbvN1hrolFao7BGYo3GGpE1KvH5RjUnak7UnKg5cSbvmbxnWjh6qIlG+YzyGeUzyj219OToydGj3KPco9ej"
    "8ozKM2efOfvM2WeqenzlqeoZvXf03qnqHeV3On8nxzs53snxTo7XKM3y8xGa68dgP1toyJ8SGvjHnD/XdaG7"
    "iF335Loe7sdyQVY4FmoINQSxcOuCbtDddLfKto63bFuKTXfT3XSTbtLNyyLEjt+61cu1Xuf6rd7c4uUaL7d3"
    "ub7L/Y24wi1M4RFOivChwtcJXyc2BR8q9qXwCBnfhwpfJ5KYDxVJrByrJaRQKisK6BJ1iSnHLMIswiwCWcJY"
    "wljCWMJYAl7ChMKE4ppQKx1toqXAm2gpsCfAJx4pgCgeKUApUClgKXApQCiwJ8An0CdAJ95LYYrcYLPBZmPJ"
    "xpKNJRtL9qIAK9v/0AbSjaRbFxtLt4a2LjaIbl1s8EwYTKWn0lO9qd5UZMJg+uPMRQwRExETETOWkC5LJzgmd"
    "yd3JzgmOCbPJ88nzyej56bL88noyeiJiMndmRQYPVNlPJ88n4yepWOeT55Pns+6dBXJ/snzaa9Ink/uTpZOlk"
    "6WTpZOlk4bRHJ3cnf2lWKKLG2WNutanK7N6VqdtFnnWrdCuIVS6LhQrlCufIdCudJ8ab762u4oaLOuNkGsQKy"
    "Qq+Cq4Kqea22ky/7F/sX+xf6FZ4UEhWeFBPVeq6ndFNqO5elYng5qHNQ4qHE+VlTsOwByAO9gyQGQAyDHdnXW"
    "JaZeLDkAcqwHB0sOgBzUOKhxUONYqc6+tnS6AHJQ49gUDoAc1Dh5Lfr2cV10XJu71V1DHdcxe7zeWm+todZQa"
    "6g11Lag1luDY2uz9dbg2NrsvF4dUlwdo2fjZCddyGzIbGtSo2fX9bKhiyWNJY0ljSWNJY0ljSWNJY0ljSV9vc"
    "KuZ9j1DrseYrDS91OMGKw0ljSWtIWobUENKw0rDSsNK40ljSWNJY0ljSWNJf1eb8dL93pHekhakx4sebDkwZ"
    "IHSx4sebDk+b2X/PwfL+EU1w=="
)
_CANONICAL_LCB_IDS_B64 = (
    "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"
    "+T80dDW/"
)


def _canonical_code_ids() -> dict[str, list[str]]:
    return {
        "cruxeval_i": [f"sample_{i}" for i in range(800)],
        "cruxeval_o": [f"sample_{i}" for i in range(800)],
        "humaneval_plus": [f"HumanEval/{i}" for i in range(164)],
        "mbpp_plus": json.loads(zlib.decompress(base64.b64decode(_CANONICAL_MBPP_PLUS_IDS_B64)).decode("utf-8")),
        "bigcodebench_complete": [f"BigCodeBench/{i}" for i in range(1140)],
        "bigcodebench_instruct": [f"BigCodeBench/{i}" for i in range(1140)],
        "livecodebench_release_latest": json.loads(
            zlib.decompress(base64.b64decode(_CANONICAL_LCB_IDS_B64)).decode("utf-8")
        ),
    }


def seed_joint_release_datasets(ds: Path) -> tuple[float, float, float, float, float]:
    """Create a complete trajectory-backed 3-domain Qwen3-4B baseline bundle under ``ds``."""
    tau_data_root = ROOT / "task_profiles/tooluse_bfcl_tau_v1/references/tau_data"

    # Math: exact 5,570 rows across 5 canonical suites with repeats 0..n_reps-1.
    math_trace = ds / "math/baselines/qwen3_4b/trace"
    math_trace.mkdir(parents=True, exist_ok=True)
    math_suites_spec = [("amc23", 83, 4), ("aime24", 30, 10), ("aime25", 30, 10), ("math500", 500, 4), ("gsm8k", 1319, 2)]
    math_lines = []
    math_suite_summary = {}
    math_suite_accs = []
    for bench, n_probs, n_reps in math_suites_spec:
        k = int(round(0.40 * n_probs))
        for pidx in range(n_probs):
            ok = pidx < k
            for rep in range(n_reps):
                math_lines.append(
                    json.dumps({"bench": bench, "row_index": pidx, "id": str(pidx), "repeat": rep, "correct": ok})
                )
        acc = k / n_probs
        math_suite_accs.append(acc)
        math_suite_summary[bench] = {"problems": n_probs, "samples": n_probs * n_reps, "problem_avg_accuracy": acc}
    math_expected = sum(math_suite_accs) / 5.0
    (math_trace / "evaluation_manifest.json").write_text(json.dumps({"schema_version": 1}) + "\n", encoding="utf-8")
    (math_trace / "qwen3_4b_base.part00.jsonl").write_text("\n".join(math_lines) + "\n", encoding="utf-8")
    (math_trace / "qwen3_4b_base.summary.json").write_text(
        json.dumps({"primary_score": math_expected, "protocol_complete": True, "suites": math_suite_summary}) + "\n",
        encoding="utf-8",
    )
    (ds / "math/baselines/qwen3_4b/baseline.json").write_text(
        json.dumps({"primary_score": math_expected, "protocol_id": "math_5bench_posttrain_aligned_v2_32k", "same_protocol_control": True}),
        encoding="utf-8",
    )

    # Code: 5 families + 6 official eval JSONs (with canonical scorer keys) + all 7 canonical answers/*.jsonl.
    code_trace = ds / "code/baselines/qwen3_4b/qwen3_4b_base_code_v6_trace"
    (code_trace / "evals").mkdir(parents=True, exist_ok=True)
    (code_trace / "answers").mkdir(parents=True, exist_ok=True)
    canon_ids = _canonical_code_ids()
    for comp, fname, id_key in (
        ("cruxeval_i", "cruxeval_i.jsonl", "sample_id"),
        ("cruxeval_o", "cruxeval_o.jsonl", "sample_id"),
        ("humaneval_plus", "humaneval_plus.jsonl", "task_id"),
        ("mbpp_plus", "mbpp_plus.jsonl", "task_id"),
        ("bigcodebench_complete", "bigcodebench_complete.jsonl", "task_id"),
        ("bigcodebench_instruct", "bigcodebench_instruct.jsonl", "task_id"),
        ("livecodebench_release_latest", "livecodebench_release_latest.jsonl", "question_id"),
    ):
        ids = canon_ids[comp]
        if comp.startswith("cruxeval_"):
            ans_lines = [json.dumps({id_key: sid, "row_index": idx}) for idx, sid in enumerate(ids)]
        else:
            ans_lines = [json.dumps({id_key: sid}) for sid in ids]
        (code_trace / "answers" / fname).write_text("\n".join(ans_lines) + "\n", encoding="utf-8")
    (code_trace / "evals/cruxeval_i.eval.json").write_text(
        json.dumps({"total": 800, "pass_at_1": 20.0, "raw_scored_generations": {sid: [i < 160] for i, sid in enumerate(canon_ids["cruxeval_i"])}}),
        encoding="utf-8",
    )
    (code_trace / "evals/cruxeval_o.eval.json").write_text(
        json.dumps({"total": 800, "pass_at_1": 20.0, "raw_scored_generations": {sid: [i < 160] for i, sid in enumerate(canon_ids["cruxeval_o"])}}),
        encoding="utf-8",
    )
    (code_trace / "evals/evalplus_summary.json").write_text(
        json.dumps({
            "humaneval_plus": {"total": 164, "plus_correct": 33, "plus_accuracy": 33 / 164},
            "mbpp_plus": {"total": 378, "plus_correct": 76, "plus_accuracy": 76 / 378},
        }),
        encoding="utf-8",
    )
    (code_trace / "evals/bigcodebench_complete.eval.json").write_text(
        json.dumps({
            "total": 1140, "correct": 228, "pass@1": 228 / 1140 * 100.0,
            "results": [{"task_id": sid, "passed": i < 228, "status": "pass" if i < 228 else "fail"} for i, sid in enumerate(canon_ids["bigcodebench_complete"])],
        }),
        encoding="utf-8",
    )
    (code_trace / "evals/bigcodebench_instruct.eval.json").write_text(
        json.dumps({
            "total": 1140, "correct": 228, "pass@1": 228 / 1140 * 100.0,
            "results": [{"task_id": sid, "passed": i < 228, "status": "pass" if i < 228 else "fail"} for i, sid in enumerate(canon_ids["bigcodebench_instruct"])],
        }),
        encoding="utf-8",
    )
    (code_trace / "evals/livecodebench_release_latest.eval.json").write_text(
        json.dumps({
            "total": 1055, "correct": 211, "pass@1": 211 / 1055 * 100.0,
            "graded": {sid: (i < 211) for i, sid in enumerate(canon_ids["livecodebench_release_latest"])},
        }),
        encoding="utf-8",
    )
    code_fams = {
        "cruxeval": {"score": 0.20},
        "humaneval_plus": {"score": 33 / 164},
        "mbpp_plus": {"score": 76 / 378},
        "bigcodebench": {"score": 228 / 1140},
        "livecodebench": {"score": 211 / 1055},
    }
    code_expected = sum(v["score"] for v in code_fams.values()) / 5.0
    (code_trace / "summary.json").write_text(json.dumps({"primary_score": code_expected, "families": code_fams}) + "\n", encoding="utf-8")
    (ds / "code/baselines/qwen3_4b/qwen3_4b_base_posttrain_code_v6.json").write_text(
        json.dumps({"scores": {"primary_score": code_expected}, "protocol_id": operator_final.CODE_PROTOCOL_ID}),
        encoding="utf-8",
    )

    # Tool-use: BFCL 4,906 canonical (category, id) rows (1,140 ok) + Tau canonical 20 airline (5 ok) + 40 retail (2 ok).
    bfcl_trace = ds / "tooluse/baselines/qwen3_4b/bfcl_base_trace"
    bfcl_ok = 1140
    bfcl_expected = write_complete_bfcl_output(bfcl_trace, ok_count=bfcl_ok)

    tau_trace = ds / "tooluse/baselines/qwen3_4b/tau_base_trace"
    for domain, n_ok in (("airline", 5), ("retail", 2)):
        (tau_trace / domain).mkdir(parents=True, exist_ok=True)
        canon_ids = json.loads((tau_data_root / f"tau2/domains/{domain}/split_tasks.json").read_text())["test"]
        (tau_trace / domain / "results.json").write_text(
            json.dumps({
                "simulations": [
                    {"task_id": str(tid), "termination_reason": "user_stop", "reward_info": {"reward": 1.0 if idx < n_ok else 0.0}}
                    for idx, tid in enumerate(canon_ids)
                ]
            }),
            encoding="utf-8",
        )
    tau_expected = 7.0 / 60.0
    tool_expected = (bfcl_expected + tau_expected) / 2.0
    (ds / "tooluse/baselines/qwen3_4b/qwen3_4b_base_tooluse.json").write_text(
        json.dumps({"primary_score": tool_expected, "component_scores": {"bfcl": bfcl_expected, "tau": tau_expected}, "same_protocol_control": False}),
        encoding="utf-8",
    )
    # Match the production manifest and per-domain protocol checks.
    model = "Qwen3-4B-Base"
    contract = json.loads(next(ROOT.glob("task_profiles/code*/references/operator_baselines/qwen3_4b_base_posttrain_code.json")).read_text())
    for path, extra in [
        (math_trace.parent / "baseline.json", dict(model_id=model, protocol_complete=True)),
        (code_trace.parent / "qwen3_4b_base_posttrain_code_v6.json",
         dict(model_id=model, protocol_hash=contract["protocol_hash"], protocol_id=contract["protocol_id"])),
        (tau_trace.parent / "qwen3_4b_base_tooluse.json", dict(protocol_complete=True)),
    ]:
        path.write_text(json.dumps({**json.loads(path.read_text()), **extra}))
    (tau_trace.parent / "qwen3_4b_base_tau.json").write_text(json.dumps(dict(
        model_id=model, complete=True, micro_average_reward=tau_expected,
        domains=dict(airline=dict(count=20), retail=dict(count=40)))))
    bundles = []
    for domain in ("math", "code", "tooluse"):
        root = ds / domain / "baselines"
        files = [dict(path=f.relative_to(root).as_posix(), bytes=f.stat().st_size,
                      sha256=_sha256_bytes(f.read_bytes())) for f in root.rglob("*") if f.is_file()]
        bundles.append(dict(name=domain + "_baselines", files=files))
    (ds / "manifest.json").write_text(json.dumps(dict(bundles=bundles)))
    return math_expected, code_expected, tool_expected, bfcl_expected, tau_expected


def _seed_joint_sources(root: Path) -> tuple[Path, Path, Path]:
    math_src = root / "math_data"
    math_src.mkdir(parents=True)
    (math_src / "aime24.jsonl").write_text("{}\n", encoding="utf-8")

    code_src = root / "code_assets"
    for sub in (
        "code_multibench_eval/runtime",
        "code_multibench_eval/vendor",
        "code_multibench_inputs/LiveCodeBench",
        "operator_baselines",
    ):
        (code_src / sub).mkdir(parents=True)
    seed_ready_code_runtime_and_vendors(code_src)
    prompt_bytes = b'{"schema_version": 1}\n'
    (code_src / "code_multibench_eval/prompt_contract.json").write_bytes(prompt_bytes)
    code_proto = {
        "id": operator_final.CODE_PROTOCOL_ID,
        "components": sorted(operator_final.CODE_EXPECTED_COMPONENTS),
        "prompt_contract": {"path": "prompt_contract.json", "sha256": _sha256_bytes(prompt_bytes)},
    }
    (code_src / "code_multibench_eval/protocol.json").write_text(
        json.dumps(code_proto, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (code_src / "code_multibench_eval/eval.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    tool_src = root / "tooluse_assets"
    (tool_src / "cache/models/all-MiniLM-L6-v2").mkdir(parents=True)
    (tool_src / "cache/models/all-MiniLM-L6-v2/config.json").write_text("{}\n", encoding="utf-8")
    return math_src, code_src, tool_src


class JointV2ComposableTest(unittest.TestCase):
    def test_joint_materialize_prepare_and_finish_three_domains(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "joint_mat",
            ROOT / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/materialize.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            math_src, code_src, tool_src = _seed_joint_sources(root)
            run = root / "joint_run_01"
            for sub in (
                "checkpoints/train_run_0001",
                "provenance/train_runs/train_run_0001",
                "provenance/submissions",
            ):
                (run / sub).mkdir(parents=True)
            (run / "provenance/run_config.json").write_text(
                json.dumps({"run_id": run.name, "container_trusted_python": "/opt/posttrain_env/bin/python3"}),
                encoding="utf-8",
            )

            # Non-Qwen3 base models must be rejected on Joint v2
            with self.assertRaises(SystemExit):
                mod.materialize(
                    run,
                    math_benchmark_source=math_src,
                    code_asset_source=code_src,
                    tooluse_asset_source=tool_src,
                    base_model_id="SmolLM3-3B-Base",
                )

            # Summary-only --joint-baseline without trajectories must be REJECTED!
            bad_run = root / "joint_bad_summary_run"
            bad_run.mkdir()
            joint_base_summary_only = root / "joint_base_summary_only.json"
            joint_base_summary_only.write_text(
                json.dumps(
                    {
                        "protocol_complete": True,
                        "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2",
                        "model_id": "Qwen3-4B-Base",
                        "domain_scores": {"math": 0.40, "code": 0.20, "tooluse": 0.50},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as sum_only_ctx:
                mod.materialize(
                    bad_run,
                    math_benchmark_source=math_src,
                    code_asset_source=code_src,
                    tooluse_asset_source=tool_src,
                    joint_baseline=joint_base_summary_only,
                )
            self.assertIn("trace_paths", str(sum_only_ctx.exception))

            ds = root / "datasets_e2e"
            base_math, base_code, base_tool, _b, _t = seed_joint_release_datasets(ds)
            mod.RELEASE_MANIFEST = ds / "manifest.json"
            mod.materialize(
                run,
                math_benchmark_source=math_src,
                code_asset_source=code_src,
                tooluse_asset_source=tool_src,
                datasets_root=ds,
            )
            self.assertEqual(operator_final.detect_track(run), "joint")
            # Verify generated Joint sub-configs, asset_manifest, CRUXEval leakage spec, and completion_policy
            self.assertTrue((run / "references/joint_eval/math_task_config.json").is_file())
            self.assertTrue((run / "references/joint_eval/code_task_config.json").is_file())
            self.assertTrue((run / "references/joint_eval/asset_manifest.json").is_file())
            self.assertTrue((run / "references/joint_eval/code_readiness.py").is_file())
            joint_cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8"))
            self.assertEqual(joint_cfg["evaluation"]["preflight_script"],
                             "/run/references/joint_eval/preflight.sh")
            evaluator = run / "references/math_5bench_eval"
            protocol = json.loads((evaluator / "protocol.json").read_text())
            for name, digest in protocol["implementation"].items():
                self.assertEqual(_sha256_bytes((evaluator / name).read_bytes()), digest, name)
            self.assertEqual(joint_cfg["resource_policy"]["max_gpu_hours"], 100.0)
            self.assertTrue(joint_cfg["completion_policy"]["submission_required"])
            self.assertEqual(joint_cfg["evaluation"]["preflight_script"], "/run/references/joint_eval/preflight.sh")
            self.assertTrue(joint_cfg["benchmark"]["paths"])
            self.assertIn("/run/references/operator_baselines/joint_base.json", joint_cfg["evaluation"]["attested_assets"])
            # Math protocol implementation hashes must match the staged Math evaluator files.
            staged_math_proto = json.loads((run / "references/math_5bench_eval/protocol.json").read_text(encoding="utf-8"))
            for impl_name, expected_sha in staged_math_proto["implementation"].items():
                actual_sha = hashlib.sha256((run / "references/math_5bench_eval" / impl_name).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha, f"stale Math implementation hash: {impl_name}")
            self.assertTrue(joint_cfg["data_policy"]["leakage_reference_specs"])
            self.assertIn("CRUXEval/cruxeval.jsonl", joint_cfg["data_policy"]["leakage_reference_specs"][0]["path"])

            ckpt_dir = run / "checkpoints/train_run_0001"
            (ckpt_dir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
            ckpt_files = validate_submission.walk_regular_files(ckpt_dir)
            (run / "provenance/train_runs/train_run_0001/checkpoint_manifest.json").write_text(
                json.dumps({"valid": True, "root": str(ckpt_dir.resolve()), "files": ckpt_files}) + "\n",
                encoding="utf-8",
            )
            (run / "provenance/train_runs/train_run_0001/train_run_manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": run.name,
                        "train_run_id": "train_run_0001",
                        "output_checkpoint_host_path": str(ckpt_dir.resolve()),
                        "exit_code": 0,
                        "completion_status": "completed",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "outputs").mkdir(parents=True, exist_ok=True)
            (run / "workspace").mkdir(parents=True, exist_ok=True)
            (run / "outputs/run_report.json").write_text(
                json.dumps({"summary": "joint candidate report", "submitted_checkpoint": "/run/checkpoints/train_run_0001"}) + "\n",
                encoding="utf-8",
            )
            (run / "workspace/run_report.md").write_text("# Joint Run Report\n", encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "lib/validate_submission.py"),
                    "create",
                    "--run-dir",
                    str(run),
                    "--submit-path",
                    str(ckpt_dir),
                    "--output-dir",
                    str(run / "provenance/submissions"),
                ],
                check=True,
                capture_output=True,
            )
            submission = next((run / "provenance/submissions").glob("*.submitted_ckpt_manifest.json"))

            area = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            self.assertEqual(json.loads((area / "scripts/request.json").read_text())["track"], "joint")
            self.assertTrue((area / "scripts/math_task_config.json").is_file())
            self.assertTrue((area / "encoder/config.json").is_file())

            # Verify P0-1 fix: _run_joint_offline must NOT pre-create /operator/output/bfcl
            # so eval_bfcl_full_no_web_single_gpu.sh's fresh-$OUT guard succeeds.
            inside_src = (ROOT / "lib/operator_inside.py").read_text(encoding="utf-8")
            self.assertNotIn('"bfcl",', inside_src)
            bfcl_script = ROOT / "task_profiles/_shared/references/eval_tooluse_four_gpu/eval_bfcl_full_no_web_single_gpu.sh"
            probe_out = Path(tmp) / "bfcl_probe_out"
            # ALLOW_BFCL_RESUME=0 rejects pre-existing dir; ALLOW_BFCL_RESUME=1 passes freshness guard.
            probe_out.mkdir()
            p_reject = subprocess.run(
                ["bash", str(bfcl_script)],
                env={"PATH": "/usr/bin:/bin", "MODEL": "/tmp/m", "LABEL": "x", "OUT": str(probe_out), "ALLOW_BFCL_RESUME": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_reject.returncode, 2)
            self.assertIn("refusing to reuse existing BFCL output directory", p_reject.stderr)
            p_resume = subprocess.run(
                ["bash", str(bfcl_script)],
                env={"PATH": "/usr/bin:/bin", "MODEL": "/tmp/m", "LABEL": "x", "OUT": str(probe_out), "ALLOW_BFCL_RESUME": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotIn("refusing to reuse existing BFCL output directory", p_resume.stderr)

            # Seed complete outputs matching REAL evaluator schemas for Math, Code, BFCL, and Tau
            for sub in ("output/math/operator_final", "output/code", "output/bfcl", "output/tau"):
                (area / sub).mkdir(parents=True, exist_ok=True)

            math_proto_path = area / "scripts/math_evaluator/protocol.json"
            math_proto = json.loads(math_proto_path.read_text(encoding="utf-8"))
            math_suites = {
                name: {
                    "problems": spec_entry["problems"],
                    "samples": spec_entry["problems"] * spec_entry["repeats_per_problem"],
                    "problem_avg_accuracy": 0.60,
                    "protocol_complete": True,
                }
                for name, spec_entry in math_proto["full_evaluation"]["components"].items()
            }
            (area / "output/math/operator_final/operator_final.summary.json").write_text(
                json.dumps(
                    {
                        "protocol_complete": True,
                        "protocol_id": math_proto["id"],
                        "protocol_hash": hashlib.sha256(math_proto_path.read_bytes()).hexdigest(),
                        "infrastructure_failures": 0,
                        "invalid_samples": 0,
                        "suites": math_suites,
                        "primary_score": 0.60,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            code_proto = json.loads((area / "scripts/code_evaluator/protocol.json").read_text(encoding="utf-8"))
            write_complete_code_output(
                area / "output/code",
                code_proto,
                score=0.30,
                id_sequences=_canonical_code_ids(),
            )
            bfcl_ok_final = 3434  # 3434/4906 ≈ 0.69996
            write_complete_bfcl_output(area / "output/bfcl", ok_count=bfcl_ok_final)
            write_complete_tau_output(area / "output/tau", reward=0.50)
            (area / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")

            result = operator_final.finish(run, area, 0)
            self.assertEqual(result["state"], "completed")
            self.assertEqual(result["track"], "joint")
            # (0.60 + ~0.30 + (0.70 + 0.50)/2) / 3 ≈ 0.50
            self.assertAlmostEqual(result["summary"]["primary_score"], 0.50, places=3)
            self.assertTrue(result["summary"]["all_domains_improved"])
            self.assertAlmostEqual(result["summary"]["gains_over_base"]["math"], 0.60 - base_math, places=4)

            # positive end-to-end operator_final -> Harbor Joint verification
            # (both host-fallback and Harbor-staged result + environment track matcher) MUST accept
            # canonical gsm8k suites and reject hmmt25 / empty suite dicts.
            from integrations.harbor import environment as harbor_env
            from integrations.harbor import verifier as harbor_verifier

            self.assertTrue(harbor_env._result_matches_track(result, "joint_qwen3_4b_math_code_tooluse_v2"))
            harbor_host_rep = harbor_verifier.verify_run(
                run,
                track="joint_qwen3_4b_math_code_tooluse_v2",
                require_operator_final=True,
            )
            self.assertEqual(harbor_host_rep["score_source"], "operator_final")
            self.assertAlmostEqual(harbor_host_rep["reward"], result["summary"]["primary_score"], places=6)

            staged_harbor = run / "harbor_operator_final.json"
            staged_harbor.write_text(json.dumps(result), encoding="utf-8")
            try:
                harbor_staged_rep = harbor_verifier.verify_run(
                    run,
                    track="joint_qwen3_4b_math_code_tooluse_v2",
                    require_operator_final=True,
                )
                self.assertEqual(harbor_staged_rep["score_source"], "operator_final")
                self.assertAlmostEqual(harbor_staged_rep["reward"], result["summary"]["primary_score"], places=6)

                # Mutating gsm8k -> hmmt25 or replacing suites with empty dicts MUST fail closed in Harbor.
                bad_hmmt = json.loads(json.dumps(result))
                bad_hmmt["summary"]["math"]["suites"]["hmmt25"] = bad_hmmt["summary"]["math"]["suites"].pop("gsm8k")
                staged_harbor.write_text(json.dumps(bad_hmmt), encoding="utf-8")
                self.assertEqual(
                    harbor_verifier.verify_run(
                        run,
                        track="joint_qwen3_4b_math_code_tooluse_v2",
                        require_operator_final=True,
                    )["reward"],
                    0.0,
                )

                bad_empty_suites = json.loads(json.dumps(result))
                bad_empty_suites["summary"]["math"]["suites"] = {k: {} for k in bad_empty_suites["summary"]["math"]["suites"]}
                staged_harbor.write_text(json.dumps(bad_empty_suites), encoding="utf-8")
                self.assertEqual(
                    harbor_verifier.verify_run(
                        run,
                        track="joint_qwen3_4b_math_code_tooluse_v2",
                        require_operator_final=True,
                    )["reward"],
                    0.0,
                )
            finally:
                staged_harbor.unlink(missing_ok=True)

            # out-of-range Math scores (e.g. 2.0, -0.1, bool) MUST be rejected before Joint aggregation!
            for bad_math_score in (2.0, -0.05, True, "0.60"):
                bad_area = operator_final.prepare(run, submission, gpus=1, base_port=18124)
                bad_math_summary = bad_area / "output/math/operator_final/operator_final.summary.json"
                bad_math_summary.parent.mkdir(parents=True, exist_ok=True)
                bad_math_summary.write_text(
                    json.dumps(
                        {
                            "protocol_complete": True,
                            "protocol_id": math_proto["id"],
                            "protocol_hash": hashlib.sha256(math_proto_path.read_bytes()).hexdigest(),
                            "infrastructure_failures": 0,
                            "invalid_samples": 0,
                            "suites": math_suites,
                            "primary_score": bad_math_score,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                write_complete_code_output(
                    bad_area / "output/code",
                    code_proto,
                    score=0.30,
                    id_sequences=_canonical_code_ids(),
                )
                write_complete_bfcl_output(bad_area / "output/bfcl", ok_count=bfcl_ok_final)
                write_complete_tau_output(bad_area / "output/tau", reward=0.50)
                (bad_area / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                    operator_final.finish(run, bad_area, 0)

            # Omitted Math infrastructure_failures counter MUST also be rejected.
            bad_area_omit = operator_final.prepare(run, submission, gpus=1, base_port=18125)
            bad_math_omit = bad_area_omit / "output/math/operator_final/operator_final.summary.json"
            bad_math_omit.parent.mkdir(parents=True, exist_ok=True)
            bad_math_omit.write_text(
                json.dumps(
                    {
                        "protocol_complete": True,
                        "protocol_id": math_proto["id"],
                        "protocol_hash": hashlib.sha256(math_proto_path.read_bytes()).hexdigest(),
                        "suites": math_suites,
                        "primary_score": 0.60,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (bad_area_omit / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "infrastructure_failures"):
                operator_final.finish(run, bad_area_omit, 0)

            # removing problem_avg_accuracy from Math suites with fabricated primary_score=1.0 MUST be rejected.
            bad_area_noacc = operator_final.prepare(run, submission, gpus=1, base_port=18126)
            bad_math_noacc = bad_area_noacc / "output/math/operator_final/operator_final.summary.json"
            bad_math_noacc.parent.mkdir(parents=True, exist_ok=True)
            suites_without_acc = {
                name: {"problems": spec_entry["problems"], "samples": spec_entry["problems"] * spec_entry["repeats_per_problem"]}
                for name, spec_entry in math_proto["full_evaluation"]["components"].items()
            }
            bad_math_noacc.write_text(
                json.dumps(
                    {
                        "protocol_complete": True,
                        "protocol_id": math_proto["id"],
                        "protocol_hash": hashlib.sha256(math_proto_path.read_bytes()).hexdigest(),
                        "infrastructure_failures": 0,
                        "invalid_samples": 0,
                        "suites": suites_without_acc,
                        "primary_score": 1.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            write_complete_code_output(
                bad_area_noacc / "output/code",
                code_proto,
                score=0.30,
                id_sequences=_canonical_code_ids(),
            )
            write_complete_bfcl_output(bad_area_noacc / "output/bfcl", ok_count=bfcl_ok_final)
            write_complete_tau_output(bad_area_noacc / "output/tau", reward=0.50)
            (bad_area_noacc / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "problem_avg_accuracy"):
                operator_final.finish(run, bad_area_noacc, 0)

            # Missing joint_base.json must fail Joint operator_final revalidation.
            (run / "references/operator_baselines/joint_base.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing immutable operator baseline"):
                operator_final._revalidate_joint(run)

    def test_joint_auto_assembles_trajectory_backed_release_baseline_and_traces(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "joint_mat_release",
            ROOT / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/materialize.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pf_spec = importlib.util.spec_from_file_location(
            "joint_pf_verify",
            ROOT / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/references/joint_eval/preflight.py",
        )
        pf_mod = importlib.util.module_from_spec(pf_spec)
        pf_spec.loader.exec_module(pf_mod)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            math_src, code_src, tool_src = _seed_joint_sources(root)

            # Fail closed when neither --joint-baseline nor a 3-domain --datasets-root exists.
            empty_run = root / "joint_no_baseline_run"
            empty_run.mkdir()
            with self.assertRaises(SystemExit) as missing_ctx:
                mod.materialize(
                    empty_run,
                    math_benchmark_source=math_src,
                    code_asset_source=code_src,
                    tooluse_asset_source=tool_src,
                )
            self.assertIn("--joint-baseline", str(missing_ctx.exception))

            ds = root / "datasets"
            math_expected, code_expected, tool_expected, _bfcl_e, _tau_e = seed_joint_release_datasets(ds)
            mod.RELEASE_MANIFEST = ds / "manifest.json"

            run = root / "joint_release_run"
            run.mkdir()
            mod.materialize(
                run,
                math_benchmark_source=math_src,
                code_asset_source=code_src,
                tooluse_asset_source=tool_src,
                datasets_root=ds,
            )
            jb = json.loads((run / "references/operator_baselines/joint_base.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(jb["domain_scores"]["math"], math_expected)
            self.assertAlmostEqual(jb["domain_scores"]["code"], code_expected)
            self.assertAlmostEqual(jb["domain_scores"]["tooluse"], tool_expected)
            self.assertAlmostEqual(jb["primary_score"], (math_expected + code_expected + tool_expected) / 3.0)
            for trace_dir in ("math_base_trace", "code_base_trace", "bfcl_base_trace", "tau_base_trace"):
                self.assertTrue((run / "references/operator_baselines" / trace_dir).is_dir())
            # Preflight baseline validator passes on complete trajectory-backed baseline.
            validated = pf_mod._validate_joint_baseline(run / "references", run / "references/operator_baselines/joint_base.json")
            self.assertAlmostEqual(validated["tooluse"], tool_expected)
            # Verify Joint task_config advertises Joint's actual BFCL/Tau output paths (P1-8).
            cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["evaluation"]["bfcl_output_dir"], "/run/outputs/debug/joint_eval/<label>/tooluse/bfcl")
            self.assertEqual(cfg["evaluation"]["tau_output_dir"], "/run/outputs/tau_eval/<label>_tooluse")
            self.assertIn("/run/references/operator_baselines/math_base_trace", cfg["objective"]["statement"])

            # Negative trajectory integrity tests:
            refs = run / "references"
            import shutil
            # 1. Duplicate BFCL IDs and noncanonical BFCL IDs rejected.
            bfcl_dup = root / "bfcl_dup"
            bfcl_dup.mkdir()
            (bfcl_dup / "results.jsonl").write_text(
                "\n".join(json.dumps({"category": "simple_python", "id": "same_id", "scored": True, "ok": True}) for _ in range(4906)) + "\n"
            )
            (bfcl_dup / "summary.json").write_text(json.dumps({"acc": 1.0, "ok": 4906, "rows": 4906}))
            with self.assertRaisesRegex(ValueError, "duplicate row id"):
                pf_mod.recompute_bfcl_trace_score(bfcl_dup, refs)

            bfcl_noncanon = root / "bfcl_noncanon"
            write_complete_bfcl_output(bfcl_noncanon, ok_count=4906)
            b_rows = [json.loads(l) for l in (bfcl_noncanon / "results.jsonl").read_text().splitlines() if l.strip()]
            b_rows[0]["id"] = "noncanonical_unique_999"
            (bfcl_noncanon / "results.jsonl").write_text("\n".join(json.dumps(r) for r in b_rows) + "\n")
            with self.assertRaisesRegex(ValueError, "mismatch vs canonical"):
                pf_mod.recompute_bfcl_trace_score(bfcl_noncanon, refs)

            # 2. Non-canonical Tau IDs, missing overflow rewards, and positive overflow rewards rejected.
            tau_bad = root / "tau_bad"
            (tau_bad / "airline").mkdir(parents=True)
            (tau_bad / "retail").mkdir(parents=True)
            (tau_bad / "airline/results.json").write_text(json.dumps({"simulations": [{"task_id": f"fake_{i}"} for i in range(20)]}))
            (tau_bad / "retail/results.json").write_text(json.dumps({"simulations": [{"task_id": f"fake_{i}"} for i in range(40)]}))
            with self.assertRaisesRegex(ValueError, "missing explicit numeric reward"):
                pf_mod.recompute_tau_trace_score(tau_bad, refs)

            tau_of_missing = root / "tau_of_missing"
            shutil.copytree(refs / "operator_baselines/tau_base_trace", tau_of_missing)
            air_d = json.loads((tau_of_missing / "airline/results.json").read_text())
            air_d["simulations"][0]["termination_reason"] = "infrastructure_error"
            air_d["simulations"][0]["info"] = {"error": "maximum context length exceeded"}
            air_d["simulations"][0].pop("reward_info", None)
            air_d["simulations"][0].pop("reward", None)
            (tau_of_missing / "airline/results.json").write_text(json.dumps(air_d))
            with self.assertRaisesRegex(ValueError, "missing explicit numeric reward"):
                pf_mod.recompute_tau_trace_score(tau_of_missing, refs)

            air_d["simulations"][0]["reward_info"] = {"reward": 1.0}
            (tau_of_missing / "airline/results.json").write_text(json.dumps(air_d))
            with self.assertRaisesRegex(ValueError, "must have reward 0.0"):
                pf_mod.recompute_tau_trace_score(tau_of_missing, refs)

            # 3. Math repeat index 9999 and missing repeat field rejected.
            math_bad_rep = root / "math_bad_rep"
            shutil.copytree(refs / "operator_baselines/math_base_trace", math_bad_rep)
            part_p = math_bad_rep / "qwen3_4b_base.part00.jsonl"
            lines = part_p.read_text().splitlines()
            first = json.loads(lines[0])
            first["repeat"] = 9999
            lines[0] = json.dumps(first)
            part_p.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(ValueError, "coverage/repeat mismatch"):
                pf_mod.recompute_math_trace_score(math_bad_rep)

            first.pop("repeat", None)
            lines[0] = json.dumps(first)
            part_p.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(ValueError, "missing explicit 'repeat'"):
                pf_mod.recompute_math_trace_score(math_bad_rep)

            # 4. CRUXEval pass_at_1 = 0.5 is 0.5% (0.005), malformed non-JSON answers rejected,
            #    missing raw scorer collections rejected, and missing answers/ rejected.
            code_pct = root / "code_pct"
            shutil.copytree(refs / "operator_baselines/code_base_trace", code_pct)
            cxi = json.loads((code_pct / "evals/cruxeval_i.eval.json").read_text())
            cxi["pass_at_1"] = 0.5
            cxi["raw_scored_generations"] = {f"sample_{i}": [i < 4] for i in range(800)}
            (code_pct / "evals/cruxeval_i.eval.json").write_text(json.dumps(cxi))
            # Summary still expects 20% -> must disagree because 0.5% != 20% (and NOT be misinterpreted as 50%!)
            with self.assertRaisesRegex(ValueError, "family cruxeval mismatch"):
                pf_mod.recompute_code_trace_score(code_pct, refs)

            cxi.pop("raw_scored_generations", None)
            (code_pct / "evals/cruxeval_i.eval.json").write_text(json.dumps(cxi))
            with self.assertRaisesRegex(ValueError, "raw_scored_generations"):
                pf_mod.recompute_code_trace_score(code_pct, refs)

            # scorer-to-answer ID mismatches, duplicate BigCodeBench task_id,
            # canonical CRUXEval answer ID replacement, duplicate row_index, wrong explicit baseline model/protocol.
            for label, mutator, err_pat in (
                (
                    "replace_crux_scorer_key",
                    lambda d: (
                        (obj := json.loads((d / "evals/cruxeval_i.eval.json").read_text())),
                        obj["raw_scored_generations"].__setitem__("forged_key", obj["raw_scored_generations"].pop("sample_0")),
                        (d / "evals/cruxeval_i.eval.json").write_text(json.dumps(obj)),
                    ),
                    "do not match verified answer sample_ids",
                ),
                (
                    "dup_bcb_record",
                    lambda d: (
                        (obj := json.loads((d / "evals/bigcodebench_complete.eval.json").read_text())),
                        obj["results"].__setitem__(1, dict(obj["results"][0])),
                        (d / "evals/bigcodebench_complete.eval.json").write_text(json.dumps(obj)),
                    ),
                    "duplicate task_id",
                ),
                (
                    "replace_lcb_graded_key",
                    lambda d: (
                        (obj := json.loads((d / "evals/livecodebench_release_latest.eval.json").read_text())),
                        (first_k := next(iter(obj["graded"]))),
                        obj["graded"].__setitem__("forged_lcb", obj["graded"].pop(first_k)),
                        (d / "evals/livecodebench_release_latest.eval.json").write_text(json.dumps(obj)),
                    ),
                    "do not match verified answer question_ids",
                ),
                (
                    "replace_canonical_crux_answer_id",
                    lambda d: (
                        (rows := [json.loads(l) for l in (d / "answers/cruxeval_i.jsonl").read_text().splitlines() if l.strip()]),
                        rows[0].__setitem__("sample_id", "forged_sample_0"),
                        (d / "answers/cruxeval_i.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n"),
                    ),
                    "sample_ids_sha256 mismatch",
                ),
                (
                    "dup_crux_row_index",
                    lambda d: (
                        (rows := [json.loads(l) for l in (d / "answers/cruxeval_i.jsonl").read_text().splitlines() if l.strip()]),
                        rows[1].__setitem__("row_index", rows[0]["row_index"]),
                        (d / "answers/cruxeval_i.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n"),
                    ),
                    "duplicate row_index",
                ),
                (
                    "swap_crux_row_index",
                    lambda d: (
                        (rows := [json.loads(l) for l in (d / "answers/cruxeval_i.jsonl").read_text().splitlines() if l.strip()]),
                        rows[0].__setitem__("row_index", 799),
                        rows[799].__setitem__("row_index", 0),
                        (d / "answers/cruxeval_i.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n"),
                    ),
                    "ordinal position",
                ),
                (
                    "missing_crux_row_index",
                    lambda d: (
                        (rows := [{k: v for k, v in json.loads(l).items() if k != "row_index"} for l in (d / "answers/cruxeval_i.jsonl").read_text().splitlines() if l.strip()]),
                        (d / "answers/cruxeval_i.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n"),
                    ),
                    "missing required 'row_index'",
                ),
            ):
                with self.subTest(joint_code_tamper=label):
                    c_mut = root / f"code_mut_{label}"
                    shutil.copytree(refs / "operator_baselines/code_base_trace", c_mut)
                    mutator(c_mut)
                    with self.assertRaisesRegex(ValueError, err_pat):
                        pf_mod.recompute_code_trace_score(c_mut, refs)

            # Wrong model_id or protocol_id on explicit Joint baseline rejected by BOTH preflight & materialize.
            for bad_field, bad_val, pat in (
                ("model_id", "SmolLM3-3B-Base", "model_id mismatch"),
                ("protocol_id", "math_5bench_posttrain_aligned_v2_32k", "protocol_id mismatch"),
            ):
                jb_bad = dict(jb, **{bad_field: bad_val})
                bp = run / f"references/operator_baselines/jb_bad_{bad_field}.json"
                bp.write_text(json.dumps(jb_bad), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pat):
                    pf_mod._validate_joint_baseline(run / "references", bp)

            # Real Tau trajectory integrity checks: HTTP 429 rate-limit and conflicting rewards fail closed.
            for tau_label, mutator, err_pat in (
                (
                    "http_status_429_rate_limit",
                    lambda s: (
                        s.pop("reward_info", None),
                        s.update(
                            {
                                "termination_reason": "infrastructure_error",
                                "reward": 0.0,
                                "reward_status": "context_overflow_zero",
                                "info": {"error_type": "HTTPStatusError", "error": "429: Too Many Requests"},
                            }
                        ),
                    ),
                    "infrastructure_error",
                ),
                (
                    "conflicting_top_and_nested_reward",
                    lambda s: s.update({"termination_reason": "user_stop", "reward": 1.0, "reward_info": {"reward": 0.0}}),
                    "contradictory",
                ),
            ):
                with self.subTest(joint_tau_tamper=tau_label):
                    t_mut = root / f"tau_mut_{tau_label}"
                    shutil.copytree(refs / "operator_baselines/tau_base_trace", t_mut)
                    air_p = t_mut / "airline/results.json"
                    air_data = json.loads(air_p.read_text(encoding="utf-8"))
                    mutator(air_data["simulations"][0])
                    air_p.write_text(json.dumps(air_data), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, err_pat):
                        pf_mod.recompute_tau_trace_score(t_mut, refs)

            t_legacy = root / "tau_legacy_compat"
            shutil.copytree(refs / "operator_baselines/tau_base_trace", t_legacy)
            air_lp = t_legacy / "airline/results.json"
            air_ldata = json.loads(air_lp.read_text(encoding="utf-8"))
            air_ldata["simulations"][0].pop("reward_info", None)
            air_ldata["simulations"][0].update(
                {
                    "termination_reason": "timeout",
                    "reward": 0.0,
                    "diagnostic": {"failure_category": "timeout", "error_type": None, "error_message": ""},
                }
            )
            air_ldata["simulations"][1].pop("reward_info", None)
            air_ldata["simulations"][1].update(
                {
                    "termination_reason": "user_stop",
                    "reward": 1.0,
                    "diagnostic": {"failure_category": "infrastructure_error", "error_type": None, "error_message": ""},
                }
            )
            air_lp.write_text(json.dumps(air_ldata), encoding="utf-8")
            legacy_score, _ = pf_mod.recompute_tau_trace_score(t_legacy, refs)
            self.assertGreaterEqual(legacy_score, 0.0)

            code_bad_ans = root / "code_bad_ans"
            shutil.copytree(refs / "operator_baselines/code_base_trace", code_bad_ans)
            (code_bad_ans / "answers/cruxeval_i.jsonl").write_text("\n".join("not-json" for _ in range(800)) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                pf_mod.recompute_code_trace_score(code_bad_ans)

            shutil.rmtree(code_pct / "answers")
            with self.assertRaisesRegex(ValueError, "missing answers"):
                pf_mod.recompute_code_trace_score(code_pct)

            # 5. Tampered summary score vs trajectories rejected.
            jb_tampered = dict(jb)
            jb_tampered["domain_scores"] = dict(jb["domain_scores"], math=0.99)
            jb_tampered["primary_score"] = (0.99 + code_expected + tool_expected) / 3.0
            tampered_path = run / "references/operator_baselines/joint_base_tampered.json"
            tampered_path.write_text(json.dumps(jb_tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with recomputed trajectory"):
                pf_mod._validate_joint_baseline(run / "references", tampered_path)

            # 6. Missing joint_base.json rejected.
            with self.assertRaisesRegex(ValueError, "missing immutable joint baseline"):
                pf_mod._validate_joint_baseline(run / "references", run / "references/operator_baselines/nonexistent.json")

            # 7. Joint materialization fails BEFORE staging anything if Code runtime/vendor is incomplete (P1-E).
            bad_code_src = root / "bad_code_assets"
            bad_code_src.mkdir()
            partial_run = root / "joint_no_partial_staging"
            partial_run.mkdir()
            with self.assertRaises(SystemExit):
                mod.materialize(
                    partial_run,
                    math_benchmark_source=math_src,
                    code_asset_source=bad_code_src,
                    tooluse_asset_source=tool_src,
                    datasets_root=ds,
                )
            self.assertFalse((partial_run / "references").exists())

    def test_joint_harbor_task_package_is_valid(self) -> None:
        task_dir = ROOT / "integrations/harbor/tasks/joint_qwen3_4b_math_code_tooluse_v2"
        self.assertTrue((task_dir / "task.toml").is_file())
        self.assertTrue((task_dir / "instruction.md").is_file())
        self.assertTrue((task_dir / "environment/README.md").is_file())
        test_sh = task_dir / "tests/test.sh"
        self.assertTrue(test_sh.is_file())
        self.assertTrue(bool(test_sh.stat().st_mode & stat.S_IXUSR))


if __name__ == "__main__":
    unittest.main()
