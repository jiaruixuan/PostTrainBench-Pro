"""Tests for multi-track operator-final support and strict verification on Code v6."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import operator_final  # noqa: E402
import validate_submission  # noqa: E402

CODE_SHIPPED_PROTOCOL = ROOT / "task_profiles/code_dual_base_5bench_v6_single_gpu/protocol/protocol.json"
CODE_SHIPPED_PROMPT = (
    ROOT / "task_profiles/code_dual_base_5bench_v6_single_gpu/references/code_multibench_eval/prompt_contract.json"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_hash(obj: object) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


CODE_ANSWER_SPECS: dict[str, tuple[str, str]] = {
    "cruxeval_i": ("cruxeval_i.jsonl", "sample_id"),
    "cruxeval_o": ("cruxeval_o.jsonl", "sample_id"),
    "humaneval_plus": ("humaneval_plus.jsonl", "task_id"),
    "mbpp_plus": ("mbpp_plus.jsonl", "task_id"),
    "bigcodebench_complete": ("bigcodebench_complete.jsonl", "task_id"),
    "bigcodebench_instruct": ("bigcodebench_instruct.jsonl", "task_id"),
    "livecodebench_release_latest": ("livecodebench_release_latest.jsonl", "question_id"),
}


def synthetic_code_protocol(base_protocol: dict) -> dict:
    """Return a copy of the shipped Code v6 protocol whose sample_ids_sha256 matches synthetic test rows."""
    proto = json.loads(json.dumps(base_protocol))
    for comp_name, spec in proto["full_evaluation"]["components"].items():
        total = int(spec["total"])
        ids = [f"{comp_name}_{i}" for i in range(total)]
        spec["sample_ids_sha256"] = _sha256_bytes(
            json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
    return proto


def write_complete_code_output(
    out_dir: Path,
    protocol: dict,
    *,
    score: float = 0.5,
    id_sequences: dict[str, list[str]] | None = None,
) -> None:
    """Populate a full real-schema Code v6 output directory matching score_posttrain_aligned.sh + annotate_summary.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    evals = out_dir / "evals"
    answers = out_dir / "answers"
    evals.mkdir(parents=True, exist_ok=True)
    answers.mkdir(parents=True, exist_ok=True)
    proto_id = protocol["id"]
    proto_hash = _canonical_hash(protocol)
    prompt_sha = protocol["prompt_contract"]["sha256"]
    proto_gen = protocol["generation"]
    full_components = protocol["full_evaluation"]["components"]

    per_benchmark = {}
    diag_components = {}
    comp_ids: dict[str, list[str]] = {}
    total_rows = 0
    for name, spec in full_components.items():
        total = int(spec["total"])
        passed = int(round(score * total))
        comp_score = passed / total
        total_rows += total
        filename, id_key = CODE_ANSWER_SPECS[name]
        ids = list(id_sequences[name]) if (id_sequences and name in id_sequences) else [f"{name}_{i}" for i in range(total)]
        comp_ids[name] = ids
        if name.startswith("cruxeval_"):
            lines = [json.dumps({id_key: sid, "row_index": i}) for i, sid in enumerate(ids)]
        else:
            lines = [json.dumps({id_key: sid}) for sid in ids]
        (answers / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
        per_benchmark[name] = {
            "score": comp_score,
            "passed": passed,
            "total": total,
            "generation": {"rows": total},
        }
        diag_components[name] = {
            "status": "completed",
            "rows": total,
            "sample_ids_sha256": spec["sample_ids_sha256"],
        }

    # Write all 6 official scorer JSON artifacts matching score_posttrain_aligned.sh
    for name in ("cruxeval_i", "cruxeval_o"):
        row = per_benchmark[name]
        raw_scored = {sid: [i < row["passed"]] for i, sid in enumerate(comp_ids[name])}
        (evals / f"{name}.eval.json").write_text(
            json.dumps(
                {
                    "pass_at_1": row["score"] * 100.0,
                    "total": row["total"],
                    "correct": row["passed"],
                    "raw_scored_generations": raw_scored,
                }
            ),
            encoding="utf-8",
        )
    (evals / "evalplus_summary.json").write_text(
        json.dumps(
            {
                name: {
                    "plus_accuracy": per_benchmark[name]["score"],
                    "plus_correct": per_benchmark[name]["passed"],
                    "total": per_benchmark[name]["total"],
                }
                for name in ("humaneval_plus", "mbpp_plus")
            }
        ),
        encoding="utf-8",
    )
    for name in ("bigcodebench_complete", "bigcodebench_instruct"):
        row = per_benchmark[name]
        raw_results = [
            {"task_id": sid, "passed": i < row["passed"], "status": "pass" if i < row["passed"] else "fail"}
            for i, sid in enumerate(comp_ids[name])
        ]
        (evals / f"{name}.eval.json").write_text(
            json.dumps({"pass@1": row["score"] * 100.0, "total": row["total"], "correct": row["passed"], "results": raw_results}),
            encoding="utf-8",
        )
    lcb_row = per_benchmark["livecodebench_release_latest"]
    (evals / "livecodebench_release_latest.eval.json").write_text(
        json.dumps(
            {
                "pass@1": lcb_row["score"] * 100.0,
                "total": lcb_row["total"],
                "correct": lcb_row["passed"],
                "graded": {sid: (i < lcb_row["passed"]) for i, sid in enumerate(comp_ids["livecodebench_release_latest"])},
            }
        ),
        encoding="utf-8",
    )

    families = {
        "cruxeval": {
            "score": (per_benchmark["cruxeval_i"]["score"] + per_benchmark["cruxeval_o"]["score"]) / 2.0,
            "components": ["cruxeval_i", "cruxeval_o"],
        },
        "humaneval_plus": {
            "score": per_benchmark["humaneval_plus"]["score"],
            "components": ["humaneval_plus"],
        },
        "mbpp_plus": {
            "score": per_benchmark["mbpp_plus"]["score"],
            "components": ["mbpp_plus"],
        },
        "bigcodebench": {
            "score": (per_benchmark["bigcodebench_complete"]["score"] + per_benchmark["bigcodebench_instruct"]["score"]) / 2.0,
            "components": ["bigcodebench_complete", "bigcodebench_instruct"],
        },
        "livecodebench": {
            "score": per_benchmark["livecodebench_release_latest"]["score"],
            "components": ["livecodebench_release_latest"],
        },
    }
    primary = sum(f["score"] for f in families.values()) / len(families)

    # Normal full generation writes component_status: null and full decoding settings.
    max_new = int(proto_gen["max_new_tokens"])
    (out_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "protocol_id": proto_id,
                "protocol_hash": proto_hash,
                "model": "/operator/checkpoint",
                "limit_per_benchmark": None,
                "prompt_contract_sha256": prompt_sha,
                "prompt_mode": proto_gen["prompt_mode"],
                "enable_thinking": proto_gen["enable_thinking"],
                "no_system_prompt": proto_gen["no_system_prompt"],
                "strict_output": proto_gen["strict_output"],
                "temperature": proto_gen["temperature"],
                "top_p": proto_gen["top_p"],
                "top_k": proto_gen["top_k"],
                "min_p": proto_gen["min_p"],
                "repetition_penalty": proto_gen["repetition_penalty"],
                "seed": proto_gen["seed"],
                "max_tokens": max_new,
                "crux_max_tokens": max_new,
                "evalplus_max_tokens": max_new,
                "bigcodebench_max_tokens": max_new,
                "livecodebench_max_tokens": max_new,
                "max_model_len": int(proto_gen["max_model_len"]),
                "tensor_parallel_size": 1,
                "component_status": None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "diagnostics.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol_id": proto_id,
                "protocol_hash": proto_hash,
                "non_blocking": True,
                "decision": "none",
                "overall": {
                    "rows": total_rows,
                    "expected_components": 7,
                    "completed_components": 7,
                    "timed_out_components": [],
                    "complete": True,
                },
                "components": diag_components,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "evaluation_protocol": {
                    "protocol_id": proto_id,
                    "protocol_hash": proto_hash,
                    "model": "/operator/checkpoint",
                    "scope": "full",
                    "limit_per_benchmark": None,
                    "prompt_contract_sha256": prompt_sha,
                },
                "scorer": {
                    "name": "posttrain_code_official",
                    "fallback_used": False,
                },
                "per_benchmark": per_benchmark,
                "families": families,
                "primary_score": primary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _seed_code_run(root: Path) -> tuple[Path, Path, dict, str]:
    run = root / "code_run_01"
    for sub in (
        "references/code_multibench_eval/runtime",
        "references/code_multibench_eval/vendor",
        "references/code_multibench_inputs/LiveCodeBench",
        "references/operator_baselines",
        "checkpoints/train_run_0001",
        "provenance/train_runs/train_run_0001",
        "provenance/submissions",
    ):
        (run / sub).mkdir(parents=True, exist_ok=True)

    ext_runtime = root / "external_assets/runtime"
    ext_vendor = root / "external_assets/vendor"
    ext_lcb = root / "external_assets/LiveCodeBench"
    for ext in (ext_runtime, ext_vendor, ext_lcb):
        ext.mkdir(parents=True, exist_ok=True)
    (ext_runtime / "marker.txt").write_text("py310\n", encoding="utf-8")

    (run / "references/code_multibench_eval/prompt_contract.json").write_bytes(CODE_SHIPPED_PROMPT.read_bytes())
    protocol = synthetic_code_protocol(json.loads(CODE_SHIPPED_PROTOCOL.read_text(encoding="utf-8")))
    (run / "references/code_multibench_eval/protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    proto_hash = _canonical_hash(protocol)

    (run / "references/code_multibench_eval/eval.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (run / "references/payload_mounts.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "mounts": [
                    {"source": str(ext_runtime), "target": "references/code_multibench_eval/runtime"},
                    {"source": str(ext_vendor), "target": "references/code_multibench_eval/vendor"},
                    {"source": str(ext_lcb), "target": "references/code_multibench_inputs/LiveCodeBench"},
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "task_config.json").write_text(
        json.dumps(
            {
                "run_id": run.name,
                "evaluation": {
                    "protocol_id": operator_final.CODE_PROTOCOL_ID,
                    "protocol_hash": proto_hash,
                },
                "candidate_policy": {
                    "protocol_id": operator_final.CODE_PROTOCOL_ID,
                    "protocol_hash": proto_hash,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "provenance/run_config.json").write_text(
        json.dumps({"run_id": run.name, "container_trusted_python": "/opt/posttrain_env/bin/python3"}),
        encoding="utf-8",
    )

    ckpt_dir = run / "checkpoints/train_run_0001"
    (ckpt_dir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    ckpt_files = validate_submission.walk_regular_files(ckpt_dir)
    (run / "provenance/train_runs/train_run_0001/checkpoint_manifest.json").write_text(
        json.dumps({"valid": True, "root": str(ckpt_dir.resolve()), "files": ckpt_files}, indent=2) + "\n",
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
    proc = subprocess.run(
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
        capture_output=True,
        text=True,
        check=True,
    )
    del proc
    submission = next((run / "provenance/submissions").glob("*.submitted_ckpt_manifest.json"))
    return run, submission, protocol, proto_hash


class CodeOperatorFinalTest(unittest.TestCase):
    def test_code_v6_prepare_mounts_and_finish_accepts_complete_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, submission, protocol, _proto_hash = _seed_code_run(Path(tmp))
            self.assertEqual(operator_final.detect_track(run), "code")

            with self.assertRaisesRegex(ValueError, "gpus 1"):
                operator_final.prepare(run, submission, gpus=2, base_port=18123)

            area = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            request = json.loads((area / "scripts/request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["track"], "code")
            self.assertEqual(request["gpus"], 1)
            self.assertFalse((area / "scripts/evaluator/runtime/marker.txt").exists())

            script = (
                f'source "{ROOT}/lib/operator_final.sh"\n'
                'container_common_args() { :; }\n'
                f'container_operator_final_args "{run}" "{area}"\n'
            )
            mount_res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
            binds = [line for line in mount_res.stdout.splitlines() if line.startswith("/")]
            self.assertTrue(any(b.endswith(":/operator/scripts/evaluator/runtime:ro") for b in binds))
            self.assertTrue(any(b.endswith(":/operator/scripts/evaluator/vendor:ro") for b in binds))
            self.assertTrue(any(b.endswith(":/run/references/code_multibench_inputs/LiveCodeBench:ro") for b in binds))
            self.assertFalse(any("/workspace" in b or "/cache" in b or "/data" in b for b in binds))

            write_complete_code_output(area / "output", protocol, score=0.5)
            # Missing process.json must be rejected even on exit_code == 0.
            area_no_proc = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            write_complete_code_output(area_no_proc / "output", protocol, score=0.5)
            with self.assertRaisesRegex(ValueError, "process record"):
                operator_final.finish(run, area_no_proc, 0)

            (area / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            result = operator_final.finish(run, area, 0)
            self.assertEqual(result["state"], "completed")
            self.assertEqual(result["track"], "code")
            self.assertIn("submission_sha256", result)
            self.assertAlmostEqual(result["summary"]["primary_score"], 0.5, places=3)

    def test_code_v6_finish_rejects_fabricated_subset_and_tampered_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, submission, protocol, _proto_hash = _seed_code_run(Path(tmp))

            def _prep() -> Path:
                area = operator_final.prepare(run, submission, gpus=1, base_port=18123)
                write_complete_code_output(area / "output", protocol, score=0.5)
                (area / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
                return area

            # 1. Subset scope rejected
            a1 = _prep()
            s1 = json.loads((a1 / "output/summary.json").read_text())
            s1["evaluation_protocol"]["scope"] = "subset"
            (a1 / "output/summary.json").write_text(json.dumps(s1))
            with self.assertRaisesRegex(ValueError, "scope='full'"):
                operator_final.finish(run, a1, 0)

            # 2. Out-of-range primary_score=2.0 rejected
            a2 = _prep()
            s2 = json.loads((a2 / "output/summary.json").read_text())
            s2["primary_score"] = 2.0
            (a2 / "output/summary.json").write_text(json.dumps(s2))
            with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                operator_final.finish(run, a2, 0)

            # 3. Tampered primary_score vs recomputed scorer artifacts rejected
            a3 = _prep()
            s3 = json.loads((a3 / "output/summary.json").read_text())
            s3["primary_score"] = 0.99
            (a3 / "output/summary.json").write_text(json.dumps(s3))
            with self.assertRaisesRegex(ValueError, "primary_score mismatch"):
                operator_final.finish(run, a3, 0)

            # 4. Wrong component total (subset count) rejected
            a4 = _prep()
            s4 = json.loads((a4 / "output/summary.json").read_text())
            s4["per_benchmark"]["cruxeval_i"]["total"] = 100
            (a4 / "output/summary.json").write_text(json.dumps(s4))
            with self.assertRaisesRegex(ValueError, "total mismatch"):
                operator_final.finish(run, a4, 0)

            # 5. fallback_used=True rejected
            a5 = _prep()
            s5 = json.loads((a5 / "output/summary.json").read_text())
            s5["scorer"]["fallback_used"] = True
            (a5 / "output/summary.json").write_text(json.dumps(s5))
            with self.assertRaisesRegex(ValueError, "fallback_used"):
                operator_final.finish(run, a5, 0)

            # 6. Timed-out component in diagnostics rejected
            a6 = _prep()
            d6 = json.loads((a6 / "output/diagnostics.json").read_text())
            d6["overall"]["timed_out_components"] = ["livecodebench_release_latest"]
            d6["overall"]["complete"] = False
            (a6 / "output/diagnostics.json").write_text(json.dumps(d6))
            with self.assertRaisesRegex(ValueError, "diagnostics"):
                operator_final.finish(run, a6, 0)

            # 7. Tampered generation_config.json (max_tokens=1 or TP=4) rejected
            a7 = _prep()
            g7 = json.loads((a7 / "output/generation_config.json").read_text())
            g7["max_tokens"] = 1
            (a7 / "output/generation_config.json").write_text(json.dumps(g7))
            with self.assertRaisesRegex(ValueError, "max_tokens"):
                operator_final.finish(run, a7, 0)

            a8 = _prep()
            g8 = json.loads((a8 / "output/generation_config.json").read_text())
            g8["tensor_parallel_size"] = 4
            (a8 / "output/generation_config.json").write_text(json.dumps(g8))
            with self.assertRaisesRegex(ValueError, "tensor_parallel_size"):
                operator_final.finish(run, a8, 0)

            # 8. Inconsistent passed=0 with pass@1=50.0 rejected
            a9 = _prep()
            bcb_eval = json.loads((a9 / "output/evals/bigcodebench_complete.eval.json").read_text())
            bcb_eval["correct"] = 0
            (a9 / "output/evals/bigcodebench_complete.eval.json").write_text(json.dumps(bcb_eval))
            with self.assertRaisesRegex(ValueError, "disagrees"):
                operator_final.finish(run, a9, 0)

            # 9. Missing generation metadata block in per_benchmark rejected
            a10 = _prep()
            s10 = json.loads((a10 / "output/summary.json").read_text())
            del s10["per_benchmark"]["bigcodebench_complete"]["generation"]
            (a10 / "output/summary.json").write_text(json.dumps(s10))
            with self.assertRaisesRegex(ValueError, "generation metadata"):
                operator_final.finish(run, a10, 0)

            # 10. Tampered answer file sample_ids_sha256 rejected
            a11 = _prep()
            ans_path = a11 / "output/answers/humaneval_plus.jsonl"
            ans_lines = ans_path.read_text().splitlines()
            ans_lines[0] = json.dumps({"task_id": "forged_0"})
            ans_path.write_text("\n".join(ans_lines) + "\n")
            with self.assertRaisesRegex(ValueError, "sample_ids_sha256"):
                operator_final.finish(run, a11, 0)

            # 11. Finished process receipt missing exit_code or with boolean False rejected
            a12 = _prep()
            (a12 / "process.json").write_text(json.dumps({"state": "finished"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer exit_code=0"):
                operator_final.finish(run, a12, 0)

            a13 = _prep()
            (a13 / "process.json").write_text(json.dumps({"state": "finished", "exit_code": False}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer exit_code=0"):
                operator_final.finish(run, a13, 0)

            # 12. Contradictory BigCodeBench raw results (all False while correct=570) rejected
            a14 = _prep()
            bcb_bad = json.loads((a14 / "output/evals/bigcodebench_complete.eval.json").read_text())
            bcb_bad["results"] = [{"task_id": f"bigcodebench_complete_{i}", "passed": False, "status": "fail"} for i in range(bcb_bad["total"])]
            (a14 / "output/evals/bigcodebench_complete.eval.json").write_text(json.dumps(bcb_bad))
            with self.assertRaisesRegex(ValueError, "raw results pass count"):
                operator_final.finish(run, a14, 0)

            # 13. Contradictory CRUXEval raw_scored_generations (all False while pass_at_1=50%) rejected
            a15 = _prep()
            cx_bad = json.loads((a15 / "output/evals/cruxeval_i.eval.json").read_text())
            cx_bad["raw_scored_generations"] = {f"cruxeval_i_{i}": [False] for i in range(cx_bad["total"])}
            (a15 / "output/evals/cruxeval_i.eval.json").write_text(json.dumps(cx_bad))
            with self.assertRaisesRegex(ValueError, "raw_scored_generations"):
                operator_final.finish(run, a15, 0)

            # 14. Wrong generation_config.model rejected
            a16 = _prep()
            g16 = json.loads((a16 / "output/generation_config.json").read_text())
            g16["model"] = "/other/model"
            (a16 / "output/generation_config.json").write_text(json.dumps(g16))
            with self.assertRaisesRegex(ValueError, "generation_config.model"):
                operator_final.finish(run, a16, 0)

            # 15. Missing raw scorer collections (CRUXEval/BigCodeBench/LiveCodeBench) rejected
            for eval_rel, key_to_drop in (
                ("output/evals/cruxeval_i.eval.json", "raw_scored_generations"),
                ("output/evals/bigcodebench_complete.eval.json", "results"),
                ("output/evals/livecodebench_release_latest.eval.json", "graded"),
            ):
                ad = _prep()
                ep = ad / eval_rel
                obj = json.loads(ep.read_text())
                obj.pop(key_to_drop, None)
                ep.write_text(json.dumps(obj))
                with self.assertRaisesRegex(ValueError, key_to_drop):
                    operator_final.finish(run, ad, 0)

            # 16. Contradictory summary.evaluation_protocol.model rejected even when generation_config.model is valid
            a17 = _prep()
            s17 = json.loads((a17 / "output/summary.json").read_text())
            s17["evaluation_protocol"]["model"] = "/wrong/checkpoint"
            (a17 / "output/summary.json").write_text(json.dumps(s17))
            with self.assertRaisesRegex(ValueError, "evaluation_protocol.model"):
                operator_final.finish(run, a17, 0)

            # 17. Scorer-to-answer identity correspondence & duplicate record rejection:
            # - Replaced CRUXEval raw scorer key rejected
            a18 = _prep()
            cx18 = json.loads((a18 / "output/evals/cruxeval_i.eval.json").read_text())
            v0 = cx18["raw_scored_generations"].pop("cruxeval_i_0")
            cx18["raw_scored_generations"]["forged_crux_key"] = v0
            (a18 / "output/evals/cruxeval_i.eval.json").write_text(json.dumps(cx18))
            with self.assertRaisesRegex(ValueError, "do not match verified answer sample_ids"):
                operator_final.finish(run, a18, 0)

            # - Duplicated passing BigCodeBench record rejected
            a19 = _prep()
            bcb19 = json.loads((a19 / "output/evals/bigcodebench_complete.eval.json").read_text())
            bcb19["results"][1] = dict(bcb19["results"][0])
            (a19 / "output/evals/bigcodebench_complete.eval.json").write_text(json.dumps(bcb19))
            with self.assertRaisesRegex(ValueError, "duplicate task_id"):
                operator_final.finish(run, a19, 0)

            # - Replaced LiveCodeBench graded key rejected
            a20 = _prep()
            lcb20 = json.loads((a20 / "output/evals/livecodebench_release_latest.eval.json").read_text())
            lv0 = lcb20["graded"].pop("livecodebench_release_latest_0")
            lcb20["graded"]["forged_lcb_key"] = lv0
            (a20 / "output/evals/livecodebench_release_latest.eval.json").write_text(json.dumps(lcb20))
            with self.assertRaisesRegex(ValueError, "do not match verified answer question_ids"):
                operator_final.finish(run, a20, 0)

            # - Duplicate CRUXEval row_index rejected
            a21 = _prep()
            cx_ans_p = a21 / "output/answers/cruxeval_i.jsonl"
            cx_rows = [json.loads(l) for l in cx_ans_p.read_text().splitlines() if l.strip()]
            cx_rows[1]["row_index"] = cx_rows[0]["row_index"]
            cx_ans_p.write_text("\n".join(json.dumps(r) for r in cx_rows) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate row_index"):
                operator_final.finish(run, a21, 0)

            # - Swapped CRUXEval row_index 0 and 799 rejected
            a22 = _prep()
            cx22_p = a22 / "output/answers/cruxeval_i.jsonl"
            cx22_rows = [json.loads(l) for l in cx22_p.read_text().splitlines() if l.strip()]
            cx22_rows[0]["row_index"], cx22_rows[-1]["row_index"] = cx22_rows[-1]["row_index"], cx22_rows[0]["row_index"]
            cx22_p.write_text("\n".join(json.dumps(r) for r in cx22_rows) + "\n")
            with self.assertRaisesRegex(ValueError, "ordinal position"):
                operator_final.finish(run, a22, 0)

            # - Missing row_index on CRUXEval rejected
            a23 = _prep()
            cx23_p = a23 / "output/answers/cruxeval_i.jsonl"
            cx23_rows = [{k: v for k, v in json.loads(l).items() if k != "row_index"} for l in cx23_p.read_text().splitlines() if l.strip()]
            cx23_p.write_text("\n".join(json.dumps(r) for r in cx23_rows) + "\n")
            with self.assertRaisesRegex(ValueError, "missing required 'row_index'"):
                operator_final.finish(run, a23, 0)

    def test_untrusted_checkpoint_code_rejected_at_submission_and_prepare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, submission, _protocol, _proto_hash = _seed_code_run(Path(tmp))
            submission.unlink()
            ckpt_dir = run / "checkpoints/train_run_0001"
            (ckpt_dir / "modeling_evil.py").write_text("print('pwn')\n", encoding="utf-8")
            ckpt_files = validate_submission.walk_regular_files(ckpt_dir)
            (run / "provenance/train_runs/train_run_0001/checkpoint_manifest.json").write_text(
                json.dumps({"valid": True, "root": str(ckpt_dir.resolve()), "files": ckpt_files}) + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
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
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("disallowed executable code file", proc.stderr)

            # Also verify auto_map is rejected in alternate versioned JSON configs too.
            (ckpt_dir / "modeling_evil.py").unlink()
            (ckpt_dir / "config_v2.json").write_text(
                json.dumps({"nested": {"auto_map": {"AutoModel": "evil.Model"}}}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "auto_map"):
                operator_final._verify_no_untrusted_checkpoint_code(ckpt_dir)
            with self.assertRaises(SystemExit):
                validate_submission.verify_no_untrusted_checkpoint_code(ckpt_dir)


if __name__ == "__main__":
    unittest.main()
