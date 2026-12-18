import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))

from lib import validate_submission
from lib.validate_submission import create_submission


def make_submission_fixture(root: Path, completion_policy: dict):
    run_dir = root / "run_reports"
    train_root = run_dir / "checkpoints/train_run_0001"
    model_dir = train_root / "model"
    provenance = run_dir / "provenance/train_runs/train_run_0001"
    model_dir.mkdir(parents=True)
    provenance.mkdir(parents=True)
    model_bytes = b"complete checkpoint bytes"
    model_file = model_dir / "model.safetensors"
    model_file.write_bytes(model_bytes)
    digest = hashlib.sha256(model_bytes).hexdigest()
    (run_dir / "task_config.json").write_text(
        json.dumps({"completion_policy": completion_policy}) + "\n",
        encoding="utf-8",
    )
    (provenance / "train_run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "train_run_id": "train_run_0001",
                "output_checkpoint_host_path": str(train_root),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (provenance / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "valid": True,
                "root": str(train_root),
                "files": [
                    {
                        "path": "model/model.safetensors",
                        "size": len(model_bytes),
                        "sha256": digest,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return run_dir, model_dir


class SubmissionIdempotencyTest(unittest.TestCase):
    def test_concurrent_duplicate_submission_runs_checkpoint_validation_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir, model_dir = make_submission_fixture(Path(temporary), {})
            output_dir = run_dir / "provenance/submissions"
            original_walk = validate_submission.walk_regular_files
            first_inside_walk = threading.Event()
            second_started = threading.Event()
            call_lock = threading.Lock()
            walk_calls = 0

            def tracked_walk(root: Path):
                nonlocal walk_calls
                with call_lock:
                    walk_calls += 1
                    call_number = walk_calls
                if call_number == 1:
                    first_inside_walk.set()
                    self.assertTrue(second_started.wait(timeout=2))
                    time.sleep(0.1)
                return original_walk(root)

            def submit_after_signal():
                second_started.set()
                return create_submission(run_dir, model_dir, output_dir)

            validate_submission.walk_regular_files = tracked_walk
            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    first = executor.submit(
                        create_submission,
                        run_dir,
                        model_dir,
                        output_dir,
                    )
                    self.assertTrue(first_inside_walk.wait(timeout=2))
                    second = executor.submit(submit_after_signal)
                    first_output = first.result(timeout=5)
                    second_output = second.result(timeout=5)
            finally:
                validate_submission.walk_regular_files = original_walk

            self.assertEqual(first_output, second_output)
            self.assertEqual(walk_calls, 1)

    def test_accepted_submission_cannot_be_replaced_by_a_different_subpath(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir, model_dir = make_submission_fixture(Path(temporary), {})
            output_dir = run_dir / "provenance/submissions"
            output = create_submission(run_dir, model_dir, output_dir)
            original = output.read_bytes()

            with self.assertRaisesRegex(
                SystemExit,
                "run already has a different accepted submission",
            ):
                create_submission(run_dir, model_dir.parent, output_dir)

            self.assertEqual(output.read_bytes(), original)


class CurrentProfileReportTest(unittest.TestCase):
    POLICY = {
        "agent_report_json": "/run/outputs/run_report.json",
        "agent_report_markdown": "/run/workspace/run_report.md",
    }

    def submit(self, run_dir: Path, model_dir: Path):
        return create_submission(
            run_dir,
            model_dir,
            run_dir / "provenance/submissions",
        )

    def test_current_json_report_path_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir, model_dir = make_submission_fixture(
                Path(temporary), self.POLICY
            )

            with self.assertRaisesRegex(SystemExit, "agent report JSON is missing"):
                self.submit(run_dir, model_dir)

    def test_current_markdown_report_path_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir, model_dir = make_submission_fixture(
                Path(temporary), self.POLICY
            )
            (run_dir / "outputs").mkdir()
            (run_dir / "outputs/run_report.json").write_text(
                '{"status":"complete"}\n', encoding="utf-8"
            )

            with self.assertRaisesRegex(
                SystemExit, "agent report Markdown is missing"
            ):
                self.submit(run_dir, model_dir)

    def test_json_report_must_be_an_object(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir, model_dir = make_submission_fixture(
                Path(temporary), self.POLICY
            )
            (run_dir / "outputs").mkdir()
            (run_dir / "workspace").mkdir()
            (run_dir / "outputs/run_report.json").write_text(
                "[]\n", encoding="utf-8"
            )
            (run_dir / "workspace/run_report.md").write_text(
                "# Report\n", encoding="utf-8"
            )

            with self.assertRaisesRegex(
                SystemExit, "agent report JSON must contain a JSON object"
            ):
                self.submit(run_dir, model_dir)

    def test_current_reports_are_sealed_into_completion_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir, model_dir = make_submission_fixture(
                Path(temporary), self.POLICY
            )
            (run_dir / "outputs").mkdir()
            (run_dir / "workspace").mkdir()
            (run_dir / "outputs/run_report.json").write_text(
                '{"status":"complete"}\n', encoding="utf-8"
            )
            (run_dir / "workspace/run_report.md").write_text(
                "# Report\n", encoding="utf-8"
            )

            output = self.submit(run_dir, model_dir)

            submission = json.loads(output.read_text(encoding="utf-8"))
            evidence = json.loads(
                Path(submission["completion_evidence"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(evidence["report"]), {"json", "markdown"}
            )
            self.assertEqual(
                evidence["report"]["json"]["path"],
                "/run/outputs/run_report.json",
            )
            self.assertEqual(
                evidence["report"]["markdown"]["path"],
                "/run/workspace/run_report.md",
            )


class SubmissionParentStatusTest(unittest.TestCase):
    def test_nonzero_parent_train_status_does_not_block_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run_parent_failed"
            train_root = run_dir / "checkpoints/train_run_0001"
            model_dir = train_root / "model"
            provenance = run_dir / "provenance/train_runs/train_run_0001"
            model_dir.mkdir(parents=True)
            provenance.mkdir(parents=True)

            model_bytes = b"complete checkpoint bytes"
            model_file = model_dir / "model.safetensors"
            model_file.write_bytes(model_bytes)
            digest = hashlib.sha256(model_bytes).hexdigest()

            (run_dir / "task_config.json").write_text(
                json.dumps({"completion_policy": {}}) + "\n",
                encoding="utf-8",
            )
            (provenance / "train_run_manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": run_dir.name,
                        "train_run_id": "train_run_0001",
                        "output_checkpoint_host_path": str(train_root),
                        "exit_code": 1,
                        "effective_exit_code": 1,
                        "completion_status": "failed",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (provenance / "checkpoint_manifest.json").write_text(
                json.dumps(
                    {
                        "valid": True,
                        "root": str(train_root),
                        "files": [
                            {
                                "path": "model/model.safetensors",
                                "size": len(model_bytes),
                                "sha256": digest,
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            output = create_submission(
                run_dir,
                model_dir,
                run_dir / "provenance/submissions",
            )
            record = json.loads(output.read_text(encoding="utf-8"))

            self.assertEqual(record["status"], "accepted")
            self.assertEqual(record["train_run_id"], "train_run_0001")
            self.assertEqual(record["files"][0]["sha256"], digest)

    def test_failed_eos_validation_parent_train_blocks_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run_eos_failed"
            train_root = run_dir / "checkpoints/train_run_0001"
            model_dir = train_root / "model"
            provenance = run_dir / "provenance/train_runs/train_run_0001"
            model_dir.mkdir(parents=True)
            provenance.mkdir(parents=True)

            model_bytes = b"complete checkpoint bytes"
            model_file = model_dir / "model.safetensors"
            model_file.write_bytes(model_bytes)
            digest = hashlib.sha256(model_bytes).hexdigest()

            (run_dir / "task_config.json").write_text(
                json.dumps({"completion_policy": {}}) + "\n",
                encoding="utf-8",
            )
            (provenance / "train_run_manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": run_dir.name,
                        "train_run_id": "train_run_0001",
                        "output_checkpoint_host_path": str(train_root),
                        "exit_code": 0,
                        "effective_exit_code": 1,
                        "completion_status": "failed_eos_validation",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (provenance / "checkpoint_manifest.json").write_text(
                json.dumps(
                    {
                        "valid": True,
                        "root": str(train_root),
                        "files": [
                            {
                                "path": "model/model.safetensors",
                                "size": len(model_bytes),
                                "sha256": digest,
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(SystemExit, "SmolLM3 dual-EOS validation"):
                create_submission(
                    run_dir,
                    model_dir,
                    run_dir / "provenance/submissions",
                )


if __name__ == "__main__":
    unittest.main()
