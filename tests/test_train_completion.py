#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "train_completion", ROOT / "lib/train_completion.py"
)
train_completion = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(train_completion)


class TrainCompletionTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="postsave-recovery-")
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "checkpoints/train_run_0001"
        self.model = self.checkpoint / "model"
        self.model.mkdir(parents=True)
        self.provenance = self.root / "provenance/train_runs/train_run_0001"
        self.provenance.mkdir(parents=True)
        self.stderr = self.provenance / "stderr.log"
        self.stderr.write_text(
            "Training completed.\n"
            "Model weights saved in /checkpoint/model/model.safetensors\n"
            "torch.distributed.elastic ChildFailedError\n"
            "traceback : Signal 7 (SIGBUS) received by PID 42\n",
            encoding="utf-8",
        )
        self.write_json(self.model / "config.json", {"model_type": "fixture"})
        self.write_json(self.model / "tokenizer_config.json", {"eos_token": "</s>"})
        self.write_json(
            self.model / "trainer_state.json",
            {
                "global_step": 8,
                "max_steps": 8,
                "epoch": 2.0,
                "num_train_epochs": 2,
            },
        )
        self.write_json(
            self.model / "train_results.json",
            {"train_runtime": 10.0, "train_loss": 0.25},
        )
        self.write_safetensors(self.model / "model.safetensors")
        self.manifest = self.provenance / "checkpoint_manifest.json"
        self.refresh_manifest()

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_json(path: Path, value: dict) -> None:
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")

    @staticmethod
    def write_safetensors(path: Path) -> None:
        header = json.dumps(
            {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
            separators=(",", ":"),
        ).encode("utf-8")
        header += b" " * ((8 - len(header) % 8) % 8)
        path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))

    def refresh_manifest(self) -> None:
        files = []
        for path in sorted(self.checkpoint.rglob("*")):
            if not path.is_file():
                continue
            payload = path.read_bytes()
            files.append(
                {
                    "path": path.relative_to(self.checkpoint).as_posix(),
                    "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        self.write_json(
            self.manifest,
            {
                "schema_version": 1,
                "valid": True,
                "root": str(self.checkpoint),
                "files": files,
            },
        )

    def validate(self) -> dict:
        output = self.provenance / "postsave_recovery.json"
        return train_completion.validate_and_record(
            self.stderr,
            self.checkpoint,
            self.manifest,
            1,
            output,
        )

    def test_valid_completed_postsave_sigbus_is_recorded(self):
        record = self.validate()
        self.assertEqual(record["status"], "validated_postsave_sigbus")
        self.assertEqual(record["checkpoint_subpath"], "model")
        self.assertEqual(record["global_step"], 8)
        self.assertEqual(record["safetensors"][0]["tensor_count"], 1)

    def test_sigbus_before_model_save_is_rejected(self):
        self.stderr.write_text(
            "Training completed.\n"
            "traceback : Signal 7 (SIGBUS) received by PID 42\n"
            "Model weights saved in /checkpoint/model/model.safetensors\n"
            "torch.distributed.elastic ChildFailedError\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            train_completion.ValidationError, "strictly after completed model save"
        ):
            self.validate()

    def test_incomplete_training_state_is_rejected(self):
        self.write_json(
            self.model / "trainer_state.json",
            {
                "global_step": 7,
                "max_steps": 8,
                "epoch": 1.75,
                "num_train_epochs": 2,
            },
        )
        self.refresh_manifest()
        with self.assertRaisesRegex(
            train_completion.ValidationError, "exactly one complete model directory"
        ):
            self.validate()

    def test_truncated_safetensors_is_rejected(self):
        weights = self.model / "model.safetensors"
        weights.write_bytes(weights.read_bytes()[:-1])
        self.refresh_manifest()
        with self.assertRaisesRegex(
            train_completion.ValidationError, "payload size does not match"
        ):
            self.validate()


if __name__ == "__main__":
    unittest.main()
