"""Unit tests for SmolLM3-3B-Base dual-EOS preparation and checkpoint validation."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "prepare_smollm3_eos.py"
if str(REPO / "lib") not in sys.path:
    sys.path.insert(0, str(REPO / "lib"))
import train_completion  # noqa: E402


def _seed_smollm3(model_dir: Path, *, eos_cfg=128001, eos_gen=128001, model_type: str = "smollm3") -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": ["SmolLM3ForCausalLM"] if model_type == "smollm3" else ["Qwen3ForCausalLM"],
                "eos_token_id": eos_cfg,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (model_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": eos_gen}, indent=2) + "\n",
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|end_of_text|>",
                "added_tokens_decoder": {
                    "128001": {"content": "<|end_of_text|>", "special": True},
                    "128012": {"content": "<|im_end|>", "special": True},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 128001, "content": "<|end_of_text|>", "special": True},
                    {"id": 128012, "content": "<|im_end|>", "special": True},
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_minimal_safetensors(path: Path) -> None:
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00")


class PrepareSmolLM3EosTest(unittest.TestCase):
    def test_prepare_check_idempotent_and_preserves_tokenizer_and_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "SmolLM3-3B-Base"
            _seed_smollm3(model_dir)
            weights = model_dir / "model.safetensors"
            weights.write_bytes(b"fake-weight-bytes")
            tok_before = (model_dir / "tokenizer.json").read_bytes()
            tcfg_before = (model_dir / "tokenizer_config.json").read_bytes()

            # Upstream scalar 128001 fails --check
            chk_fail = subprocess.run(
                [sys.executable, str(TOOL), "--model-dir", str(model_dir), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(chk_fail.returncode, 1)

            # Prepare sets [128001, 128012] and writes receipt
            prep = subprocess.run(
                [sys.executable, str(TOOL), "--model-dir", str(model_dir), "--source-revision", "rev123"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(prep.returncode, 0, prep.stderr)
            self.assertEqual(json.loads((model_dir / "config.json").read_text())["eos_token_id"], [128001, 128012])
            self.assertEqual(
                json.loads((model_dir / "generation_config.json").read_text())["eos_token_id"], [128001, 128012]
            )
            self.assertEqual(weights.read_bytes(), b"fake-weight-bytes")
            self.assertEqual((model_dir / "tokenizer.json").read_bytes(), tok_before)
            self.assertEqual((model_dir / "tokenizer_config.json").read_bytes(), tcfg_before)

            receipt = json.loads((model_dir / ".posttrain_smollm3_eos_receipt.json").read_text())
            self.assertEqual(receipt["source_revision"], "rev123")
            self.assertEqual(receipt["expected_eos_token_id"], [128001, 128012])
            self.assertTrue(receipt["modified"])

            # --check passes and second prepare is idempotent
            chk_ok = subprocess.run(
                [sys.executable, str(TOOL), "--model-dir", str(model_dir), "--check"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(chk_ok.returncode, 0, chk_ok.stdout + chk_ok.stderr)
            prep2 = subprocess.run(
                [sys.executable, str(TOOL), "--model-dir", str(model_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(prep2.returncode, 0, prep2.stderr)

    def test_refuses_non_smollm3_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "Qwen3-4B-Base"
            _seed_smollm3(other, model_type="qwen3")
            proc = subprocess.run(
                [sys.executable, str(TOOL), "--model-dir", str(other)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("refused", proc.stderr.lower())

    def test_refuses_symlink_config_to_protect_shared_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared_config.json"
            model_dir = root / "SmolLM3-3B-Base"
            _seed_smollm3(model_dir, eos_cfg=128001, eos_gen=128001)
            shared.write_bytes((model_dir / "config.json").read_bytes())
            (model_dir / "config.json").unlink()
            (model_dir / "config.json").symlink_to(shared)
            proc = subprocess.run(
                [sys.executable, str(TOOL), "--model-dir", str(model_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("symlink", proc.stderr.lower())
            # Shared cache target must remain untouched.
            self.assertEqual(json.loads(shared.read_text(encoding="utf-8"))["eos_token_id"], 128001)

    def test_train_completion_and_submission_enforce_dual_eos_smollm3(self) -> None:
        import validate_submission

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            _seed_smollm3(ckpt, eos_cfg=128001, eos_gen=128001)
            (ckpt / "trainer_state.json").write_text(
                json.dumps({"global_step": 10, "max_steps": 10, "epoch": 1.0, "num_train_epochs": 1.0}),
                encoding="utf-8",
            )
            (ckpt / "train_results.json").write_text(
                json.dumps({"train_runtime": 12.0, "train_loss": 0.5}),
                encoding="utf-8",
            )
            _write_minimal_safetensors(ckpt / "model.safetensors")

            # Scalar 128001, scalar 128012, and single-element lists must ALL be rejected.
            for bad_eos in (128001, 128012, [128001], [128012]):
                with self.subTest(bad_eos=bad_eos):
                    _seed_smollm3(ckpt, eos_cfg=bad_eos, eos_gen=bad_eos)
                    with self.assertRaisesRegex(train_completion.ValidationError, "128001.*128012"):
                        train_completion.validate_model_directory(ckpt, ckpt)
                    chk_cli = subprocess.run(
                        [sys.executable, str(REPO / "lib/train_completion.py"), "--check-eos-only", "--checkpoint-root", str(ckpt)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(chk_cli.returncode, 0)
                    with self.assertRaises(SystemExit):
                        validate_submission.verify_no_untrusted_checkpoint_code(ckpt)

            # Missing generation_config.json and non-object generation_config.json must ALSO be rejected.
            _seed_smollm3(ckpt, eos_cfg=[128001, 128012], eos_gen=[128001, 128012])
            (ckpt / "generation_config.json").unlink()
            with self.assertRaisesRegex(train_completion.ValidationError, "missing required generation_config.json"):
                train_completion.validate_model_directory(ckpt, ckpt)
            with self.assertRaises(SystemExit):
                validate_submission.verify_no_untrusted_checkpoint_code(ckpt)

            (ckpt / "generation_config.json").write_text("[]\n", encoding="utf-8")
            with self.assertRaises(train_completion.ValidationError):
                train_completion.validate_model_directory(ckpt, ckpt)
            with self.assertRaises(SystemExit):
                validate_submission.verify_no_untrusted_checkpoint_code(ckpt)

            # Canonical dual EOS [128001, 128012] via prepare_smollm3_eos.py passes everywhere.
            _seed_smollm3(ckpt, eos_cfg=128001, eos_gen=128001)
            subprocess.run([sys.executable, str(TOOL), "--model-dir", str(ckpt)], check=True, capture_output=True)
            info = train_completion.validate_model_directory(ckpt, ckpt)
            self.assertEqual(info["global_step"], 10)
            chk_ok = subprocess.run(
                [sys.executable, str(REPO / "lib/train_completion.py"), "--check-eos-only", "--checkpoint-root", str(ckpt)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk_ok.returncode, 0, chk_ok.stdout + chk_ok.stderr)
            validate_submission.verify_no_untrusted_checkpoint_code(ckpt)


if __name__ == "__main__":
    unittest.main()
