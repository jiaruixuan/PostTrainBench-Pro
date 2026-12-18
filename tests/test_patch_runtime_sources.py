"""Behavioral tests for LLaMA-Factory runtime source patching and EOS preservation."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
PATCHER = HARNESS / "lib" / "patch_runtime_sources.py"
if str(HARNESS / "lib") not in sys.path:
    sys.path.insert(0, str(HARNESS / "lib"))
import patch_runtime_sources  # noqa: E402


def _exec_patched_export(source: str, *, config_eos, gen_eos, tok_eos, model_type: str, im_end_id: int | None = None):
    model = types.SimpleNamespace(
        config=types.SimpleNamespace(eos_token_id=config_eos, model_type=model_type),
        generation_config=types.SimpleNamespace(eos_token_id=gen_eos),
    )

    class _FakeTokenizer:
        eos_token_id = tok_eos

        def convert_tokens_to_ids(self, tok: str):
            if tok == "<|im_end|>" and im_end_id is not None:
                return im_end_id
            return None

    namespace = {
        "tokenizer": _FakeTokenizer(),
        "model_args": None,
        "finetuning_args": None,
        "load_model": lambda *_args: model,
    }
    exec(compile(source, "<patched-tuner>", "exec"), namespace)
    namespace["export_model"]()
    return model.config.eos_token_id, model.generation_config.eos_token_id


class RuntimeSourcePatchTest(unittest.TestCase):
    def _seed_tuner(self, root: Path, body: str) -> Path:
        tuner = root / "src" / "llamafactory" / "train" / "tuner.py"
        tuner.parent.mkdir(parents=True, exist_ok=True)
        tuner.write_text(body, encoding="utf-8")
        return tuner

    def test_patch_preserves_smollm3_list_eos_and_scalar_models_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tuner = self._seed_tuner(root, "def export_model():\n" + patch_runtime_sources.ANCHOR)
            cmd = [sys.executable, str(PATCHER), "--llamafactory-root", str(root)]
            res1 = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
            self.assertIn("patched:", res1.stdout)
            first = tuner.read_text(encoding="utf-8")

            res2 = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
            self.assertIn("unchanged:", res2.stdout)
            self.assertEqual(first, tuner.read_text(encoding="utf-8"))

            # 1. Prepared SmolLM3 list EOS [128001, 128012] is preserved (never clobbered to scalar 128001).
            cfg_eos, gen_eos = _exec_patched_export(
                first,
                config_eos=[128001, 128012],
                gen_eos=[128001, 128012],
                tok_eos=128001,
                model_type="smollm3",
                im_end_id=128012,
            )
            self.assertEqual(cfg_eos, [128001, 128012])
            self.assertEqual(gen_eos, [128001, 128012])

            # 2. Unprepared scalar SmolLM3 upgrades to [128001, 128012] when tokenizer has <|im_end|>.
            cfg_eos, gen_eos = _exec_patched_export(
                first,
                config_eos=128001,
                gen_eos=128001,
                tok_eos=128001,
                model_type="smollm3",
                im_end_id=128012,
            )
            self.assertEqual(cfg_eos, [128001, 128012])
            self.assertEqual(gen_eos, [128001, 128012])

            # 2b. Single-element list [128001] on SmolLM3 MUST also upgrade to [128001, 128012].
            cfg_eos, gen_eos = _exec_patched_export(
                first,
                config_eos=[128001],
                gen_eos=[128001],
                tok_eos=128001,
                model_type="smollm3",
                im_end_id=128012,
            )
            self.assertEqual(cfg_eos, [128001, 128012])
            self.assertEqual(gen_eos, [128001, 128012])

            # 3. Unrelated scalar models (Qwen / Granite) keep scalar tokenizer EOS.
            cfg_eos, gen_eos = _exec_patched_export(
                first,
                config_eos=151643,
                gen_eos=151643,
                tok_eos=151645,
                model_type="qwen3",
            )
            self.assertEqual(cfg_eos, 151645)
            self.assertEqual(gen_eos, 151645)

            # 4. Generic model with list-valued EOS merges tokenizer EOS without duplicates.
            cfg_eos, gen_eos = _exec_patched_export(
                first,
                config_eos=[10, 20],
                gen_eos=[10, 20],
                tok_eos=30,
                model_type="llama",
            )
            self.assertEqual(cfg_eos, [10, 20, 30])
            self.assertEqual(gen_eos, [10, 20, 30])

    def test_migrates_legacy_v1_patched_exporter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tuner = self._seed_tuner(root, "def export_model():\n" + patch_runtime_sources.LEGACY_PATCH)
            status = patch_runtime_sources.patch_llamafactory(root)
            self.assertTrue(status.startswith("migrated:"), status)
            migrated = tuner.read_text(encoding="utf-8")
            self.assertIn(patch_runtime_sources.MARKER, migrated)
            self.assertNotIn(patch_runtime_sources.LEGACY_MARKER, migrated)
            cfg_eos, gen_eos = _exec_patched_export(
                migrated,
                config_eos=[128001, 128012],
                gen_eos=[128001, 128012],
                tok_eos=128001,
                model_type="smollm3",
                im_end_id=128012,
            )
            self.assertEqual(cfg_eos, [128001, 128012])
            self.assertEqual(gen_eos, [128001, 128012])


if __name__ == "__main__":
    unittest.main()
