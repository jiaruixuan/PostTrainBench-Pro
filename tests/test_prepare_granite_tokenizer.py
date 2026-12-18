"""Tests for tools/prepare_granite_tokenizer.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/prepare_granite_tokenizer.py"


class PrepareGraniteTokenizerTest(unittest.TestCase):
    def test_prepares_and_checks_raw_granite_tokenizer_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m = Path(tmp) / "Granite-3.3-2B-Base"
            m.mkdir()
            (m / "tokenizer.json").write_text(
                json.dumps(
                    {
                        "added_tokens": [
                            {"id": 0, "content": "<|endoftext|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
                        ],
                        "model": {"vocab": {"<|endoftext|>": 0, "hello": 1}},
                    }
                ),
                encoding="utf-8",
            )
            (m / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "bos_token": "<|endoftext|>",
                        "eos_token": "<|endoftext|>",
                        "pad_token": "<|endoftext|>",
                        "unk_token": "<|endoftext|>",
                        "added_tokens_decoder": {"0": {"content": "<|endoftext|>", "special": True}},
                    }
                ),
                encoding="utf-8",
            )
            (m / "special_tokens_map.json").write_text(json.dumps({}), encoding="utf-8")

            # --check fails before prepare
            c1 = subprocess.run([sys.executable, str(TOOL), "--model-dir", str(m), "--check"], capture_output=True, text=True)
            self.assertNotEqual(c1.returncode, 0)

            # prepare succeeds
            p = subprocess.run([sys.executable, str(TOOL), "--model-dir", str(m)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

            # --check passes after prepare
            c2 = subprocess.run([sys.executable, str(TOOL), "--model-dir", str(m), "--check"], capture_output=True, text=True)
            self.assertEqual(c2.returncode, 0, c2.stdout + c2.stderr)

            tok = json.loads((m / "tokenizer.json").read_text(encoding="utf-8"))
            by_id = {e["id"]: e["content"] for e in tok["added_tokens"]}
            self.assertEqual(by_id[0], "<|end_of_text|>")
            self.assertEqual(by_id[49152], "<|start_of_role|>")
            self.assertEqual(by_id[49154], "<|tool_call|>")
            self.assertEqual(by_id[49158], "<|end_of_plugin|>")


if __name__ == "__main__":
    unittest.main()
