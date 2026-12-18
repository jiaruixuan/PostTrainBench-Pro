"""Check evaluation limits at the entry points that launch each benchmark.

BFCL uses a 32768-token context, native RoPE and up to 1536 output tokens;
Tau uses 512 for the model under test and 1024 for both the user simulator
and judge; Code uses 32768/32768; Math uses 30720/32768.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
TOOLUSE = (
    HARNESS / "task_profiles/_shared/references/eval_tooluse_four_gpu"
)
CODE_PROTOCOL = HARNESS / "task_profiles/code_dual_base_5bench_v6_single_gpu/protocol/protocol.json"


BFCL_ENTRIES = (
    "eval_bfcl_full_no_web_single_gpu.sh",
    "eval_bfcl_native_profiled.sh",
)
TAU_ENTRIES = (
    "eval_tau_clean_tools_host.sh",
    "run_tau_clean_tools_accounted_host.sh",
)


def shell_value(text: str, name: str) -> str:
    """Return the effective default of a shell variable.

    Handles both `NAME=value` and `NAME="${NAME:-value}"`, which is how the
    evaluator entry points declare these limits.
    """

    defaulted = re.search(
        r'^\s*' + re.escape(name) + r'="\$\{' + re.escape(name) + r':-([^}]*)\}"',
        text,
        re.MULTILINE,
    )
    if defaulted:
        return defaulted.group(1).strip()
    plain = re.search(
        r"^\s*" + re.escape(name) + r'="?([^"\n]+?)"?\s*$', text, re.MULTILINE
    )
    if plain:
        return plain.group(1).strip()
    raise AssertionError(f"{name} is not set in this entry point")


class OutputLimitTest(unittest.TestCase):
    def read(self, path: Path) -> str:
        self.assertTrue(path.is_file(), f"missing evaluator entry point: {path}")
        return path.read_text(encoding="utf-8")

    def test_bfcl_output_limit(self):
        for name in BFCL_ENTRIES:
            with self.subTest(entry=name):
                text = self.read(TOOLUSE / name)
                self.assertEqual(shell_value(text, "MAX_TOKENS"), "1536")
                # The limit has to reach the client, not just be declared.
                self.assertIn('--max-tokens "$MAX_TOKENS"', text)

    def test_bfcl_context_and_native_rope(self):
        for name in (*BFCL_ENTRIES, "serve_bfcl_remote.sh"):
            with self.subTest(entry=name):
                text = self.read(TOOLUSE / name)
                assignments = re.findall(r"^ *MAX_MODEL_LEN=(.*)$", text, re.MULTILINE)
                self.assertEqual(assignments, ["32768"])
                self.assertIn('--max-model-len "$MAX_MODEL_LEN"', text)
                self.assertNotRegex(text.lower(), r"yarn|--hf-overrides|--rope-scaling|\$[{]?rope_scaling")

    def test_bfcl_single_gpu_server_arguments(self):
        # Run the actual server launcher with a stand-in for the vLLM executable.
        text = self.read(TOOLUSE / "eval_bfcl_full_no_web_single_gpu.sh")
        limits = re.findall(r"^(?:MAX_MODEL_LEN|VLLM_ARGS)=.*$", text, re.MULTILINE)
        functions = text[text.index("logical_to_physical_gpu()"):text.index("wait_ready()")]
        script = "\n".join(["set -eu", *limits, functions,
                            'start_server 0 8120 "$LOG"', 'wait "$STARTED_PID"'])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "chat_template.jinja").touch()
            stub = Path(tmp) / "server"
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            stub.chmod(0o700)
            log = Path(tmp) / "args"
            env = dict(os.environ, PY=str(stub), LOG=str(log), SERVER_MOD="vllm",
                       MODEL=tmp, TOKENIZER=tmp, TOOL_CALL_PARSER="hermes", SERVED="test",
                       PARENT_CUDA_VISIBLE_DEVICES="", MAX_MODEL_LEN="65536", ROPE_SCALING="yarn")
            subprocess.run(["bash", "-c", script], env=env, check=True, timeout=10)
            args = log.read_text().splitlines()
        self.assertEqual(args.count("--max-model-len"), 1)
        self.assertEqual(args[args.index("--max-model-len") + 1], "32768")
        self.assertNotIn("--hf-overrides", args)
        self.assertNotIn("--rope-scaling", args)

    def test_tau_output_limits(self):
        for name in TAU_ENTRIES:
            with self.subTest(entry=name):
                text = self.read(TOOLUSE / name)
                self.assertEqual(shell_value(text, "MAX_TOKENS_AGENT"), "512")
                self.assertEqual(shell_value(text, "MAX_TOKENS_USER"), "1024")
                self.assertEqual(shell_value(text, "MAX_TOKENS_JUDGE"), "1024")

        accounted = self.read(TOOLUSE / "run_tau_clean_tools_accounted_host.sh")
        self.assertIn(
            'TAU_CLEAN_JUDGE_MAX_TOKENS="${MAX_TOKENS_JUDGE}"', accounted
        )
        self.assertIn(
            'os.environ.get("TAU_CLEAN_JUDGE_MAX_TOKENS", "1024")', accounted
        )

    def test_code_output_limit(self):
        protocol = json.loads(CODE_PROTOCOL.read_text(encoding="utf-8"))
        generation = protocol["generation"]
        self.assertEqual(generation["max_new_tokens"], 32768)
        self.assertEqual(generation["max_model_len"], 32768)

    def test_math_output_limit(self):
        effective = HARNESS / "task_profiles/math_5bench_32k_v1/protocols/qwen3_4b/protocol.json"
        protocol = json.loads(effective.read_text(encoding="utf-8"))
        self.assertEqual(protocol["id"], "math_5bench_posttrain_aligned_v2_32k")
        generation = protocol["generation"]
        self.assertEqual(generation["max_new_tokens"], 30720)
        self.assertEqual(generation["max_model_len"], 32768)


if __name__ == "__main__":
    unittest.main()
