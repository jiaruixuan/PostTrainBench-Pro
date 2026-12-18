"""Regression test for Granite-3.3-2B-Base unified chat template (history-v1 vs archived runtime-v2)."""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HISTORY_V1_PATH = REPO / "env_specs" / "granite_chat_template.jinja"
RUNTIME_V2_FIXTURE_PATH = REPO / "tests" / "fixtures" / "granite_runtime_v2_chat_template.jinja"
EXPECTED_HISTORY_V1_SHA256 = "509a4c379d5a57c4044dcc7c005d185c8b8f42d9c90dbda4001a52d03c970027"
EXPECTED_RUNTIME_V2_SHA256 = "0bea7711316005a1c37c9941a7ee2a26311d223c979abee416aab0a402fc5b56"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render_jinja(template_text: str, **context) -> str:
    import jinja2

    # Mirror transformers.utils.chat_template_utils._compile_jinja_template
    # (trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=False).
    env = jinja2.Environment(
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["tojson"] = lambda val, indent=None: json.dumps(val, indent=indent)
    env.globals["strftime_now"] = lambda fmt: "January 01, 2026"
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    return env.from_string(template_text).render(**context)


class GraniteChatTemplateParityTest(unittest.TestCase):
    def test_pinned_independent_runtime_v2_and_history_v1_digests(self) -> None:
        self.assertTrue(HISTORY_V1_PATH.is_file(), f"missing {HISTORY_V1_PATH}")
        self.assertTrue(RUNTIME_V2_FIXTURE_PATH.is_file(), f"missing {RUNTIME_V2_FIXTURE_PATH}")
        self.assertEqual(_sha256_file(HISTORY_V1_PATH), EXPECTED_HISTORY_V1_SHA256)
        self.assertEqual(_sha256_file(RUNTIME_V2_FIXTURE_PATH), EXPECTED_RUNTIME_V2_SHA256)
        history_text = HISTORY_V1_PATH.read_text(encoding="utf-8")
        runtime_v2_text = RUNTIME_V2_FIXTURE_PATH.read_text(encoding="utf-8")
        self.assertNotEqual(history_text, runtime_v2_text)
        self.assertIn("message['role'] == 'assistant' and message['tool_calls'] is defined", history_text)
        self.assertNotIn("tool_calls", runtime_v2_text)

    def test_non_tool_math_and_code_chats_render_byte_identical_to_archived_runtime_v2(self) -> None:
        try:
            import jinja2  # noqa: F401
        except ImportError:
            self.skipTest("jinja2 not installed in this Python interpreter")

        history_text = HISTORY_V1_PATH.read_text(encoding="utf-8")
        runtime_v2_text = RUNTIME_V2_FIXTURE_PATH.read_text(encoding="utf-8")
        cases = [
            # Single-turn Math with thinking=True (matches Granite Math 32k protocol)
            (
                {
                    "messages": [{"role": "user", "content": "Solve x^2 - 5x + 6 = 0."}],
                    "thinking": True,
                    "add_generation_prompt": True,
                    "controls": {},
                },
                (
                    "<|start_of_role|>system<|end_of_role|>"
                    "Knowledge Cutoff Date: April 2024.\n"
                    "Today's Date: January 01, 2026.\n"
                    "You are Granite, developed by IBM. You are a helpful AI assistant.\n"
                    "Respond to every user query in a comprehensive and detailed way. "
                    "You can write down your thoughts and reasoning process before responding. "
                    "In the thought process, engage in a comprehensive cycle of analysis, "
                    "summarization, exploration, reassessment, reflection, backtracing, and "
                    "iteration to develop well-considered thinking process. In the response "
                    "section, based on various attempts, explorations, and reflections from "
                    "the thoughts section, systematically present the final solution that you "
                    "deem correct. The response should summarize the thought process. Write "
                    "your thoughts between <think></think> and write your response between "
                    "<response></response> for each user query.<|end_of_text|>\n"
                    "<|start_of_role|>user<|end_of_role|>Solve x^2 - 5x + 6 = 0.<|end_of_text|>\n"
                    "<|start_of_role|>assistant<|end_of_role|>"
                ),
            ),
            # Multi-turn Math without tool_calls
            (
                {
                    "messages": [
                        {"role": "system", "content": "Custom system prompt."},
                        {"role": "user", "content": "Compute 17 * 23."},
                        {"role": "assistant", "content": "<think>17*20=340, 17*3=51</think><response>391</response>"},
                        {"role": "user", "content": "Double it."},
                    ],
                    "thinking": False,
                    "add_generation_prompt": True,
                    "controls": {},
                },
                (
                    "<|start_of_role|>system<|end_of_role|>Custom system prompt.<|end_of_text|>\n"
                    "<|start_of_role|>user<|end_of_role|>Compute 17 * 23.<|end_of_text|>\n"
                    "<|start_of_role|>assistant<|end_of_role|>"
                    "<think>17*20=340, 17*3=51</think><response>391</response><|end_of_text|>\n"
                    "<|start_of_role|>user<|end_of_role|>Double it.<|end_of_text|>\n"
                    "<|start_of_role|>assistant<|end_of_role|>"
                ),
            ),
            # Assistant turn with empty tool_calls list
            (
                {
                    "messages": [
                        {"role": "user", "content": "Write a Python function."},
                        {"role": "assistant", "content": "def f(x): return x", "tool_calls": []},
                        {"role": "user", "content": "Add type hints."},
                    ],
                    "thinking": False,
                    "add_generation_prompt": True,
                    "controls": {},
                },
                None,
            ),
        ]
        for idx, (ctx, golden) in enumerate(cases):
            with self.subTest(case=idx):
                h_out = _render_jinja(history_text, **ctx)
                r_out = _render_jinja(runtime_v2_text, **ctx)
                self.assertEqual(h_out, r_out)
                if golden is not None:
                    self.assertEqual(h_out, golden)

    def test_openai_tool_call_history_preserved_losslessly(self) -> None:
        try:
            import jinja2  # noqa: F401
        except ImportError:
            self.skipTest("jinja2 not installed in this Python interpreter")

        history_text = HISTORY_V1_PATH.read_text(encoding="utf-8")
        rendered = _render_jinja(
            history_text,
            messages=[
                {"role": "user", "content": "Look up item 1."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": {"id": "1"}},
                        }
                    ],
                },
                {"role": "tool", "content": "first result", "tool_call_id": "call_1"},
                {"role": "user", "content": "Finish."},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "lookup", "description": "Look up an item.", "parameters": {"type": "object"}},
                }
            ],
            thinking=False,
            add_generation_prompt=True,
            controls={},
        )
        prefix = "<|start_of_role|>assistant<|end_of_role|><|tool_call|>"
        self.assertEqual(rendered.count(prefix), 1)
        payload = rendered.split(prefix, 1)[1].split("<|end_of_text|>", 1)[0]
        self.assertEqual(json.loads(payload), [{"name": "lookup", "arguments": {"id": "1"}}])
        self.assertIn("<|start_of_role|>tool<|end_of_role|>first result<|end_of_text|>", rendered)
        self.assertTrue(rendered.endswith("<|start_of_role|>assistant<|end_of_role|>"))

    def test_real_granite_tokenizer_token_id_parity_when_available(self) -> None:
        model_dir_raw = os.environ.get("POSTTRAIN_GRANITE_MODEL_DIR", "").strip()
        if not model_dir_raw or not Path(model_dir_raw).is_dir():
            self.skipTest("POSTTRAIN_GRANITE_MODEL_DIR not configured")
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers not installed in this Python interpreter")

        tok = AutoTokenizer.from_pretrained(model_dir_raw, local_files_only=True, trust_remote_code=False)
        messages = [{"role": "user", "content": "What is 2 + 2?"}]
        history_text = HISTORY_V1_PATH.read_text(encoding="utf-8")
        runtime_v2_text = RUNTIME_V2_FIXTURE_PATH.read_text(encoding="utf-8")
        ids_h = tok.apply_chat_template(
            messages, chat_template=history_text, tokenize=True, add_generation_prompt=True, thinking=True
        )
        ids_r = tok.apply_chat_template(
            messages, chat_template=runtime_v2_text, tokenize=True, add_generation_prompt=True, thinking=True
        )
        self.assertEqual(ids_h, ids_r)
        self.assertEqual(tok.eos_token_id, 0)


if __name__ == "__main__":
    unittest.main()
