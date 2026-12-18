"""The shared ChatML renderer must reproduce the Qwen evaluator's old prompt.

Before the merge the Qwen profile carried its own ``chatml_prompt()`` inside
its private ``eval_math.py``.  The merged evaluator renders every prompt
through ``render_model_prompt.render()``, so the Qwen protocol now depends on
``render("chatml", ...)`` producing the identical string -- otherwise the
request body, and with it every score, changes.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RENDER = (
    REPO
    / "task_profiles/_shared/references/math_5bench_eval/render_model_prompt.py"
)
DATA = REPO.parent / "datasets/math/data"

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def historical_chatml(question: str) -> str:
    """Verbatim copy of the renderer this change replaced."""
    user = question.strip() + "\n\n" + PROMPT_SUFFIX
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def load_renderer():
    spec = importlib.util.spec_from_file_location("render_model_prompt", RENDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ChatmlPromptParityTest(unittest.TestCase):
    def test_matches_the_historical_renderer_on_edge_cases(self) -> None:
        renderer = load_renderer()
        questions = [
            "What is 1+1?",
            "  padded on both sides  ",
            "multi\nline\nquestion",
            "unicode: 三角形面积",
            "",
            "trailing newline\n",
        ]
        for question in questions:
            with self.subTest(question=question):
                rendered = renderer.render("chatml", question, "")
                self.assertEqual(rendered["prompt"], historical_chatml(question))
                self.assertEqual(rendered["stop"], "<|im_end|>")

    def test_matches_the_historical_renderer_on_real_questions(self) -> None:
        renderer = load_renderer()
        checked = 0
        for bench in ("amc23", "aime24", "aime25", "math500", "gsm8k"):
            source = DATA / bench / "test.jsonl"
            if not source.is_file():
                continue
            with source.open(encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    if index >= 20:
                        break
                    if not line.strip():
                        continue
                    question = str(__import__("json").loads(line)["question"])
                    self.assertEqual(
                        renderer.render("chatml", question, "")["prompt"],
                        historical_chatml(question),
                        f"{bench} line {index + 1}",
                    )
                    checked += 1
        if checked == 0:
            self.skipTest("canonical Math inputs are not mounted on this host")
        self.assertGreaterEqual(checked, 50)

    def test_other_modes_are_still_selectable(self) -> None:
        renderer = load_renderer()
        for mode in ("smollm3", "granite"):
            rendered = renderer.render(mode, "What is 1+1?", "03 September 2026")
            self.assertIn("prompt", rendered)
            self.assertTrue(rendered["stop"])

    def test_unknown_mode_is_rejected(self) -> None:
        renderer = load_renderer()
        with self.assertRaises(ValueError):
            renderer.render("qwen-legacy", "question", "")


if __name__ == "__main__":
    unittest.main()
