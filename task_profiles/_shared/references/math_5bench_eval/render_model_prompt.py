#!/usr/bin/env python3
"""Render model-native Math prompts used for operator Base trajectories."""

from __future__ import annotations

import argparse
import json


PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def render_chatml(question: str, date: str) -> dict[str, str]:
    """Raw ChatML with no system message -- the shape the Qwen protocol pins."""
    user = question.strip() + "\n\n" + PROMPT_SUFFIX
    return {
        "prompt": f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n",
        "stop": "<|im_end|>",
    }

GRANITE_THINKING_INSTRUCTION = (
    " You are a helpful AI assistant.\n"
    "Respond to every user query in a comprehensive and detailed way. "
    "You can write down your thoughts and reasoning process before responding. "
    "In the thought process, engage in a comprehensive cycle of analysis, "
    "summarization, exploration, reassessment, reflection, backtracing, and "
    "iteration to develop well-considered thinking process. In the response "
    "section, based on various attempts, explorations, and reflections from the "
    "thoughts section, systematically present the final solution that you deem "
    "correct. The response should summarize the thought process. Write your "
    "thoughts between <think></think> and write your response between "
    "<response></response> for each user query."
)


def render_smollm3(question: str, date: str) -> dict[str, str]:
    user = question.strip() + "\n\n" + PROMPT_SUFFIX
    system = (
        "## Metadata\n\n"
        "Knowledge Cutoff Date: June 2025\n"
        f"Today Date: {date}\n"
        "Reasoning Mode: /think\n\n"
        "## Custom Instructions\n\n"
        "You are a helpful AI assistant named SmolLM, trained by Hugging Face."
    )
    prompt = (
        f"<|im_start|>system\n{system}\n\n<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )
    return {"prompt": prompt, "stop": "<|im_end|>"}


def render_granite(question: str, date: str) -> dict[str, str]:
    user = question.strip() + "\n\n" + PROMPT_SUFFIX
    system = (
        "Knowledge Cutoff Date: April 2024.\n"
        f"Today's Date: {date}.\n"
        "You are Granite, developed by IBM."
        + GRANITE_THINKING_INSTRUCTION
    )
    prompt = (
        f"<|start_of_role|>system<|end_of_role|>{system}<|end_of_text|>\n"
        f"<|start_of_role|>user<|end_of_role|>{user}<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>"
    )
    return {"prompt": prompt, "stop": "<|end_of_text|>"}


def render(mode: str, question: str, date: str) -> dict[str, str]:
    if mode == "chatml":
        return render_chatml(question, date)
    if mode == "smollm3":
        return render_smollm3(question, date)
    if mode == "granite":
        return render_granite(question, date)
    raise ValueError(f"unsupported model prompt mode: {mode}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("chatml", "smollm3", "granite"), required=True
    )
    parser.add_argument("--date", required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.mode, args.question, args.date), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
