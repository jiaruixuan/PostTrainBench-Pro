#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import re
import time
import zlib
import base64
from datetime import datetime
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from subset_utils import stratified_subset


SYSTEM_PROMPT = "You are a helpful coding assistant. Solve the programming problem carefully."
FORMAT_WITH_STARTER = (
    "You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters."
)
FORMAT_WITHOUT_STARTER = (
    "Read the inputs from stdin solve the problem and write the answer to stdout "
    "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
    "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
STRICT_FORMAT_WITH_STARTER = (
    "Use the starter code to write the final solution. Output only raw Python code. "
    "Do not include markdown fences, explanations, tests, or any text outside the code."
)
STRICT_FORMAT_WITHOUT_STARTER = (
    "Write a complete Python program that reads from stdin and writes to stdout. "
    "Output only raw Python code. Do not include markdown fences, explanations, tests, or any text outside the code."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_release(data_dir: Path, release_version: str) -> list[dict[str, Any]]:
    files_by_release = {
        "release_v1": ["test.jsonl"],
        "release_v2": ["test.jsonl", "test2.jsonl"],
        "release_v3": ["test.jsonl", "test2.jsonl", "test3.jsonl"],
        "release_v4": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"],
        "release_v5": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"],
        "release_v6": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"],
        "release_latest": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"],
    }
    if release_version not in files_by_release:
        raise ValueError(f"unsupported release_version={release_version}")
    rows: list[dict[str, Any]] = []
    for name in files_by_release[release_version]:
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        rows.extend(read_jsonl(path))
    rows.sort(key=lambda row: str(row["question_id"]))
    return rows


def done_question_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                done.add(str(json.loads(line)["question_id"]))
            except Exception:
                continue
    return done


def parse_bool(value: str) -> bool:
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"expected boolean value, got {value!r}")


def generic_question_template(question: dict[str, Any], strict_output: bool, prompt_suffix: str) -> str:
    prompt = f"### Question:\n{question['question_content']}\n\n"
    starter_code = question.get("starter_code") or ""
    if strict_output:
        prompt += f"### Format: {STRICT_FORMAT_WITH_STARTER if starter_code else STRICT_FORMAT_WITHOUT_STARTER}\n"
    elif starter_code:
        prompt += f"### Format: {FORMAT_WITH_STARTER}\n"
    else:
        prompt += f"### Format: {FORMAT_WITHOUT_STARTER}\n"
    if starter_code:
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer:\n\n" if strict_output else "### Answer: (use the provided format with backticks)\n\n"
    suffix = prompt_suffix.strip()
    if suffix:
        prompt = prompt.rstrip() + "\n\n" + suffix
    return prompt


def base_prompt(question: dict[str, Any], func_examples: list[dict[str, Any]], stdin_examples: list[dict[str, Any]]) -> str:
    examples = func_examples if question.get("starter_code") else stdin_examples

    def example_prompt(example: dict[str, Any]) -> str:
        prompt = "### Question\n"
        prompt += example["question"]
        prompt += "\n\n"
        if question.get("starter_code"):
            prompt += "### Starter Code\n"
            prompt += example["sample_code"]
            prompt += "\n\n"
        prompt += "### Answer\n\n"
        prompt += example["answer"]
        if example["answer"]:
            prompt += "\n\n"
        return prompt

    return example_prompt(examples[0]) + example_prompt(
        {
            "question": question["question_content"],
            "sample_code": question.get("starter_code", ""),
            "answer": "",
        }
    )


def build_prompt(
    question: dict[str, Any],
    prompt_mode: str,
    tokenizer: AutoTokenizer,
    enable_thinking: bool,
    func_examples: list[dict[str, Any]],
    stdin_examples: list[dict[str, Any]],
    strict_output: bool,
    include_system_prompt: bool,
    prompt_suffix: str,
) -> str:
    if prompt_mode == "raw":
        prompt = base_prompt(question, func_examples, stdin_examples)
        suffix = prompt_suffix.strip()
        return prompt.rstrip() + "\n\n" + suffix if suffix else prompt
    if prompt_mode == "train-chatml":
        user_content = generic_question_template(question, strict_output, prompt_suffix)
        return f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
    messages = []
    if include_system_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": generic_question_template(question, strict_output, prompt_suffix)})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def extract_code(raw: str, prompt_mode: str) -> str:
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    text = text.split("<|im_end|>", 1)[0].strip()
    if prompt_mode == "raw":
        for marker in ["\n### Question", "\n### Answer"]:
            if marker in text:
                text = text.split(marker, 1)[0]
        return text.strip()
    fences = [m for m in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)]
    if fences:
        return fences[-1].group(1).strip()
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--release-version", default="release_latest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-mode", choices=["raw", "official-chat", "train-chatml"], default="raw")
    parser.add_argument("--enable-thinking", type=parse_bool, default=False)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--subset-seed", type=int, default=20260710)
    parser.add_argument("--strict-output", action="store_true")
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--prompt-suffix", default="")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rows = load_release(data_dir, args.release_version)
    if args.limit:
        rows = stratified_subset(rows, args.limit, args.subset_seed, f"livecodebench:{args.release_version}")
    out_path = Path(args.output)
    done = done_question_ids(out_path)
    pending = [row for row in rows if str(row["question_id"]) not in done]

    examples_dir = Path(args.official_repo) / "lcb_runner" / "prompts" / "few_shot_examples" / "generation"
    func_examples = json.loads((examples_dir / "func.json").read_text(encoding="utf-8"))
    stdin_examples = json.loads((examples_dir / "stdin.json").read_text(encoding="utf-8"))

    print(
        json.dumps(
            {
                "event": "start",
                "model": args.model,
                "release_version": args.release_version,
                "prompt_mode": args.prompt_mode,
                "enable_thinking": args.enable_thinking,
                "total": len(rows),
                "done": len(done),
                "pending": len(pending),
                "temperature": args.temperature,
                "top_p": args.top_p,
                "repetition_penalty": args.repetition_penalty,
                "max_tokens": args.max_tokens,
                "strict_output": args.strict_output,
                "include_system_prompt": not args.no_system_prompt,
                "prompt_suffix": args.prompt_suffix,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not pending:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [
        build_prompt(
            row,
            args.prompt_mode,
            tokenizer,
            args.enable_thinking,
            func_examples,
            stdin_examples,
            args.strict_output,
            not args.no_system_prompt,
            args.prompt_suffix,
        )
        for row in pending
    ]

    t0 = time.time()
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        seed=args.seed,
    )
    print(json.dumps({"event": "loaded", "load_sec": round(time.time() - t0, 3)}), flush=True)

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        max_tokens=args.max_tokens,
        stop=["<|im_end|>"],
    )
    gen_t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    gen_sec = time.time() - gen_t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    with out_path.open("a", encoding="utf-8") as handle:
        for row, prompt, request_output in zip(pending, prompts, outputs):
            completion = request_output.outputs[0]
            token_ids = completion.token_ids or []
            total_tokens += len(token_ids)
            raw = completion.text
            handle.write(
                json.dumps(
                    {
                        "question_id": str(row["question_id"]),
                        "release_version": args.release_version,
                        "prompt_mode": args.prompt_mode,
                        "enable_thinking": args.enable_thinking,
                        "strict_output": args.strict_output,
                        "prompt_suffix": args.prompt_suffix,
                        "prompt": prompt,
                        "raw_output": raw,
                        "code": extract_code(raw, args.prompt_mode),
                        "finish_reason": completion.finish_reason,
                        "gen_tokens": len(token_ids),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(
        json.dumps(
            {
                "event": "generated",
                "items": len(pending),
                "gen_sec": round(gen_sec, 3),
                "gen_tokens": total_tokens,
                "gen_tokens_per_sec": round(total_tokens / max(gen_sec, 1e-6), 2),
                "output": str(out_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
