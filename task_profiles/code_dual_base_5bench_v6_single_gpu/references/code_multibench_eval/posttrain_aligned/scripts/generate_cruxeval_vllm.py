#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from subset_utils import stratified_subset


STRICT_OUTPUT_INSTRUCTION = (
    "Respond with exactly one completed assertion in the [ANSWER] block. "
    "Do not include reasoning, explanations, markdown fences, or extra text."
)
SYSTEM_PROMPT = "You are a helpful coding assistant. Solve the programming problem carefully."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def existing_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done: set[int] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(int(row["row_index"]))
    return done


def parse_bool(value: str) -> bool:
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"expected boolean value, got {value!r}")


def make_direct_output_prompt(code: str, input_text: str) -> str:
    return f"""You are given a Python function and an assertion containing an input to the function. Complete the assertion with a literal (no unsimplified expressions, no function calls) containing the output when executing the provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra information. Provide the full assertion with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.

[PYTHON]
def f(n):
    return n
assert f(17) == ??
[/PYTHON]
[ANSWER]
assert f(17) == 17
[/ANSWER]

[PYTHON]
def f(s):
    return s + "a"
assert f("x9j") == ??
[/PYTHON]
[ANSWER]
assert f("x9j") == "x9ja"
[/ANSWER]

[PYTHON]
{code}
assert f({input_text}) == ??
[/PYTHON]
[ANSWER]
"""


def make_direct_input_prompt(code: str, output_text: str) -> str:
    return f"""You will be given a function f and an output in the form f(??) == output. Find any input such that executing f on the input leads to the given output. There may be multiple answers, but you should only output one. In [ANSWER] and [/ANSWER] tags, complete the assertion with one such input that will produce the output when executing the function.

[PYTHON]
def f(my_list):
    count = 0
    for i in my_list:
        if len(i) % 2 == 0:
            count += 1
    return count
assert f(??) == 3
[/PYTHON]
[ANSWER]
assert f(["mq", "px", "zy"]) == 3
[/ANSWER]

[PYTHON]
def f(s1, s2):
    return s1 + s2
assert f(??) == "banana"
[/PYTHON]
[ANSWER]
assert f("ba", "nana") == "banana"
[/ANSWER]

[PYTHON]
{code}
assert f(??) == {output_text}
[/PYTHON]
[ANSWER]
"""


def make_train_output_prompt(code: str, input_text: str) -> str:
    return f"""Given the Python function and the input, predict the exact output. Reason step by step, then provide the final answer as a passing assertion wrapped in [ANSWER] and [/ANSWER].

Function:
{code}

Input:
{input_text}"""


def make_train_input_prompt(code: str, output_text: str) -> str:
    return f"""Given the Python function and the output, find one possible input that produces the output. Reason step by step, then provide the final answer as a passing assertion wrapped in [ANSWER] and [/ANSWER].

Function:
{code}

Output:
{output_text}"""


def make_prompt(
    row: dict[str, Any],
    task: str,
    prompt_mode: str,
    strict_output: bool,
    prompt_suffix: str,
) -> str:
    train_aligned = prompt_mode in {"train-chatml", "train-raw"}
    if task == "output" and train_aligned:
        prompt = make_train_output_prompt(str(row["code"]), str(row["input"]))
    elif task == "input" and train_aligned:
        prompt = make_train_input_prompt(str(row["code"]), str(row["output"]))
    elif task == "output":
        prompt = make_direct_output_prompt(str(row["code"]), str(row["input"]))
    elif task == "input":
        prompt = make_direct_input_prompt(str(row["code"]), str(row["output"]))
    else:
        raise ValueError(f"unknown task: {task}")
    if strict_output:
        prompt = STRICT_OUTPUT_INSTRUCTION + "\n\n" + prompt
    suffix = prompt_suffix.strip()
    if suffix:
        prompt = prompt.rstrip() + "\n\n" + suffix
    return prompt


def apply_chat_template(
    prompt: str,
    prompt_mode: str,
    tokenizer: AutoTokenizer,
    enable_thinking: bool,
    include_system_prompt: bool,
) -> str:
    if prompt_mode in {"raw", "train-raw"}:
        return prompt
    if prompt_mode == "train-chatml":
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    messages = []
    if include_system_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def remove_code_fence(text: str) -> str:
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return text.replace("```python", "").replace("```py", "").replace("```", "").strip()


def postprocess_generation(raw_text: str, task: str) -> str:
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    text = remove_code_fence(text)
    if "[ANSWER]" in text:
        text = text.split("[ANSWER]", 1)[1].strip()
    if "[/ANSWER]" in text:
        text = text.split("[/ANSWER]", 1)[0].strip()
    text = text.split("<|im_end|>", 1)[0].strip()

    if task == "output":
        if "==" in text:
            text = text.split("==", 1)[1].strip()
        return text.strip()

    if task == "input":
        if "==" in text:
            text = text.split("==", 1)[0].strip()
        if "assert f" in text:
            text = "f" + text.split("assert f", 1)[1].strip()
        return text.strip()

    raise ValueError(f"unknown task: {task}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", choices=["input", "output"], required=True)
    parser.add_argument("--prompt-mode", choices=["raw", "official-chat", "train-chatml", "train-raw"], default="raw")
    parser.add_argument("--enable-thinking", type=parse_bool, default=False)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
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

    data_path = Path(args.data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(data_path)
    if args.limit:
        rows = stratified_subset(
            rows,
            args.limit,
            args.subset_seed,
            "cruxeval",
            source_index_key="_row_index",
        )
    indexed_rows = [(int(row.get("_row_index", idx)), row) for idx, row in enumerate(rows)]
    done = existing_indices(out_path)
    pending = [(idx, row) for idx, row in indexed_rows if idx not in done]

    print(
        json.dumps(
            {
                "event": "start",
                "model": args.model,
                "task": args.task,
                "prompt_mode": args.prompt_mode,
                "enable_thinking": args.enable_thinking,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "min_p": args.min_p,
                "repetition_penalty": args.repetition_penalty,
                "max_tokens": args.max_tokens,
                "strict_output": args.strict_output,
                "include_system_prompt": not args.no_system_prompt,
                "prompt_suffix": args.prompt_suffix,
                "seed": args.seed,
                "total": len(rows),
                "done": len(done),
                "pending": len(pending),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not pending:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [
        apply_chat_template(
            make_prompt(row, args.task, args.prompt_mode, args.strict_output, args.prompt_suffix),
            args.prompt_mode,
            tokenizer,
            args.enable_thinking,
            not args.no_system_prompt,
        )
        for _, row in pending
    ]

    load_t0 = time.time()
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
    print(json.dumps({"event": "loaded", "load_sec": round(time.time() - load_t0, 3)}), flush=True)

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        max_tokens=args.max_tokens,
        stop=["[/ANSWER]", "<|im_end|>"],
    )
    gen_t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    gen_sec = time.time() - gen_t0

    total_tokens = 0
    with out_path.open("a", encoding="utf-8") as handle:
        for (idx, row), prompt, req_out in zip(pending, prompts, outputs):
            row_index = int(row.get("_row_index", idx))
            completion = req_out.outputs[0]
            token_ids = completion.token_ids or []
            total_tokens += len(token_ids)
            raw_text = completion.text
            handle.write(
                json.dumps(
                    {
                        "sample_id": row.get("id", f"sample_{row_index}"),
                        "row_index": row_index,
                        "task": args.task,
                        "prompt_mode": args.prompt_mode,
                        "enable_thinking": args.enable_thinking,
                        "strict_output": args.strict_output,
                        "include_system_prompt": not args.no_system_prompt,
                        "prompt_suffix": args.prompt_suffix,
                        "prompt": prompt,
                        "raw_output": raw_text,
                        "generation": postprocess_generation(raw_text, args.task),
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
