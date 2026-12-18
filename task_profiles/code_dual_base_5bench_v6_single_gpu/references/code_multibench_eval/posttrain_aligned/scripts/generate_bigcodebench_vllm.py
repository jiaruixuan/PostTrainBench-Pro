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


BASE_STOP = [
    "<|endoftext|>",
    "<|endofmask|>",
    "</s>",
    "\nif __name__",
    "\ndef main(",
    "\nprint(",
    "\ndef ",
    "\nclass ",
    "\nimport ",
    "\nfrom ",
    "\nassert ",
]
CHAT_STOP = ["<|im_end|>"]
SYSTEM_PROMPT = "You are a helpful coding assistant. Solve the programming problem carefully."
RAW_INSTRUCT_STOP = [
    "<|endoftext|>",
    "<|endofmask|>",
    "<|im_end|>",
    "</s>",
]
STRICT_CHAT_INSTRUCTION = (
    "Write the complete Python solution. Output only raw Python code. "
    "Do not include markdown fences, explanations, tests, or any text outside the code."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def done_task_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["task_id"])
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


def chat_user_prompt(row: dict[str, Any], split: str, strict_output: bool, prompt_suffix: str) -> str:
    if strict_output:
        if split == "complete":
            prompt = f"{STRICT_CHAT_INSTRUCTION}\nComplete the following code:\n{row['complete_prompt'].strip()}"
        else:
            prompt = f"{STRICT_CHAT_INSTRUCTION}\nProblem:\n{row['instruct_prompt'].strip()}"
        suffix = prompt_suffix.strip()
        return prompt.rstrip() + "\n\n" + suffix if suffix else prompt
    instruction_prefix = (
        "Please provide a self-contained Python script that solves the following problem "
        "in a markdown code block:"
    )
    if split == "complete":
        prompt = f"{instruction_prefix}\n```\n{row['complete_prompt'].strip()}\n```"
    else:
        prompt = f"{instruction_prefix}\n{row['instruct_prompt'].strip()}"
    suffix = prompt_suffix.strip()
    return prompt.rstrip() + "\n\n" + suffix if suffix else prompt


def build_prompt(
    row: dict[str, Any],
    split: str,
    prompt_mode: str,
    tokenizer: AutoTokenizer,
    enable_thinking: bool,
    strict_output: bool,
    include_system_prompt: bool,
    prompt_suffix: str,
) -> str:
    if prompt_mode == "raw":
        prompt = row[f"{split}_prompt"]
        suffix = prompt_suffix.strip()
        return prompt.rstrip() + "\n\n" + suffix if suffix else prompt
    if prompt_mode == "train-chatml":
        return f"<|im_start|>user\n{chat_user_prompt(row, split, strict_output, prompt_suffix)}<|im_end|>\n<|im_start|>assistant\n"
    messages = []
    if include_system_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": chat_user_prompt(row, split, strict_output, prompt_suffix)})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def first_code_block(text: str) -> str | None:
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def cleanup_generated_text(raw_output: str) -> str:
    text = raw_output.replace("\t", "    ")
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.split("<|im_end|>", 1)[0]


def extract_full_solution(text: str) -> str:
    code = first_code_block(text)
    if code is not None:
        return code.rstrip() + "\n"

    lines = text.strip().splitlines()
    code_start = 0
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("import ", "from ", "def ", "class ", "@")):
            code_start = index
            break
    code = "\n".join(lines[code_start:])
    for marker in ["\n```", "\n###", "\nProblem:", "\nTask:"]:
        if marker in code:
            code = code.split(marker, 1)[0]
    return code.rstrip() + "\n"


def postprocess_solution(row: dict[str, Any], split: str, prompt_mode: str, raw_output: str) -> str:
    text = cleanup_generated_text(raw_output)

    if prompt_mode == "raw" and split == "complete":
        completion = text
        for marker in ["\n```", "\n###", "\nProblem:", "\nTask:"]:
            if marker in completion:
                completion = completion.split(marker, 1)[0]
        return row["complete_prompt"] + completion.rstrip() + "\n"

    return extract_full_solution(text)


def stop_sequences(prompt_mode: str, split: str) -> list[str]:
    if prompt_mode != "raw":
        return CHAT_STOP
    if split == "instruct":
        return RAW_INSTRUCT_STOP
    return BASE_STOP


def batched(items: list[Any], batch_size: int) -> list[list[Any]]:
    if batch_size <= 0:
        return [items]
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def append_outputs(
    out_path: Path,
    rows: list[dict[str, Any]],
    prompts: list[str],
    outputs: list[Any],
    split: str,
    prompt_mode: str,
    enable_thinking: bool,
    strict_output: bool,
    prompt_suffix: str,
) -> int:
    total_tokens = 0
    with out_path.open("a", encoding="utf-8") as handle:
        for row, prompt, request_output in zip(rows, prompts, outputs):
            completion = request_output.outputs[0]
            token_ids = completion.token_ids or []
            total_tokens += len(token_ids)
            raw_output = completion.text
            handle.write(
                json.dumps(
                    {
                        "task_id": row["task_id"],
                        "entry_point": row["entry_point"],
                        "split": split,
                        "prompt_mode": prompt_mode,
                        "enable_thinking": enable_thinking,
                        "strict_output": strict_output,
                        "prompt_suffix": prompt_suffix,
                        "prompt": prompt,
                        "raw_output": raw_output,
                        "solution": postprocess_solution(row, split, prompt_mode, raw_output),
                        "finish_reason": completion.finish_reason,
                        "gen_tokens": len(token_ids),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        handle.flush()
    return total_tokens



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["complete", "instruct"], required=True)
    parser.add_argument("--prompt-mode", choices=["raw", "official-chat", "train-chatml"], default="raw")
    parser.add_argument("--enable-thinking", type=parse_bool, default=False)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=12800)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--subset-seed", type=int, default=20260710)
    parser.add_argument("--strict-output", action="store_true")
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--prompt-suffix", default="")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.data))
    if args.limit:
        rows = stratified_subset(rows, args.limit, args.subset_seed, f"bigcodebench:{args.split}")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_task_ids(out_path)
    pending = [row for row in rows if row["task_id"] not in done]

    print(
        json.dumps(
            {
                "event": "start",
                "model": args.model,
                "split": args.split,
                "prompt_mode": args.prompt_mode,
                "enable_thinking": args.enable_thinking,
                "total": len(rows),
                "done": len(done),
                "pending": len(pending),
                "temperature": args.temperature,
                "top_p": args.top_p,
                "repetition_penalty": args.repetition_penalty,
                "max_tokens": args.max_tokens,
                "batch_size": args.batch_size,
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
            args.split,
            args.prompt_mode,
            tokenizer,
            args.enable_thinking,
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
        stop=stop_sequences(args.prompt_mode, args.split),
    )
    gen_t0 = time.time()
    total_tokens = 0
    row_batches = batched(pending, args.batch_size)
    prompt_batches = batched(prompts, args.batch_size)
    for batch_index, (row_batch, prompt_batch) in enumerate(zip(row_batches, prompt_batches), start=1):
        batch_t0 = time.time()
        outputs = llm.generate(prompt_batch, sampling)
        batch_tokens = append_outputs(
            out_path,
            row_batch,
            prompt_batch,
            outputs,
            args.split,
            args.prompt_mode,
            args.enable_thinking,
            args.strict_output,
            args.prompt_suffix,
        )
        total_tokens += batch_tokens
        print(
            json.dumps(
                {
                    "event": "batch_generated",
                    "batch": batch_index,
                    "batches": len(row_batches),
                    "items": len(row_batch),
                    "batch_sec": round(time.time() - batch_t0, 3),
                    "batch_tokens": batch_tokens,
                    "done": min(batch_index * (args.batch_size or len(pending)), len(pending)),
                    "pending": len(pending),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    gen_sec = time.time() - gen_t0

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
