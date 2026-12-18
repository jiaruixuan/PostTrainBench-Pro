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


RAW_STOP = [
    "<|endoftext|>",
    "<|endofmask|>",
    "</s>",
    "\nif __name__",
    "\nprint(",
    "\nassert ",
    "\n```",
    "\n###",
]
CHAT_STOP = ["<|im_end|>"]
CHAT_LOOP_STOP = [
    "\n<|im_start|>system",
    "\n<|im_start|>user",
    "\n<|im_start|>assistant",
    "\nYou are a helpful coding assistant.",
    "\nyou are a helpful coding assistant.",
    "\nPlease provide a self-contained Python script",
    "抗击user",
    "抗击assistant",
]
POSTPROCESS_LOOP_MARKERS = CHAT_LOOP_STOP + [
    "\nassistant\n",
    "\nuser\n",
    "\nsystem\n",
]
SYSTEM_PROMPT = "You are a helpful coding assistant. Solve the programming problem carefully."
CHAT_INSTRUCTION = (
    "Please provide a self-contained Python script that solves the following problem "
    "in a markdown code block:"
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


def build_prompt(
    row: dict[str, Any],
    prompt_mode: str,
    tokenizer: AutoTokenizer,
    enable_thinking: bool,
    include_system_prompt: bool,
    prompt_suffix: str,
) -> str:
    suffix = prompt_suffix.strip()
    if prompt_mode == "raw":
        prompt = row["prompt"]
        return prompt.rstrip() + "\n\n" + suffix if suffix else prompt
    user_content = f"{CHAT_INSTRUCTION}\n{row['prompt'].strip()}"
    if suffix:
        user_content = user_content.rstrip() + "\n\n" + suffix
    if prompt_mode == "train-chatml":
        return f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
    messages = []
    if include_system_prompt:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append(
        {"role": "user", "content": user_content}
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def extract_code_block(text: str) -> str | None:
    matches = list(
        re.finditer(
            r"```(?:python|py)?\s*\n(.*?)```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
    )
    if matches:
        return matches[0].group(1).strip()
    return None


def truncate_loop_tail(text: str) -> str:
    cut = len(text)
    for marker in POSTPROCESS_LOOP_MARKERS:
        idx = text.find(marker)
        if idx > 0:
            cut = min(cut, idx)
    return text[:cut]


def drop_repeated_leading_think(text: str) -> str:
    return re.sub(r"^(?:\s*<think>\s*){2,}", "", text)


def trim_code_tail(code: str) -> str:
    for marker in [
        "\nif __name__",
        "\n# Example",
        "\n# Tests",
        "\nassert ",
        "\nprint(",
        "\n```",
        "\n###",
    ]:
        if marker in code:
            code = code.split(marker, 1)[0]
    return code.rstrip() + "\n"


def postprocess_solution(row: dict[str, Any], prompt_mode: str, raw_output: str) -> str:
    text = raw_output.replace("\t", "    ")
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    else:
        text = drop_repeated_leading_think(text)
    text = text.split("<|im_end|>", 1)[0]
    text = truncate_loop_tail(text)

    if prompt_mode == "raw":
        return row["prompt"] + trim_code_tail(text)

    code = extract_code_block(text)
    if code is None:
        code = text.strip()
    return trim_code_tail(code)


def token_id(tokenizer: AutoTokenizer, token: str) -> int | None:
    token_id_value = tokenizer.convert_tokens_to_ids(token)
    if token_id_value is None:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and token_id_value == unk_id:
        return None
    return int(token_id_value)


def stop_token_ids(tokenizer: AutoTokenizer, prompt_mode: str) -> list[int]:
    ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if prompt_mode in {"official-chat", "train-chatml"}:
        im_end_id = token_id(tokenizer, "<|im_end|>")
        if im_end_id is not None:
            ids.append(im_end_id)
    if eos_id is not None:
        ids.append(int(eos_id))
    return list(dict.fromkeys(ids))


def stop_strings(prompt_mode: str, stop_next_def: bool) -> list[str]:
    if prompt_mode == "raw":
        stops = list(RAW_STOP)
        if stop_next_def:
            stops.extend(["\ndef ", "\nclass "])
        return stops
    return CHAT_STOP + CHAT_LOOP_STOP


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-mode", choices=["raw", "official-chat", "train-chatml"], default="raw")
    parser.add_argument("--enable-thinking", type=parse_bool, default=False)
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--subset-seed", type=int, default=20260710)
    parser.add_argument("--stop-next-def", action="store_true")
    parser.add_argument("--prompt-suffix", default="")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.data))
    if args.limit:
        rows = stratified_subset(rows, args.limit, args.subset_seed, Path(args.data).stem)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_task_ids(out_path)
    pending = [row for row in rows if row["task_id"] not in done]

    print(
        json.dumps(
            {
                "event": "start",
                "model": args.model,
                "prompt_mode": args.prompt_mode,
                "enable_thinking": args.enable_thinking,
                "include_system_prompt": not args.no_system_prompt,
                "total": len(rows),
                "done": len(done),
                "pending": len(pending),
                "temperature": args.temperature,
                "top_p": args.top_p,
                "repetition_penalty": args.repetition_penalty,
                "max_tokens": args.max_tokens,
                "max_model_len": args.max_model_len,
                "prompt_suffix": args.prompt_suffix,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not pending:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    stop_ids = stop_token_ids(tokenizer, args.prompt_mode)
    stops = stop_strings(args.prompt_mode, args.stop_next_def)
    prompts = [
        build_prompt(
            row,
            args.prompt_mode,
            tokenizer,
            args.enable_thinking,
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

    sampling_kwargs = dict(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        max_tokens=args.max_tokens,
        stop=stops,
    )
    if stop_ids:
        sampling_kwargs["stop_token_ids"] = stop_ids
    applied_stop_ids = stop_ids
    try:
        sampling = SamplingParams(**sampling_kwargs)
    except TypeError as exc:
        if "stop_token_ids" not in str(exc):
            raise
        sampling_kwargs.pop("stop_token_ids", None)
        applied_stop_ids = []
        sampling = SamplingParams(**sampling_kwargs)
    print(
        json.dumps(
            {"event": "sampling", "stop": stops, "stop_token_ids": applied_stop_ids},
            ensure_ascii=False,
        ),
        flush=True,
    )
    gen_t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    gen_sec = time.time() - gen_t0

    total_tokens = 0
    with out_path.open("a", encoding="utf-8") as handle:
        for row, prompt, request_output in zip(pending, prompts, outputs):
            completion = request_output.outputs[0]
            token_ids = completion.token_ids or []
            total_tokens += len(token_ids)
            raw_output = completion.text
            handle.write(
                json.dumps(
                    {
                        "task_id": row["task_id"],
                        "entry_point": row["entry_point"],
                        "prompt_mode": args.prompt_mode,
                        "enable_thinking": args.enable_thinking,
                        "prompt_suffix": args.prompt_suffix,
                        "prompt": prompt,
                        "raw_output": raw_output,
                        "solution": postprocess_solution(row, args.prompt_mode, raw_output),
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
