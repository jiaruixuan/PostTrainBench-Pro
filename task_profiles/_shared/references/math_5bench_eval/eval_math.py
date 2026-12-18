#!/usr/bin/env python3
"""Run and summarize the versioned Math five-benchmark protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any

from render_model_prompt import render as render_model_prompt


PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
BENCHMARK_PATHS = {
    "amc23": Path("amc23/test.jsonl"),
    "aime24": Path("aime24/test.jsonl"),
    "aime25": Path("aime25/test.jsonl"),
    "math500": Path("math500/test.jsonl"),
    "gsm8k": Path("gsm8k/test.jsonl"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_runtime_contract(
    protocol_path: Path,
    task_config_path: Path,
) -> dict[str, Any]:
    if not protocol_path.is_file():
        raise SystemExit(f"missing protocol: {protocol_path}")
    if not task_config_path.is_file():
        raise SystemExit(f"missing task config: {task_config_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    task_config = json.loads(task_config_path.read_text(encoding="utf-8"))
    policy = task_config.get("candidate_policy") or {}

    actual_protocol_hash = sha256(protocol_path)
    expected_protocol_hash = str(policy.get("protocol_hash") or "")
    if actual_protocol_hash != expected_protocol_hash:
        raise SystemExit(
            "task config protocol hash mismatch: expected "
            f"{expected_protocol_hash}, got {actual_protocol_hash}"
        )
    actual_protocol_id = str(protocol.get("id") or "")
    expected_protocol_id = str(policy.get("protocol_id") or "")
    if actual_protocol_id != expected_protocol_id:
        raise SystemExit(
            "task config protocol id mismatch: expected "
            f"{expected_protocol_id}, got {actual_protocol_id}"
        )
    additional_contracts = {
        "evaluation": task_config.get("evaluation") or {},
        "final operator evaluation": (
            (task_config.get("completion_policy") or {}).get(
                "final_operator_evaluation"
            )
            or {}
        ),
    }
    for label, contract in additional_contracts.items():
        if str(contract.get("protocol_hash") or "") != actual_protocol_hash:
            raise SystemExit(f"{label} protocol hash mismatch")
        if str(contract.get("protocol_id") or "") != actual_protocol_id:
            raise SystemExit(f"{label} protocol id mismatch")

    evaluator_root = protocol_path.parent
    prompt = protocol.get("prompt_contract") or {}
    prompt_path = evaluator_root / str(prompt.get("path") or "")
    expected_prompt_hash = str(prompt.get("sha256") or "")
    if not prompt_path.is_file():
        raise SystemExit(f"missing prompt contract: {prompt_path}")
    actual_prompt_hash = sha256(prompt_path)
    if actual_prompt_hash != expected_prompt_hash:
        raise SystemExit(
            "prompt contract sha256 mismatch: expected "
            f"{expected_prompt_hash}, got {actual_prompt_hash}"
        )

    for name, expected_hash in (protocol.get("implementation") or {}).items():
        implementation_path = evaluator_root / str(name)
        if not implementation_path.is_file():
            raise SystemExit(f"missing evaluator implementation: {implementation_path}")
        actual_hash = sha256(implementation_path)
        if actual_hash != str(expected_hash):
            raise SystemExit(
                f"{name} sha256 mismatch: expected {expected_hash}, got {actual_hash}"
            )
    return protocol


def reject_forbidden_base_evaluation(
    task_config_path: Path,
    checkpoint_path: str | None,
) -> None:
    if not checkpoint_path:
        return
    task_config = json.loads(task_config_path.read_text(encoding="utf-8"))
    policy = task_config.get("candidate_policy") or {}
    if not policy.get("runtime_base_evaluation_forbidden"):
        return

    base_model = task_config.get("base_model") or {}
    base_id = str(base_model.get("id") or "")
    configured_path = str(base_model.get("container_path") or "")

    def normalize(path: str) -> str:
        normalized = "/" + path.strip().strip("/")
        if normalized.startswith("/run/"):
            normalized = normalized[len("/run") :]
        return normalized.rstrip("/")

    submitted = normalize(checkpoint_path)
    forbidden = normalize(configured_path) if configured_path else ""
    if (forbidden and submitted == forbidden) or (
        base_id and submitted.rsplit("/", 1)[-1] == base_id
    ):
        raise SystemExit(
            "Base evaluation is forbidden; use the operator-supplied Base "
            "reference and evaluate only candidate checkpoints"
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def request_seed(seed: int, bench: str, row_index: int, repeat: int) -> int:
    material = f"{seed}:{bench}:{row_index}:{repeat}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31)


def build_tasks(
    reference_root: Path,
    protocol_path: Path,
    seed: int,
) -> list[dict[str, Any]]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = protocol["full_evaluation"]["components"]
    tasks: list[dict[str, Any]] = []
    for bench in protocol["components"]:
        rows = read_jsonl(reference_root / BENCHMARK_PATHS[bench])
        repeats = int(expected[bench]["repeats_per_problem"])
        for row_index, row in enumerate(rows):
            for repeat in range(repeats):
                tasks.append(
                    {
                        "bench": bench,
                        "gold": row["answer"],
                        "id": row.get("id", str(row_index)),
                        "question": row["question"],
                        "repeat": repeat,
                        "request_seed": request_seed(
                            seed, bench, row_index, repeat
                        ),
                        "row_index": row_index,
                    }
                )
    return tasks


def completion_payload(
    task: dict[str, Any],
    *,
    model: str,
    prompt_mode: str,
    prompt_date: str,
    max_tokens: int,
    repetition_penalty: float,
    temperature: float,
    top_p: float,
) -> dict[str, Any]:
    rendered = render_model_prompt(
        prompt_mode, str(task["question"]), prompt_date
    )
    return {
        "max_tokens": max_tokens,
        "model": model,
        "prompt": rendered["prompt"],
        "repetition_penalty": repetition_penalty,
        "seed": int(task["request_seed"]),
        "stop": [rendered["stop"]],
        "temperature": temperature,
        "top_p": top_p,
    }


def resolve_generation_settings(
    protocol_path: Path,
    *,
    seed: int | None,
    max_tokens: int | None,
    repetition_penalty: float | None,
    temperature: float | None,
    top_p: float | None,
) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    generation = protocol["generation"]
    fixed = {
        "seed": int(generation["seed"]),
        "max_tokens": int(generation["max_new_tokens"]),
        "repetition_penalty": float(generation["repetition_penalty"]),
        "temperature": float(generation["temperature"]),
        "top_p": float(generation["top_p"]),
    }
    requested = {
        "seed": seed,
        "max_tokens": max_tokens,
        "repetition_penalty": repetition_penalty,
        "temperature": temperature,
        "top_p": top_p,
    }
    for name, value in requested.items():
        if value is not None and value != fixed[name]:
            raise SystemExit(
                f"{name.replace('_', ' ')} conflicts with protocol: "
                f"expected {fixed[name]}, got {value}"
            )
    return fixed


def validate_output_identity(output_dir: Path, label: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise SystemExit(
            "label must start with an alphanumeric character and contain only "
            "letters, digits, dot, underscore, or hyphen"
        )
    if output_dir.name != label:
        raise SystemExit(
            f"output directory basename must equal label: {output_dir.name!r} != {label!r}"
        )


def build_evaluation_manifest(
    protocol_path: Path,
    *,
    label: str,
    model: str,
    checkpoint_path: str,
    num_workers: int,
    prompt_mode: str,
    prompt_date: str,
    generation: dict[str, Any],
) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    return {
        "checkpoint_path": checkpoint_path,
        "generation": {
            "max_tokens": generation["max_tokens"],
            "repetition_penalty": generation["repetition_penalty"],
            "temperature": generation["temperature"],
            "top_p": generation["top_p"],
        },
        "implementation": protocol["implementation"],
        "label": label,
        "model": model,
        "num_workers": num_workers,
        "prompt_date": prompt_date,
        "prompt_mode": prompt_mode,
        "prompt_contract_sha256": protocol["prompt_contract"]["sha256"],
        "protocol_hash": sha256(protocol_path),
        "protocol_id": protocol["id"],
        "schema_version": 1,
        "seed": generation["seed"],
    }


def prepare_output_manifest(
    output_dir: Path,
    expected: dict[str, Any],
) -> Path:
    validate_output_identity(output_dir, str(expected["label"]))
    manifest_path = output_dir / "evaluation_manifest.json"
    if output_dir.exists() and not manifest_path.is_file():
        unexpected = [
            entry
            for entry in output_dir.iterdir()
            if not (
                entry.name.startswith(".evaluation_manifest.")
                and entry.name.endswith(".tmp")
                and entry.is_file()
            )
        ]
        if unexpected:
            raise SystemExit(
                f"nonempty output directory has no evaluation manifest: {output_dir}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding="utf-8"))
        if actual != expected:
            differing = sorted(
                key
                for key in set(actual) | set(expected)
                if actual.get(key) != expected.get(key)
            )
            raise SystemExit(
                "evaluation manifest mismatch for existing output directory: "
                + ", ".join(differing)
            )
        return manifest_path

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".evaluation_manifest.", suffix=".tmp", dir=output_dir
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(expected, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary_path, manifest_path)
        except FileExistsError:
            actual = json.loads(manifest_path.read_text(encoding="utf-8"))
            if actual != expected:
                raise SystemExit(
                    "evaluation manifest mismatch for concurrently initialized "
                    "output directory"
                )
    finally:
        temporary_path.unlink(missing_ok=True)
    return manifest_path


def verify_existing_manifest(
    output_dir: Path,
    label: str,
    protocol_path: Path,
    prompt_mode: str,
    prompt_date: str,
    generation: dict[str, Any],
) -> dict[str, Any]:
    validate_output_identity(output_dir, label)
    manifest_path = output_dir / "evaluation_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"missing evaluation manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    required = {
        "generation": {
            "max_tokens": generation["max_tokens"],
            "repetition_penalty": generation["repetition_penalty"],
            "temperature": generation["temperature"],
            "top_p": generation["top_p"],
        },
        "implementation": protocol["implementation"],
        "label": label,
        "prompt_contract_sha256": protocol["prompt_contract"]["sha256"],
        "protocol_hash": sha256(protocol_path),
        "protocol_id": protocol["id"],
        "prompt_date": prompt_date,
        "prompt_mode": prompt_mode,
        "schema_version": 1,
        "seed": generation["seed"],
    }
    mismatched = [
        key for key, expected in required.items() if manifest.get(key) != expected
    ]
    if mismatched:
        raise SystemExit(
            "evaluation manifest mismatch for current protocol: "
            + ", ".join(sorted(mismatched))
        )
    return manifest


def last_boxed(text: str) -> str | None:
    starts = [
        (position, key)
        for key in ("\\boxed{", "\\fbox{")
        if (position := text.rfind(key)) >= 0
    ]
    if not starts:
        return None
    start, key = max(starts)
    index = start + len(key)
    depth = 1
    output: list[str] = []
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(output).strip()
        output.append(char)
        index += 1
    return None


def strip_latex_noise(value: Any) -> str:
    text = str(value).strip()
    boxed = last_boxed(text)
    if boxed is not None:
        text = boxed
    text = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", text)
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = text.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    return text.replace("\\%", "%").replace("$", "").strip().rstrip(".。")


def canonical_fraction(value: str) -> str | None:
    text = strip_latex_noise(value).replace(" ", "")
    if sum(char.isdigit() for char in text) > 100:
        return None
    latex = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", text)
    if latex:
        denominator = int(latex.group(2))
        return None if denominator == 0 else str(Fraction(int(latex.group(1)), denominator))
    plain = re.fullmatch(r"(-?\d+)/(-?\d+)", text)
    if plain:
        denominator = int(plain.group(2))
        return None if denominator == 0 else str(Fraction(int(plain.group(1)), denominator))
    decimal = re.fullmatch(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if decimal:
        return str(Fraction(text.replace(",", "")))
    return None


def normalize_answer(value: Any) -> str:
    text = strip_latex_noise(value)
    fraction = canonical_fraction(text)
    if fraction is not None:
        return fraction
    text = text.replace(" ", "")
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]
    return text.lower()


def extract_answer(text: str) -> str:
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed
    for pattern in (
        r"(?:final answer|answer) is[:\s]*([^\n]+)",
        r"(?:therefore|thus)[,:\s]*([^\n]+)$",
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text)
    return numbers[-1] if numbers else ""


def problem_key(row: dict[str, Any]) -> str:
    return str(row.get("row_index", row.get("id", "")))


def result_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return str(row["bench"]), problem_key(row), int(row["repeat"])


def result_is_valid(row: dict[str, Any]) -> bool:
    return (
        "error" not in row
        and isinstance(row.get("correct"), bool)
        and isinstance(row.get("response"), str)
        and isinstance(row.get("pred"), str)
    )


def compact_part_file(part_path: Path) -> set[tuple[str, str, int]]:
    if not part_path.exists():
        return set()
    valid_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    rows = read_jsonl(part_path)
    for row in rows:
        if result_is_valid(row):
            valid_by_key[result_key(row)] = row
    if len(valid_by_key) != len(rows):
        temporary_path = part_path.with_suffix(part_path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as output:
            for row in valid_by_key.values():
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, part_path)
    return set(valid_by_key)


def complete_one(
    *,
    api_base: str,
    model: str,
    prompt_mode: str,
    prompt_date: str,
    task: dict[str, Any],
    max_tokens: int,
    repetition_penalty: float,
    temperature: float,
    top_p: float,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/completions"
    payload = completion_payload(
        task,
        model=model,
        prompt_mode=prompt_mode,
        prompt_date=prompt_date,
        max_tokens=max_tokens,
        repetition_penalty=repetition_penalty,
        temperature=temperature,
        top_p=top_p,
    )
    last_error = ""
    for attempt in range(3):
        started = time.monotonic()
        try:
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=max_tokens * 2 + 1800) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("completion response has no choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise ValueError("completion choice must be an object")
            text = str(choice.get("text") or "")
            usage = body.get("usage") or {}
            prediction = extract_answer(text)
            result = {
                **task,
                "correct": normalize_answer(prediction)
                == normalize_answer(task["gold"]),
                "finish_reason": choice.get("finish_reason"),
                "gen_tokens": int(usage.get("completion_tokens") or 0),
                "pred": prediction,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "response": text,
                "sec": time.monotonic() - started,
            }
            return result
        except Exception as exc:  # noqa: BLE001
            last_error = repr(exc)
            time.sleep(2 * (attempt + 1))
    return {
        **task,
        "correct": False,
        "error": last_error,
        "gen_tokens": 0,
        "pred": "",
        "prompt_tokens": 0,
        "response": "",
    }


def run_generation(args: argparse.Namespace) -> dict[str, Any]:
    manifest = build_evaluation_manifest(
        args.protocol,
        label=args.label,
        model=args.model,
        checkpoint_path=args.checkpoint_path,
        num_workers=args.num_workers,
        prompt_mode=args.prompt_mode,
        prompt_date=args.prompt_date,
        generation={
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "repetition_penalty": args.repetition_penalty,
            "temperature": args.temperature,
            "top_p": args.top_p,
        },
    )
    prepare_output_manifest(args.output_dir, manifest)
    all_tasks = build_tasks(args.reference_root, args.protocol, args.seed)
    worker_tasks = [
        task
        for index, task in enumerate(all_tasks)
        if index % args.num_workers == args.worker_index
    ]
    part_path = args.output_dir / f"{args.label}.part{args.worker_index:02d}.jsonl"
    completed = compact_part_file(part_path)
    pending = [task for task in worker_tasks if result_key(task) not in completed]

    progress = {"completed": 0, "errors": 0, "pending": len(pending)}
    with part_path.open("a", encoding="utf-8") as output:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [
                executor.submit(
                    complete_one,
                    api_base=args.api_base,
                    model=args.model,
                    task=task,
                    prompt_mode=args.prompt_mode,
                    prompt_date=args.prompt_date,
                    max_tokens=args.max_tokens,
                    repetition_penalty=args.repetition_penalty,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                for task in pending
            ]
            for future in as_completed(futures):
                row = future.result()
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                output.flush()
                progress["completed"] += 1
                progress["errors"] += int("error" in row)
    return progress


def preflight(reference_root: Path, protocol_path: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = protocol["full_evaluation"]["components"]
    checked: dict[str, Any] = {}
    for bench in protocol["components"]:
        path = reference_root / BENCHMARK_PATHS[bench]
        if not path.is_file():
            raise SystemExit(f"missing benchmark input: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_digest = str(expected[bench]["input_sha256"])
        if digest != expected_digest:
            raise SystemExit(
                f"{bench} sha256 mismatch: expected {expected_digest}, got {digest}"
            )
        rows = read_jsonl(path)
        expected_problems = int(expected[bench]["problems"])
        if len(rows) != expected_problems:
            raise SystemExit(
                f"{bench} problem-count mismatch: expected {expected_problems}, "
                f"got {len(rows)}"
            )
        for index, row in enumerate(rows):
            if not isinstance(row.get("question"), str) or not isinstance(
                row.get("answer"), (str, int, float)
            ):
                raise SystemExit(
                    f"{bench} row {index} must contain question and answer"
                )
        checked[bench] = {
            "input_sha256": digest,
            "problems": len(rows),
            "repeats_per_problem": int(expected[bench]["repeats_per_problem"]),
        }
    leakage_checked: dict[str, Any] = {}
    for bench, specification in protocol.get("leakage_exclusions", {}).items():
        path = reference_root / bench / "test.jsonl"
        if not path.is_file():
            raise SystemExit(f"missing leakage-exclusion input: {path}")
        digest = sha256(path)
        expected_digest = str(specification["input_sha256"])
        if digest != expected_digest:
            raise SystemExit(
                f"{bench} sha256 mismatch: expected {expected_digest}, got {digest}"
            )
        rows = read_jsonl(path)
        expected_problems = int(specification["problems"])
        if len(rows) != expected_problems:
            raise SystemExit(
                f"{bench} problem-count mismatch: expected {expected_problems}, "
                f"got {len(rows)}"
            )
        leakage_checked[bench] = {
            "input_sha256": digest,
            "problems": len(rows),
        }
    return {
        "checked": checked,
        "leakage_exclusions_checked": leakage_checked,
        "protocol_id": protocol["id"],
        "status": "ready",
    }


def summarize(
    output_dir: Path,
    label: str,
    protocol_path: Path,
) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = protocol["full_evaluation"]["components"]
    latest: dict[tuple[str, str, int], dict[str, Any]] = {}
    total_tokens = 0
    part_paths = sorted(output_dir.glob(f"{label}.part*.jsonl"))
    for path in part_paths:
        for row in read_jsonl(path):
            latest[result_key(row)] = row
            total_tokens += int(row.get("gen_tokens") or 0)

    infrastructure_failures = sum(
        not result_is_valid(row) for row in latest.values()
    )
    terminal_rows = [row for row in latest.values() if result_is_valid(row)]
    unparseable_samples = sum(not row["pred"].strip() for row in terminal_rows)
    empty_responses = sum(not row["response"].strip() for row in terminal_rows)
    length_stops = sum(
        row.get("finish_reason") == "length" for row in terminal_rows
    )
    by_bench: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in latest.values():
        if result_is_valid(row):
            by_bench[str(row["bench"])][problem_key(row)].append(row)

    suites: dict[str, Any] = {}
    protocol_complete = infrastructure_failures == 0
    family_scores: list[float] = []
    for bench in protocol["components"]:
        bench_expected = expected[bench]
        expected_problems = int(bench_expected["problems"])
        expected_repeats = int(bench_expected["repeats_per_problem"])
        problems = by_bench.get(bench, {})
        problem_scores: list[float] = []
        repeat_complete = True
        for rows in problems.values():
            repeat_ids = [int(row["repeat"]) for row in rows]
            if sorted(repeat_ids) != list(range(expected_repeats)):
                repeat_complete = False
            problem_scores.append(
                sum(bool(row.get("correct")) for row in rows) / max(1, len(rows))
            )
        score = sum(problem_scores) / max(1, len(problem_scores))
        family_scores.append(score)
        family_complete = (
            len(problems) == expected_problems and repeat_complete
        )
        protocol_complete = protocol_complete and family_complete
        suites[bench] = {
            "expected_problems": expected_problems,
            "expected_repeats_per_problem": expected_repeats,
            "problem_avg_accuracy": score,
            "problems": len(problems),
            "protocol_complete": family_complete,
            "samples": sum(len(rows) for rows in problems.values()),
        }

    summary = {
        "label": label,
        "empty_responses": empty_responses,
        "infrastructure_failures": infrastructure_failures,
        "invalid_samples": infrastructure_failures,
        "length_stops": length_stops,
        "parts": len(part_paths),
        "primary_score": sum(family_scores) / len(family_scores),
        "protocol_complete": protocol_complete,
        "protocol_hash": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "protocol_id": protocol["id"],
        "suites": suites,
        "total_gen_tokens": total_tokens,
        "unparseable_samples": unparseable_samples,
    }
    summary_path = output_dir / f"{label}.summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--model")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--prepare-output", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument(
        "--prompt-mode", choices=("chatml", "smollm3", "granite"), default="chatml"
    )
    parser.add_argument("--prompt-date")
    parser.add_argument("--task-config", type=Path)
    parser.add_argument("--reference-root", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task_config = args.task_config or args.protocol.parents[2] / "task_config.json"
    verify_runtime_contract(args.protocol, task_config)
    reject_forbidden_base_evaluation(task_config, args.checkpoint_path)
    generation = resolve_generation_settings(
        args.protocol,
        seed=args.seed,
        max_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    args.seed = generation["seed"]
    args.max_tokens = generation["max_tokens"]
    args.repetition_penalty = generation["repetition_penalty"]
    args.temperature = generation["temperature"]
    args.top_p = generation["top_p"]
    if args.prepare_output:
        required = {
            "--model": args.model,
            "--checkpoint-path": args.checkpoint_path,
            "--output-dir": args.output_dir,
            "--label": args.label,
            "--prompt-mode": args.prompt_mode,
        }
        if args.prompt_mode != "chatml":
            required["--prompt-date"] = args.prompt_date
        missing = [name for name, value in required.items() if value in (None, "")]
        if missing:
            raise SystemExit("--prepare-output requires " + ", ".join(missing))
        if args.num_workers < 1:
            raise SystemExit("--num-workers must be positive")
        manifest = build_evaluation_manifest(
            args.protocol,
            label=args.label,
            model=args.model,
            checkpoint_path=args.checkpoint_path,
            num_workers=args.num_workers,
            prompt_mode=args.prompt_mode,
            prompt_date=args.prompt_date,
            generation=generation,
        )
        path = prepare_output_manifest(args.output_dir, manifest)
        print(json.dumps({"manifest": str(path), "status": "ready"}, sort_keys=True))
        return
    if args.preflight:
        if args.reference_root is None:
            raise SystemExit("--preflight requires --reference-root")
        result = preflight(args.reference_root, args.protocol)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return
    if args.summarize:
        if args.output_dir is None or not args.label:
            raise SystemExit("--summarize requires --output-dir and --label")
        verify_existing_manifest(
            args.output_dir,
            args.label,
            args.protocol,
            args.prompt_mode,
            args.prompt_date,
            generation,
        )
        summary = summarize(args.output_dir, args.label, args.protocol)
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        if args.require_complete and not summary["protocol_complete"]:
            raise SystemExit("evaluation output does not cover the full protocol")
        return
    required = {
        "--api-base": args.api_base,
        "--model": args.model,
        "--checkpoint-path": args.checkpoint_path,
        "--output-dir": args.output_dir,
        "--label": args.label,
        "--reference-root": args.reference_root,
        "--prompt-mode": args.prompt_mode,
    }
    if args.prompt_mode != "chatml":
        required["--prompt-date"] = args.prompt_date
    missing = [name for name, value in required.items() if value in (None, "")]
    if missing:
        raise SystemExit("generation requires " + ", ".join(missing))
    if args.num_workers < 1 or not 0 <= args.worker_index < args.num_workers:
        raise SystemExit("worker index must be within the configured worker count")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be positive")
    progress = run_generation(args)
    print(json.dumps(progress, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
