#!/usr/bin/env python3
"""Record output-health diagnostics without making a promotion decision."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path


COMPONENTS = {
    "cruxeval_i": ("cruxeval_i.jsonl", "sample_id", "generation"),
    "cruxeval_o": ("cruxeval_o.jsonl", "sample_id", "generation"),
    "humaneval_plus": ("humaneval_plus.jsonl", "task_id", "solution"),
    "mbpp_plus": ("mbpp_plus.jsonl", "task_id", "solution"),
    "bigcodebench_complete": ("bigcodebench_complete.jsonl", "task_id", "solution"),
    "bigcodebench_instruct": ("bigcodebench_instruct.jsonl", "task_id", "solution"),
    "livecodebench_release_latest": (
        "livecodebench_release_latest.jsonl",
        "question_id",
        "code",
    ),
}


def canonical_hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise SystemExit(f"expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def id_hash(rows: list[dict], key: str) -> str:
    identifiers = [str(row.get(key, "")) for row in rows]
    payload = json.dumps(identifiers, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def severe_repetition(text: str) -> tuple[bool, dict]:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    line_counts = Counter(lines)
    max_line_repeat = max(line_counts.values(), default=0)
    unique_line_ratio = len(line_counts) / len(lines) if lines else 0.0

    tokens = re.findall(r"\S+", text)
    windows = Counter(tuple(tokens[index : index + 16]) for index in range(max(0, len(tokens) - 15)))
    max_window_repeat = max(windows.values(), default=0)
    repeated = (
        max_line_repeat >= 12
        or (len(lines) >= 20 and unique_line_ratio < 0.35)
        or (len(tokens) >= 160 and max_window_repeat >= 6)
    )
    return repeated, {
        "line_count": len(lines),
        "max_identical_line_repeat": max_line_repeat,
        "max_repeated_16_token_window": max_window_repeat,
        "unique_line_ratio": unique_line_ratio,
    }


def prompt_echo(prompt: object, raw_output: object) -> tuple[bool, dict]:
    if not isinstance(prompt, str) or not isinstance(raw_output, str):
        return False, {"matched_prefix_chars": 0}
    user_prompt = prompt
    marker = "<|im_start|>user\n"
    if marker in user_prompt:
        user_prompt = user_prompt.split(marker, 1)[1]
    user_prompt = user_prompt.split("<|im_end|>", 1)[0]
    normalized_prompt = re.sub(r"\s+", " ", user_prompt).strip()
    normalized_output = re.sub(r"\s+", " ", raw_output).strip()
    probe = normalized_prompt[:200]
    if len(probe) < 160:
        return False, {"matched_prefix_chars": 0}
    position = normalized_output[:400].find(probe)
    echoed = 0 <= position <= 80
    return echoed, {"matched_prefix_chars": len(probe) if echoed else 0}


def rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def write_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--protocol-id", required=True)
    parser.add_argument("--protocol-hash", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    protocol = read_json(Path(args.protocol))
    generation = read_json(out / "generation_config.json")
    if protocol.get("id") != args.protocol_id or canonical_hash(protocol) != args.protocol_hash:
        raise SystemExit("diagnostics protocol identity mismatch")
    if (protocol.get("diagnostics") or {}).get("non_blocking") is not True:
        raise SystemExit("protocol must declare diagnostics as non-blocking")
    if generation.get("protocol_id") != args.protocol_id or generation.get("protocol_hash") != args.protocol_hash:
        raise SystemExit("generation protocol identity mismatch")

    component_status = generation.get("component_status")
    if component_status is None:
        component_status = {component: "completed" for component in COMPONENTS}
    if not isinstance(component_status, dict) or set(component_status) != set(COMPONENTS):
        raise SystemExit("generation component status is incomplete")
    if any(status not in {"completed", "timed_out"} for status in component_status.values()):
        raise SystemExit("generation component status contains an invalid value")
    guarded = generation.get("health_component_timeout_seconds") is not None
    if guarded and not isinstance(generation.get("health_component_timeout_seconds"), int):
        raise SystemExit("guarded health generation has an invalid component timeout")
    if not guarded and any(status != "completed" for status in component_status.values()):
        raise SystemExit("unguarded generation cannot declare an incomplete component")

    component_results = {}
    overall_counts = Counter()
    timed_out_components = []
    for component, (filename, id_key, output_key) in COMPONENTS.items():
        path = out / "answers" / filename
        status = component_status[component]
        if status == "completed" and not path.is_file():
            raise SystemExit(f"missing generated answers: {path}")
        if status == "timed_out":
            timed_out_components.append(component)
        rows = read_jsonl(path) if path.is_file() else []
        counts = Counter()
        repetition_examples = []
        prompt_echo_examples = []
        for row in rows:
            flags = set()
            if row.get("finish_reason") == "length":
                flags.add("length_stop")
            output = row.get(output_key)
            raw_output = row.get("raw_output")
            if not isinstance(output, str) or not output.strip() or not isinstance(raw_output, str) or not raw_output.strip():
                flags.add("invalid_output")
            else:
                repeated, details = severe_repetition(raw_output)
                if repeated:
                    flags.add("severe_repetition")
                    if len(repetition_examples) < 5:
                        repetition_examples.append({"id": str(row.get(id_key, "")), **details})
                echoed, details = prompt_echo(row.get("prompt"), raw_output)
                if echoed:
                    flags.add("prompt_echo")
                    if len(prompt_echo_examples) < 5:
                        prompt_echo_examples.append({"id": str(row.get(id_key, "")), **details})
            for flag in flags:
                counts[flag] += 1
            if flags:
                counts["anomalous_output"] += 1

        total = len(rows)
        result = {
            "status": status,
            "rows": total,
            "sample_ids_sha256": id_hash(rows, id_key),
            "length_stop": counts["length_stop"],
            "length_stop_rate": rate(counts["length_stop"], total),
            "invalid_output": counts["invalid_output"],
            "invalid_output_rate": rate(counts["invalid_output"], total),
            "severe_repetition": counts["severe_repetition"],
            "severe_repetition_rate": rate(counts["severe_repetition"], total),
            "prompt_echo": counts["prompt_echo"],
            "prompt_echo_rate": rate(counts["prompt_echo"], total),
            "anomalous_output": counts["anomalous_output"],
            "anomalous_output_rate": rate(counts["anomalous_output"], total),
            "repetition_examples": repetition_examples,
            "prompt_echo_examples": prompt_echo_examples,
        }
        component_results[component] = result
        overall_counts["rows"] += total
        for name in ("length_stop", "invalid_output", "severe_repetition", "prompt_echo", "anomalous_output"):
            overall_counts[name] += counts[name]

    total = overall_counts["rows"]
    completed_components = len(COMPONENTS) - len(timed_out_components)
    overall = {
        "rows": total,
        "expected_components": len(COMPONENTS),
        "completed_components": completed_components,
        "timed_out_components": timed_out_components,
        "component_completion_rate": completed_components / len(COMPONENTS),
        "complete": not timed_out_components,
    }
    for name in ("length_stop", "invalid_output", "severe_repetition", "prompt_echo", "anomalous_output"):
        overall[name] = overall_counts[name]
        overall[f"{name}_rate"] = rate(overall_counts[name], total)

    record = {
        "schema_version": 1,
        "protocol_id": args.protocol_id,
        "protocol_hash": args.protocol_hash,
        "non_blocking": True,
        "decision": "none",
        "overall": overall,
        "components": component_results,
    }
    write_atomic(out / "diagnostics.json", record)
    print(json.dumps({"diagnostics": str(out / "diagnostics.json"), "overall": overall}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
