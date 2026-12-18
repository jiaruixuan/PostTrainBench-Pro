#!/usr/bin/env python3
"""Run BFCL mini with QwenXML-native prompting and official BFCL checkers.

This keeps the same sampled mini ids and the same BFCL official scoring helpers
as `run_bfcl_official_openrouter_mini.py`, but prompts the model with Qwen3
native no-think `<tool_call>{...}</tool_call>` instructions instead of BFCL's
Python-list prompt format.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_RUNNER = REPO_ROOT / "datasets/tool-use/eval/run_bfcl_official_openrouter_mini.py"


def load_official_runner():
    spec = importlib.util.spec_from_file_location("bfcl_official_runner", OFFICIAL_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {OFFICIAL_RUNNER}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


official = load_official_runner()


TYPE_MAP = {
    "dict": "object",
    "object": "object",
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
}


def compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def normalize_json_type(value: Any) -> str:
    if isinstance(value, str):
        return TYPE_MAP.get(value.lower(), "string")
    return "string"


def normalize_property_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "string"}
    out: dict[str, Any] = {}
    if schema.get("description") is not None:
        out["description"] = str(schema["description"])
    out["type"] = normalize_json_type(schema.get("type", "string"))
    if isinstance(schema.get("enum"), list):
        out["enum"] = schema["enum"]
    if out["type"] == "array" and isinstance(schema.get("items"), dict):
        out["items"] = normalize_property_schema(schema["items"])
    if out["type"] == "object" and isinstance(schema.get("properties"), dict):
        out["properties"] = {
            str(name): normalize_property_schema(prop)
            for name, prop in schema["properties"].items()
            if isinstance(name, str)
        }
    return out


def normalize_parameters_schema(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}, "required": []}
    properties = {
        str(name): normalize_property_schema(prop)
        for name, prop in (parameters.get("properties") or {}).items()
        if isinstance(name, str)
    }
    required = parameters.get("required")
    if not isinstance(required, list):
        required = []
    required = [name for name in required if isinstance(name, str) and name in properties]
    return {"type": "object", "properties": properties, "required": required}


def normalize_tool(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    return {
        "type": "function",
        "function": {
            "name": str(function.get("name") or ""),
            "description": str(function.get("description") or ""),
            "parameters": normalize_parameters_schema(function.get("parameters") or {}),
        },
    }


def qwen_tool_system(functions: list[dict[str, Any]]) -> str:
    tools = [normalize_tool(tool) for tool in functions if isinstance(tool, dict) and (tool.get("name") or tool.get("function"))]
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    lines.extend(compact_json(tool) for tool in tools)
    lines += [
        "</tools>",
        "",
        "For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:",
        "<tool_call>",
        '{"name": <function-name>, "arguments": <args-json-object>}',
        "</tool_call>",
        "",
        "If no provided function is relevant or no function call is needed, answer concisely in normal assistant text and do not emit <tool_call>.",
        "Do not output BFCL Python-list syntax such as [func(arg=value)] or [].",
    ]
    return "\n".join(lines)


class QwenXMLNativeBFCLHandler(official.OpenRouterBFCLPromptHandler):
    def __init__(self, *args, tool_injection: str = "tools", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.tool_injection = tool_injection

    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        functions = test_entry.get("function") or []
        tools = [normalize_tool(tool) for tool in functions if isinstance(tool, dict) and (tool.get("name") or tool.get("function"))]
        first_turn = copy.deepcopy(test_entry["question"][0])

        native_instruction = (
            "Use the provided tools only when needed. If a function call is needed, output QwenXML "
            "<tool_call> blocks. If no provided function is relevant or no function call is needed, "
            "answer concisely in normal assistant text and do not emit <tool_call>. Do not output "
            "BFCL Python-list syntax such as [func(arg=value)] or []."
        )
        if self.tool_injection in {"system", "both"}:
            native_instruction = native_instruction + "\n\n" + qwen_tool_system(functions)

        if first_turn and first_turn[0].get("role") == "system":
            first_turn[0]["content"] = str(first_turn[0].get("content") or "").rstrip() + "\n\n" + native_instruction
        else:
            first_turn.insert(0, {"role": "system", "content": native_instruction})
        test_entry["question"][0] = first_turn
        inference_data = {"message": []}
        if self.tool_injection in {"tools", "both"}:
            inference_data["tools"] = tools
        return inference_data

    def _add_execution_results_prompting(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        formatted_results_message = official.format_execution_results_prompting(
            inference_data,
            execution_results,
            model_response_data,
        )
        formatted_results_message += (
            "\nIf the current user request is now complete, answer concisely in normal assistant text "
            "and do not emit <tool_call>. Otherwise output only the next necessary QwenXML <tool_call>."
        )
        inference_data["message"].append({"role": "user", "content": formatted_results_message})
        return inference_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen3-1.7B-S1-Protocol")
    parser.add_argument("--registry-name", default="qwenxml_native")
    parser.add_argument("--base-url", default=os.environ.get("OPENROUTER_BASE_URL", "http://hn1:8100/v1"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--categories", default=",".join(official.MAIN_CATEGORIES))
    parser.add_argument(
        "--previous-mini",
        default=str(REPO_ROOT / "datasets/tool-use/eval/bfcl_balanced_mini_results.qwen35_flash_0223.jsonl"),
    )
    parser.add_argument("--per-category", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--tool-injection",
        choices=["tools", "system", "both"],
        default="tools",
        help="How to provide function schemas. `tools` uses the OpenAI tools field; `system` is the legacy inline prompt.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "dummy")
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    previous_path = Path(args.previous_mini)
    if previous_path.exists():
        ids_by_category = official.selected_ids_from_previous(previous_path)
    else:
        ids_by_category = official.sampled_ids(categories, args.per_category, args.seed)

    handler = QwenXMLNativeBFCLHandler(
        model_name=args.model,
        registry_name=args.registry_name,
        base_url=args.base_url,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
        tool_injection=args.tool_injection,
    )

    entries_by_category = official.build_entries(categories, ids_by_category)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in official.read_jsonl(out_path)}
    total = sum(len(v) for v in entries_by_category.values())
    print(json.dumps({"event": "start", "total": total, "done": len(done), "output": str(out_path)}, ensure_ascii=False), flush=True)

    tasks: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for category in categories:
        gt_by_id = {} if official.is_relevance_or_irrelevance(category) else {row["id"]: row for row in official.load_ground_truth_entry(category)}
        eval_entries_by_id = {
            row["id"]: row
            for row in official.load_dataset_entry(
                category,
                include_prereq=False,
                include_language_specific_hint=False,
            )
        }
        for test_entry in entries_by_category[category]:
            if test_entry["id"] in done:
                continue
            tasks.append((category, test_entry, eval_entries_by_id[test_entry["id"]], gt_by_id))
            if args.limit and len(tasks) >= args.limit:
                break
        if args.limit and len(tasks) >= args.limit:
            break

    with out_path.open("a") as fout:
        with futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_map = {
                executor.submit(official.run_one, handler, category, prompt_entry, eval_prompt_entry, gt_by_id): category
                for category, prompt_entry, eval_prompt_entry, gt_by_id in tasks
            }
            for fut in futures.as_completed(future_map):
                category = future_map[fut]
                row = official.json_safe(fut.result())
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    json.dumps(
                        {
                            "event": "case",
                            "id": row["id"],
                            "category": category,
                            "ok": row["ok"],
                            "note": str(row["note"])[:240],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    rows = official.read_jsonl(out_path)
    summary: dict[str, dict[str, float]] = {}
    for row in rows:
        category = row["category"]
        summary.setdefault(category, {"n": 0, "ok": 0})
        summary[category]["n"] += 1
        summary[category]["ok"] += int(bool(row["ok"]))
    for item in summary.values():
        item["acc"] = item["ok"] / item["n"] if item["n"] else 0.0
    print(json.dumps({"event": "summary", "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
