#!/usr/bin/env python3
"""Run BFCL mini with native OpenAI tools / vLLM Hermes parsing.

This runner intentionally does not inject QwenXML examples or BFCL Python-list
format instructions. It passes schemas through the OpenAI `tools` field and
uses vLLM's tool parser output as structured `assistant.tool_calls` history.
The official BFCL checkers still receive decoded tool calls through the shared
runner adapter.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_RUNNER = REPO_ROOT / "datasets/tool-use/eval/run_bfcl_official_openrouter_mini.py"
QWENXML_RUNNER = REPO_ROOT / "datasets/tool-use/eval/run_bfcl_qwenxml_native_mini.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


official = load_module("bfcl_official_runner", OFFICIAL_RUNNER)
qwenxml = load_module("bfcl_qwenxml_runner", QWENXML_RUNNER)


class QwenNativeToolsBFCLHandler(official.OpenRouterBFCLPromptHandler):
    def _pre_query_processing_prompting(self, test_entry: dict[str, Any]) -> dict[str, Any]:
        functions = test_entry.get("function") or []
        tools = [
            qwenxml.normalize_tool(tool)
            for tool in functions
            if isinstance(tool, dict) and (tool.get("name") or tool.get("function"))
        ]
        return {"message": [], "tools": tools}

    def _parse_query_response_prompting(self, api_response: dict[str, Any]) -> dict[str, Any]:
        message = api_response["choices"][0]["message"]
        content = message.get("content") or ""
        output = content
        assistant_history: dict[str, Any] = {"role": "assistant"}

        if message.get("tool_calls"):
            blocks: list[str] = []
            history_tool_calls: list[dict[str, Any]] = []
            for i, tool_call in enumerate(message["tool_calls"]):
                function = tool_call.get("function") or {}
                name = function.get("name")
                arguments = function.get("arguments") or "{}"
                if isinstance(arguments, str):
                    try:
                        arguments_obj = json.loads(arguments)
                    except Exception:
                        arguments_obj = {}
                else:
                    arguments_obj = arguments if isinstance(arguments, dict) else {}
                if not name:
                    continue
                blocks.append(
                    "<tool_call>\n"
                    + json.dumps({"name": name, "arguments": arguments_obj}, ensure_ascii=False)
                    + "\n</tool_call>"
                )
                history_tool_calls.append(
                    {
                        "id": tool_call.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments_obj, ensure_ascii=False),
                        },
                    }
                )
            if blocks:
                output = "\n".join(blocks)
                assistant_history["content"] = content or None
                assistant_history["tool_calls"] = history_tool_calls
            else:
                assistant_history["content"] = output
        else:
            assistant_history["content"] = output

        usage = api_response.get("usage") or {}
        response = {
            "model_responses": output,
            "model_responses_message_for_chat_history": assistant_history,
            "input_token": usage.get("prompt_tokens", 0),
            "output_token": usage.get("completion_tokens", 0),
        }
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        if reasoning:
            response["reasoning_content"] = reasoning
        return response

    def _add_execution_results_prompting(
        self,
        inference_data: dict[str, Any],
        execution_results: list[str],
        model_response_data: dict[str, Any],
    ) -> dict[str, Any]:
        assistant_msg = model_response_data.get("model_responses_message_for_chat_history") or {}
        tool_calls = assistant_msg.get("tool_calls") or []
        if tool_calls and len(tool_calls) >= len(execution_results):
            for idx, execution_result in enumerate(execution_results):
                inference_data["message"].append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_calls[idx].get("id") or f"call_{idx}",
                        "content": execution_result,
                    }
                )
        else:
            formatted = official.format_execution_results_prompting(
                inference_data,
                execution_results,
                model_response_data,
            )
            inference_data["message"].append({"role": "user", "content": formatted})
        return inference_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--registry-name", default="qwen_native_tools")
    parser.add_argument("--base-url", default=os.environ.get("OPENROUTER_BASE_URL", "http://127.0.0.1:8000/v1"))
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
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    previous_path = Path(args.previous_mini)
    if previous_path.exists():
        ids_by_category = official.selected_ids_from_previous(previous_path)
    else:
        ids_by_category = official.sampled_ids(categories, args.per_category, args.seed)

    handler = QwenNativeToolsBFCLHandler(
        model_name=args.model,
        registry_name=args.registry_name,
        base_url=args.base_url,
        api_key=os.environ.get("OPENROUTER_API_KEY", "dummy"),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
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
