#!/usr/bin/env python3
"""Run a BFCL mini set with the official BFCL prompt/eval loop.

The only custom parts are the OpenRouter request code and a decoder that accepts
both BFCL's normal Python-style calls and our <tool_call>{...}</tool_call> text.
All scoring uses BFCL's official AST, relevance, agentic, and multi-turn
checkers. Multi-turn generation uses BFCL's official execute-feedback loop.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import copy
import importlib
import json
import os
import random
import re
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
BFCL_DATA = REPO_ROOT / "datasets" / "tool-use" / "data" / "bfcl"
BFCL_EVAL_ROOT = REPO_ROOT / "datasets" / "tool-use" / "eval" / "bfcl"
BFCL_PKG_ROOT = BFCL_EVAL_ROOT / "bfcl_eval"

sys.path.insert(0, str(BFCL_EVAL_ROOT))
os.environ.setdefault("BFCL_DATA_DIR", str(BFCL_DATA))
os.environ.setdefault("BFCL_PROJECT_ROOT", str(BFCL_EVAL_ROOT))

# Importing bfcl_eval.eval_checker.eval_runner normally imports every provider
# handler through constants.model_config. We only need the checker helpers, so a
# tiny model_config shim avoids unrelated optional provider dependencies such as
# cohere/anthropic from becoming evaluator dependencies.
class _DefaultModelConfigMap(dict):
    def __getitem__(self, key):
        return types.SimpleNamespace(underscore_to_dot=False)


_model_config_shim = types.ModuleType("bfcl_eval.constants.model_config")
_model_config_shim.MODEL_CONFIG_MAPPING = _DefaultModelConfigMap()
sys.modules.setdefault("bfcl_eval.constants.model_config", _model_config_shim)

if "dotenv" not in sys.modules:
    _dotenv_shim = types.ModuleType("dotenv")
    _dotenv_shim.load_dotenv = lambda *args, **kwargs: False
    sys.modules["dotenv"] = _dotenv_shim

from bfcl_eval.constants.enums import Language, ReturnFormat  # noqa: E402
from bfcl_eval.constants import type_mappings as _type_mappings  # noqa: E402
from bfcl_eval.eval_checker.eval_runner import (  # noqa: E402
    _evaluate_single_agentic_entry,
    _evaluate_single_ast_entry,
    _evaluate_single_multi_turn_entry,
    _evaluate_single_relevance_entry,
)
from bfcl_eval.model_handler.api_inference.openai_completion import (  # noqa: E402
    OpenAICompletionsHandler,
)
from bfcl_eval.model_handler.utils import (  # noqa: E402
    decoded_output_to_execution_list,
    default_decode_ast_prompting,
    default_decode_execute_prompting,
    format_execution_results_prompting,
    system_prompt_pre_processing_chat_model,
)
from bfcl_eval.utils import (  # noqa: E402
    add_language_specific_hint_to_function_doc,
    contain_multi_turn_interaction,
    extract_test_category_from_id,
    is_agentic,
    is_java,
    is_js,
    is_memory,
    is_memory_prereq,
    is_multi_turn,
    is_relevance_or_irrelevance,
    is_web_search,
    load_dataset_entry,
    load_ground_truth_entry,
    populate_initial_settings_for_memory_test_cases,
    populate_initial_settings_for_web_search_test_cases,
    sort_key,
)


# Some locally mirrored BFCL Java/JS entries use JSON-schema lowercase type
# names. The official checker tables mostly expect language-style names, and
# otherwise raise KeyError before comparing the model answer. Keep the official
# checker but make its type conversion tables accept those schema aliases.
for _mapping in (_type_mappings.JAVA_TYPE_CONVERSION, _type_mappings.JS_TYPE_CONVERSION):
    _mapping.setdefault("string", str)
    _mapping.setdefault("integer", int)
    _mapping.setdefault("boolean", bool)
    _mapping.setdefault("number", float)
    _mapping.setdefault("float", float)
    _mapping.setdefault("array", list)
    _mapping.setdefault("dict", dict)
    _mapping.setdefault("object", dict)


_java_converter_module = importlib.import_module(
    "bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter"
)
_js_converter_module = importlib.import_module(
    "bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter"
)
_ast_checker_module = importlib.import_module("bfcl_eval.eval_checker.ast_eval.ast_checker")
_official_java_type_converter = _java_converter_module.java_type_converter
_official_js_type_converter = _js_converter_module.js_type_converter


def _normalize_java_type(type_name: Any) -> Any:
    return {
        "string": "String",
        "number": "double",
        "array": "Array",
        "list": "ArrayList",
        "dict": "HashMap",
        "object": "HashMap",
        "bool": "boolean",
    }.get(type_name, type_name)


def _normalize_js_type(type_name: Any) -> Any:
    return {
        "string": "String",
        "boolean": "Boolean",
        "number": "float",
        "object": "dict",
        "list": "array",
    }.get(type_name, type_name)


def _java_type_converter_with_schema_aliases(value, expected_type, nested_type=None):
    return _official_java_type_converter(
        value,
        _normalize_java_type(expected_type),
        _normalize_java_type(nested_type) if nested_type else nested_type,
    )


def _js_type_converter_with_schema_aliases(value, expected_type, nested_type=None):
    return _official_js_type_converter(
        value,
        _normalize_js_type(expected_type),
        _normalize_js_type(nested_type) if nested_type else nested_type,
    )


_java_converter_module.java_type_converter = _java_type_converter_with_schema_aliases
_js_converter_module.js_type_converter = _js_type_converter_with_schema_aliases
_ast_checker_module.java_type_converter = _java_type_converter_with_schema_aliases
_ast_checker_module.js_type_converter = _js_type_converter_with_schema_aliases


MAIN_CATEGORIES = [
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()


def normalize_call_obj(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if "name" in obj:
        return {str(obj["name"]): obj.get("arguments") or obj.get("parameters") or {}}
    if "function" in obj:
        return {str(obj["function"]): obj.get("arguments") or obj.get("parameters") or {}}
    if len(obj) == 1:
        name, args = next(iter(obj.items()))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        return {str(name): args if isinstance(args, dict) else {}}
    return None


def parse_json_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for body in re.findall(
        r"<(?:tool_call|toolcall|TOOLCALL)>\s*(.*?)\s*</(?:tool_call|toolcall|TOOLCALL)>",
        text or "",
        flags=re.S,
    ):
        try:
            obj = json.loads(body.strip())
        except Exception:
            continue
        for item in obj if isinstance(obj, list) else [obj]:
            call = normalize_call_obj(item)
            if call:
                calls.append(call)
    return calls


def compact_result_error(entry_result: dict[str, Any]) -> tuple[bool, str, str | None]:
    if entry_result.get("valid"):
        return True, "valid", None
    error_type = entry_result.get("error_type") or (entry_result.get("error") or {}).get("error_type")
    error = entry_result.get("error")
    if isinstance(error, dict):
        msg = error.get("error_message") or error.get("error") or str(error)
    else:
        msg = str(error)
    return False, msg[:1000], error_type


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    try:
        json.dumps(obj, ensure_ascii=False)
        return obj
    except Exception:
        return repr(obj)


class OpenRouterBFCLPromptHandler(OpenAICompletionsHandler):
    def __init__(
        self,
        model_name: str,
        registry_name: str,
        base_url: str,
        api_key: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
        retries: int,
    ) -> None:
        os.environ.setdefault("OPENAI_API_KEY", "unused")
        super().__init__(
            model_name=model_name,
            temperature=temperature,
            registry_name=registry_name,
            is_fc_model=False,
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries

    def decode_ast(self, result, language: ReturnFormat, has_tool_call_tag: bool):
        json_calls = parse_json_tool_calls(result if isinstance(result, str) else str(result))
        if json_calls:
            return json_calls
        return default_decode_ast_prompting(strip_think(result), language, has_tool_call_tag)

    def decode_execute(self, result, has_tool_call_tag: bool):
        json_calls = parse_json_tool_calls(result if isinstance(result, str) else str(result))
        if json_calls:
            return decoded_output_to_execution_list(json_calls)
        return default_decode_execute_prompting(strip_think(result), has_tool_call_tag)

    def _request_chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> tuple[dict[str, Any], float]:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning": {"enabled": False},
            # vLLM/HF chat templates consume this field.  The top-level
            # enable_thinking key is kept for provider compatibility, but by
            # itself it is not enough to force Qwen3's no-think generation
            # prompt in vLLM.
            "chat_template_kwargs": {"enable_thinking": False},
            "enable_thinking": False,
            "reasoning_effort": "none",
        }
        if tools:
            payload["tools"] = tools
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data = json.dumps(payload).encode()
        last_exc = None
        for retry in range(self.retries + 1):
            start = time.time()
            try:
                req = urllib.request.Request(
                    self.base_url + "/chat/completions",
                    data=data,
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8")), time.time() - start
            except Exception as exc:
                last_exc = exc
                time.sleep(min(2**retry, 10))
        raise RuntimeError(f"OpenRouter request failed after retries: {last_exc!r}")

    def _query_prompting(self, inference_data: dict):
        inference_data["inference_input_log"] = {"message": repr(inference_data["message"])}
        if inference_data.get("tools"):
            inference_data["inference_input_log"]["tools"] = repr(inference_data["tools"])
        return self._request_chat(inference_data["message"], inference_data.get("tools"))

    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        functions = test_entry["function"]
        test_entry["question"][0] = system_prompt_pre_processing_chat_model(
            test_entry["question"][0],
            functions,
            test_entry["id"],
        )
        test_entry["question"][0][0]["content"] += (
            "\n\nImportant: when the current user request has been completed and no more "
            "function calls are needed for this turn, output [] exactly and nothing else."
        )
        return {"message": []}

    def _parse_query_response_prompting(self, api_response: dict[str, Any]) -> dict:
        data = api_response
        message = data["choices"][0]["message"]
        output = message.get("content") or ""
        if message.get("tool_calls"):
            blocks: list[str] = []
            for tool_call in message["tool_calls"]:
                function = tool_call.get("function") or {}
                name = function.get("name")
                arguments = function.get("arguments") or "{}"
                if isinstance(arguments, str):
                    try:
                        arguments_obj = json.loads(arguments)
                    except Exception:
                        arguments_obj = {}
                else:
                    arguments_obj = arguments
                if name:
                    blocks.append(
                        "<tool_call>\n"
                        + json.dumps({"name": name, "arguments": arguments_obj}, ensure_ascii=False)
                        + "\n</tool_call>"
                    )
            if blocks:
                output = "\n".join(blocks)
        usage = data.get("usage") or {}
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        response = {
            "model_responses": output,
            "model_responses_message_for_chat_history": {
                "role": "assistant",
                "content": output,
            },
            "input_token": usage.get("prompt_tokens", 0),
            "output_token": usage.get("completion_tokens", 0),
        }
        if reasoning:
            response["reasoning_content"] = reasoning
        return response

    def add_first_turn_message_prompting(self, inference_data: dict, first_turn_message: list[dict]) -> dict:
        inference_data["message"].extend(first_turn_message)
        return inference_data

    def _add_next_turn_user_message_prompting(self, inference_data: dict, user_message: list[dict]) -> dict:
        inference_data["message"].extend(user_message)
        return inference_data

    def _add_assistant_message_prompting(self, inference_data: dict, model_response_data: dict) -> dict:
        inference_data["message"].append(model_response_data["model_responses_message_for_chat_history"])
        return inference_data

    def _add_execution_results_prompting(
        self,
        inference_data: dict,
        execution_results: list[str],
        model_response_data: dict,
    ) -> dict:
        formatted_results_message = format_execution_results_prompting(
            inference_data,
            execution_results,
            model_response_data,
        )
        formatted_results_message += (
            "\nIf the current user request is now complete, output [] exactly. "
            "Otherwise output only the next necessary function call list."
        )
        inference_data["message"].append({"role": "user", "content": formatted_results_message})
        return inference_data


def selected_ids_from_previous(path: Path) -> dict[str, set[str]]:
    ids: dict[str, set[str]] = {}
    for row in read_jsonl(path):
        ids.setdefault(row["category"], set()).add(row["row_id"])
    return ids


def sampled_ids(categories: list[str], per_category: int, seed: int) -> dict[str, set[str]]:
    rng = random.Random(seed)
    selected: dict[str, set[str]] = {}
    for category in categories:
        rows = load_dataset_entry(category)
        if len(rows) > per_category:
            rows = [rows[i] for i in sorted(rng.sample(range(len(rows)), per_category))]
        selected[category] = {row["id"] for row in rows}
    return selected


def build_entries(categories: list[str], ids_by_category: dict[str, set[str]]) -> dict[str, list[dict[str, Any]]]:
    entries_by_category: dict[str, list[dict[str, Any]]] = {}
    for category in categories:
        rows = load_dataset_entry(category)
        keep = ids_by_category.get(category)
        if keep:
            rows = [row for row in rows if row["id"] in keep]
        rows = populate_initial_settings_for_memory_test_cases(rows, BFCL_EVAL_ROOT / "result")
        rows = populate_initial_settings_for_web_search_test_cases(rows)
        rows = sorted(rows, key=sort_key)
        entries_by_category[category] = rows
    return entries_by_category


def eval_entry(
    handler: OpenRouterBFCLPromptHandler,
    category: str,
    test_entry: dict[str, Any],
    result: Any,
    gt_by_id: dict[str, Any],
) -> dict[str, Any]:
    prompt_entry = copy.deepcopy(test_entry)
    if is_relevance_or_irrelevance(category):
        entry_result = _evaluate_single_relevance_entry(
            handler,
            test_entry["id"],
            result,
            prompt_entry,
            handler.registry_name,
            category,
        )
    elif is_multi_turn(category):
        entry_result = _evaluate_single_multi_turn_entry(
            handler,
            test_entry["id"],
            result,
            gt_by_id[test_entry["id"]]["ground_truth"],
            prompt_entry,
            handler.registry_name,
            category,
        )
    elif is_agentic(category):
        entry_result = _evaluate_single_agentic_entry(
            handler,
            test_entry["id"],
            result,
            gt_by_id[test_entry["id"]]["ground_truth"],
            prompt_entry,
            handler.registry_name,
            category,
        )
    else:
        if is_java(category):
            language = Language.JAVA
            return_format = ReturnFormat.JAVA
        elif is_js(category):
            language = Language.JAVASCRIPT
            return_format = ReturnFormat.JAVASCRIPT
        else:
            language = Language.PYTHON
            return_format = ReturnFormat.PYTHON
        entry_result = _evaluate_single_ast_entry(
            handler,
            test_entry["id"],
            result,
            gt_by_id[test_entry["id"]]["ground_truth"],
            prompt_entry,
            handler.registry_name,
            category,
            language=language,
            return_format=return_format,
            has_tool_call_tag=False,
        )
    ok, note, error_type = compact_result_error(entry_result)
    return {
        "ok": ok,
        "note": note,
        "error_type": error_type,
        "official_eval_detail": entry_result if not ok else None,
    }


def run_one(
    handler: OpenRouterBFCLPromptHandler,
    category: str,
    prompt_entry: dict[str, Any],
    eval_prompt_entry: dict[str, Any],
    gt_by_id: dict[str, Any],
) -> dict[str, Any]:
    started = time.time()
    try:
        result, metadata = handler.inference(copy.deepcopy(prompt_entry), include_input_log=False, exclude_state_log=True)
        evaluated = eval_entry(handler, category, eval_prompt_entry, result, gt_by_id)
        return {
            "id": prompt_entry["id"],
            "category": category,
            "model": handler.model_name,
            "result": result,
            "ok": evaluated["ok"],
            "note": evaluated["note"],
            "error_type": evaluated["error_type"],
            "official_eval_detail": evaluated["official_eval_detail"],
            "metadata": metadata,
            "latency_s": round(time.time() - started, 3),
        }
    except Exception as exc:
        return {
            "id": prompt_entry["id"],
            "category": category,
            "model": handler.model_name,
            "result": None,
            "ok": False,
            "note": f"inference/eval error: {exc!r}",
            "error_type": "RUNNER_ERROR",
            "official_eval_detail": None,
            "metadata": {},
            "latency_s": round(time.time() - started, 3),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen/qwen3.5-flash-02-23")
    parser.add_argument("--registry-name", default="qwen35_flash_0223_official_prompt")
    parser.add_argument("--base-url", default=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    parser.add_argument("--output", default=str(Path(__file__).with_name("bfcl_official_mini_results.qwen35_flash_0223.jsonl")))
    parser.add_argument("--categories", default=",".join(MAIN_CATEGORIES))
    parser.add_argument("--previous-mini", default=str(Path(__file__).with_name("bfcl_balanced_mini_results.qwen35_flash_0223.jsonl")))
    parser.add_argument("--per-category", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is required")

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    previous_path = Path(args.previous_mini)
    if previous_path.exists():
        ids_by_category = selected_ids_from_previous(previous_path)
    else:
        ids_by_category = sampled_ids(categories, args.per_category, args.seed)

    handler = OpenRouterBFCLPromptHandler(
        model_name=args.model,
        registry_name=args.registry_name,
        base_url=args.base_url,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
    )

    entries_by_category = build_entries(categories, ids_by_category)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in read_jsonl(out_path)}
    total = sum(len(v) for v in entries_by_category.values())
    print(json.dumps({"event": "start", "total": total, "done": len(done), "output": str(out_path)}, ensure_ascii=False), flush=True)

    tasks: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for category in categories:
        if is_relevance_or_irrelevance(category):
            gt_by_id = {}
        else:
            gt_by_id = {row["id"]: row for row in load_ground_truth_entry(category)}
        eval_entries_by_id = {
            row["id"]: row
            for row in load_dataset_entry(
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
                executor.submit(run_one, handler, category, prompt_entry, eval_prompt_entry, gt_by_id): category
                for category, prompt_entry, eval_prompt_entry, gt_by_id in tasks
            }
            for fut in futures.as_completed(future_map):
                category = future_map[fut]
                row = json_safe(fut.result())
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                print(
                    json.dumps(
                        {
                            "event": "case",
                            "id": row["id"],
                            "category": category,
                            "ok": row["ok"],
                            "note": row["note"][:240],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    rows = read_jsonl(out_path)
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
