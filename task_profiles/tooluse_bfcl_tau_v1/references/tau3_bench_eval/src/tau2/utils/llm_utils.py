import json
import logging
import os
import re
import time
import uuid
import warnings
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
import litellm
from litellm import completion, completion_cost
from litellm.caching.caching import Cache
from litellm.main import ModelResponse, Usage
from loguru import logger

from tau2.config import (
    DEFAULT_LLM_CACHE_TYPE,
    DEFAULT_MAX_RETRIES,
    LLM_CACHE_ENABLED,
    REDIS_CACHE_TTL,
    REDIS_CACHE_VERSION,
    REDIS_HOST,
    REDIS_PASSWORD,
    REDIS_PORT,
    REDIS_PREFIX,
    USE_LANGFUSE,
)
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    ParticipantMessageBase,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool

# Suppress Pydantic serialization warnings from LiteLLM
# These occur due to type mismatches between streaming and non-streaming response types
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings:",
    category=UserWarning,
)

# Configure httpx connection limits for LiteLLM
httpx_limits = httpx.Limits(max_keepalive_connections=5, max_connections=10)
litellm.client_session = httpx.Client(limits=httpx_limits)
litellm.aclient_session = httpx.AsyncClient(limits=httpx_limits)

# Context variable to store the directory where LLM debug logs should be written
llm_log_dir: ContextVar[Optional[Path]] = ContextVar("llm_log_dir", default=None)

# Context variable to store the LLM logging mode ("all" or "latest")
llm_log_mode: ContextVar[str] = ContextVar("llm_log_mode", default="latest")

# litellm._turn_on_debug()

logging.getLogger("LiteLLM").setLevel(logging.WARNING)

if USE_LANGFUSE:
    litellm.success_callback = ["langfuse"]
else:
    litellm.success_callback = []

litellm.drop_params = True

warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings:",
    category=UserWarning,
)

if LLM_CACHE_ENABLED:
    if DEFAULT_LLM_CACHE_TYPE == "redis":
        logger.info(f"LiteLLM: Using Redis cache at {REDIS_HOST}:{REDIS_PORT}")
        litellm.cache = Cache(
            type=DEFAULT_LLM_CACHE_TYPE,
            host=REDIS_HOST,
            port=REDIS_PORT,
            password=REDIS_PASSWORD,
            namespace=f"{REDIS_PREFIX}:{REDIS_CACHE_VERSION}:litellm",
            ttl=REDIS_CACHE_TTL,
        )
    elif DEFAULT_LLM_CACHE_TYPE == "local":
        logger.info("LiteLLM: Using local cache")
        litellm.cache = Cache(
            type="local",
            ttl=REDIS_CACHE_TTL,
        )
    else:
        raise ValueError(
            f"Invalid cache type: {DEFAULT_LLM_CACHE_TYPE}. Should be 'redis' or 'local'"
        )
    litellm.enable_cache()
else:
    logger.info("LiteLLM: Cache is disabled")
    litellm.disable_cache()


def _apply_default_llm_routing(kwargs: dict[str, Any]) -> None:
    """Route implicit evaluator LLM calls through the configured OpenAI-compatible gateway."""
    default_api_base = os.environ.get("TAU2_DEFAULT_API_BASE")
    default_api_key = os.environ.get("TAU2_DEFAULT_API_KEY")
    if default_api_base and "api_base" not in kwargs and "base_url" not in kwargs:
        kwargs["api_base"] = default_api_base
    if default_api_key and "api_key" not in kwargs:
        kwargs["api_key"] = default_api_key


def _redact_llm_kwarg(key: str, value: Any) -> Any:
    if "key" in key.lower() or "token" in key.lower():
        return "***REDACTED***"
    if not isinstance(value, (str, int, float, bool, type(None))):
        return str(value)
    return value


def _parse_ft_model_name(model: str) -> str:
    """
    Parse the ft model name from the litellm model name.
    e.g: "ft:gpt-4.1-mini-2025-04-14:sierra::BSQA2TFg" -> "gpt-4.1-mini-2025-04-14"
    """
    pattern = r"ft:(?P<model>[^:]+):(?P<provider>\w+)::(?P<id>\w+)"
    match = re.match(pattern, model)
    if match:
        return match.group("model")
    else:
        return model


def get_response_cost(response: ModelResponse) -> float:
    """
    Get the cost of the response from the litellm completion.
    """
    response.model = _parse_ft_model_name(
        response.model
    )  # FIXME: Check Litellm, passing the model to completion_cost doesn't work.
    try:
        cost = completion_cost(completion_response=response)
    except Exception as e:
        logger.error(e)
        return 0.0
    return cost


def get_response_usage(response: ModelResponse) -> Optional[dict]:
    usage: Optional[Usage] = response.get("usage")
    if usage is None:
        return None
    return {
        "completion_tokens": usage.completion_tokens,
        "prompt_tokens": usage.prompt_tokens,
    }


def to_tau2_messages(
    messages: list[dict], ignore_roles: set[str] = set()
) -> list[Message]:
    """
    Convert a list of messages from a dictionary to a list of Tau2 messages.
    """
    tau2_messages = []
    for message in messages:
        role = message["role"]
        if role in ignore_roles:
            continue
        if role == "user":
            tau2_messages.append(UserMessage(**message))
        elif role == "assistant":
            tau2_messages.append(AssistantMessage(**message))
        elif role == "tool":
            tau2_messages.append(ToolMessage(**message))
        elif role == "system":
            tau2_messages.append(SystemMessage(**message))
        else:
            raise ValueError(f"Unknown message type: {role}")
    return tau2_messages


def to_litellm_messages(messages: list[Message]) -> list[dict]:
    """
    Convert a list of Tau2 messages to a list of litellm messages.
    """
    litellm_messages = []
    for message in messages:
        if isinstance(message, UserMessage):
            litellm_messages.append({"role": "user", "content": message.content})
        elif isinstance(message, AssistantMessage):
            tool_calls = None
            if message.is_tool_call():
                tool_calls = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                        "type": "function",
                    }
                    for tc in message.tool_calls
                ]
            litellm_messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": tool_calls,
                }
            )
        elif isinstance(message, ToolMessage):
            litellm_messages.append(
                {
                    "role": "tool",
                    "content": message.content,
                    "tool_call_id": message.id,
                }
            )
        elif isinstance(message, SystemMessage):
            litellm_messages.append({"role": "system", "content": message.content})
    return litellm_messages


def to_litellm_messages_text_tools(messages: list[Message]) -> list[dict]:
    """
    Convert Tau2 messages to a pure-text tool-call transcript.
    This avoids provider-native tool call parsing so model outputs stay in content.
    """
    litellm_messages = []
    for message in messages:
        if isinstance(message, UserMessage):
            litellm_messages.append({"role": "user", "content": message.content})
        elif isinstance(message, AssistantMessage):
            content = message.content or ""
            if message.is_tool_call() and "<tool_call" not in content.lower():
                tool_call_text = "\n".join(
                    "<tool_call>"
                    + json.dumps(
                        {"name": tc.name, "arguments": tc.arguments},
                        ensure_ascii=False,
                    )
                    + "</tool_call>"
                    for tc in message.tool_calls
                )
                content = f"{content}\n{tool_call_text}".strip()
            litellm_messages.append({"role": "assistant", "content": content})
        elif isinstance(message, ToolMessage):
            litellm_messages.append(
                {
                    "role": "user",
                    "content": f"<tool_response>{message.content}</tool_response>",
                }
            )
        elif isinstance(message, SystemMessage):
            litellm_messages.append({"role": "system", "content": message.content})
    return litellm_messages


def validate_message(message: Message) -> None:
    """
    Validate the message.
    """

    def has_text_content(message: Message) -> bool:
        """
        Check if the message has text content.
        """
        return message.content is not None and bool(message.content.strip())

    def has_content_or_tool_calls(message: ParticipantMessageBase) -> bool:
        """
        Check if the message has content or tool calls.
        """
        return message.has_content() or message.is_tool_call()

    if isinstance(message, SystemMessage):
        assert has_text_content(message), (
            f"System message must have content. got {message}"
        )
    if isinstance(message, ParticipantMessageBase):
        assert has_content_or_tool_calls(message), (
            f"Message must have content or tool calls. got {message}"
        )


def validate_message_history(messages: list[Message]) -> None:
    """
    Validate the message history.
    """
    for message in messages:
        validate_message(message)


def set_llm_log_dir(log_dir: Optional[Path | str]) -> None:
    """
    Set the directory where LLM debug logs should be written.

    Args:
        log_dir: Path to the directory where logs should be saved, or None to disable file logging
    """
    if isinstance(log_dir, str):
        log_dir = Path(log_dir)
    llm_log_dir.set(log_dir)


def set_llm_log_mode(mode: str) -> None:
    """
    Set the LLM debug logging mode.

    Args:
        mode: Logging mode - "all" to save every LLM call, "latest" to keep only the most recent call of each type
    """
    if mode not in ("all", "latest"):
        raise ValueError(f"Invalid LLM log mode: {mode}. Must be 'all' or 'latest'")
    llm_log_mode.set(mode)


def _format_messages_for_logging(messages: list[dict]) -> list[dict]:
    """
    Format messages for debug logging by splitting content on newlines.

    Args:
        messages: List of litellm message dictionaries

    Returns:
        Modified message list with content split into lines for readability
    """
    formatted = []
    for msg in messages:
        msg_copy = msg.copy()
        if "content" in msg_copy and isinstance(msg_copy["content"], str):
            # Split content on newlines for better readability
            content_lines = msg_copy["content"].split("\n")
            if len(content_lines) > 1:
                msg_copy["content"] = content_lines
        formatted.append(msg_copy)
    return formatted


def _normalize_text_tool_call(obj: Any) -> Optional[dict]:
    if not isinstance(obj, dict):
        return None
    arguments = None
    if "name" in obj:
        arguments = obj.get("arguments") or obj.get("parameters") or {}
        name = str(obj["name"])
    if "function" in obj:
        function_obj = obj["function"]
        if isinstance(function_obj, dict):
            arguments = (
                function_obj.get("arguments")
                or function_obj.get("parameters")
                or obj.get("arguments")
                or obj.get("parameters")
                or {}
            )
            name = str(function_obj.get("name", ""))
            if not name:
                return None
        else:
            arguments = obj.get("arguments") or obj.get("parameters") or {}
            name = str(function_obj)
    if arguments is not None:
        if isinstance(arguments, str):
            try:
                decoded_arguments = json.loads(arguments)
            except Exception:
                return None
            arguments = decoded_arguments
        if not isinstance(arguments, dict):
            return None
        return {"name": name, "arguments": arguments}
    if len(obj) == 1:
        name, arguments = next(iter(obj.items()))
        if isinstance(arguments, dict):
            return {"name": str(name), "arguments": arguments}
    return None


def _append_normalized_text_tool_call(
    calls: list[dict], seen: set[str], item: Any
) -> bool:
    call = _normalize_text_tool_call(item)
    if not call:
        return False
    key = json.dumps(call, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if key in seen:
        return False
    seen.add(key)
    calls.append(call)
    return True


def _decode_first_json_value(text: str) -> Optional[Any]:
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except Exception:
            continue
        return obj
    return None


def _parse_text_tool_calls(content: Optional[str]) -> list[dict]:
    if not content:
        return []
    calls: list[dict] = []
    seen: set[str] = set()
    bodies = re.findall(
        r"<(?:tool_call|toolcall)>\s*(.*?)\s*</(?:tool_call|toolcall)>",
        content,
        flags=re.S | re.I,
    )
    for body in bodies:
        try:
            obj = json.loads(body.strip())
        except Exception:
            continue
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            _append_normalized_text_tool_call(calls, seen, item)
    if calls:
        return calls

    # Fallback for QwenXML outputs where the JSON value is complete but the
    # closing </tool_call> tag is missing or replaced by another <tool_call>.
    for match in re.finditer(r"<(?:tool_call|toolcall)>", content, flags=re.I):
        tail = content[match.end() :]
        obj = _decode_first_json_value(tail)
        if obj is None:
            continue
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            _append_normalized_text_tool_call(calls, seen, item)
        if calls:
            return calls

    # Fallback for models that output a bare JSON object.
    clean = re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I).strip()
    obj = _decode_first_json_value(clean)
    if obj is not None:
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            _append_normalized_text_tool_call(calls, seen, item)
    return calls


def _text_tool_call_format_stats(content: Optional[str]) -> dict[str, int]:
    if not content:
        return {
            "tool_call_open_tags": 0,
            "tool_call_close_tags": 0,
            "tool_call_unclosed_tags": 0,
        }
    open_tags = len(re.findall(r"<(?:tool_call|toolcall)>", content, flags=re.I))
    close_tags = len(re.findall(r"</(?:tool_call|toolcall)>", content, flags=re.I))
    return {
        "tool_call_open_tags": open_tags,
        "tool_call_close_tags": close_tags,
        "tool_call_unclosed_tags": max(open_tags - close_tags, 0),
    }


def _append_text_tool_prompt(messages: list[dict], tools_schema: list[dict]) -> None:
    tool_prompt = f"""

<tool_call_format>
This is a modified tau-bench evaluation that uses QwenXML text tool calls.
Do not use native tool calls. Do not write <think> or reasoning text.
When a tool is needed, output only one or more QwenXML tool-call blocks:
<tool_call>{{"name":"tool_name","arguments":{{"arg":"value"}}}}</tool_call>

Use valid JSON inside <tool_call>. Do not wrap it in markdown.
Every <tool_call> block must be closed with </tool_call>.
Do not write any text before, between, or after tool-call blocks.
After the final </tool_call>, end the assistant message immediately.
When no tool is needed, write only the user-facing answer.
</tool_call_format>
<available_tools>
{json.dumps(tools_schema, ensure_ascii=False)}
</available_tools>
""".strip()
    for message in messages:
        if message.get("role") == "system":
            message["content"] = f"{message.get('content')}\n\n{tool_prompt}"
            return
    messages.insert(0, {"role": "system", "content": tool_prompt})


def _append_text_tool_reminder(messages: list[dict]) -> None:
    messages.append(
        {
            "role": "system",
            "content": (
                "Reminder: this modified tau-bench run expects QwenXML text "
                "tool calls. If you need a tool, output "
                '<tool_call>{"name":"tool_name","arguments":{...}}</tool_call> '
                "in content, close every tag, and stop immediately after the "
                "final </tool_call>. Do not output <think>. "
                "Do not use native tool calls."
            ),
        }
    )


def _write_llm_log(
    request_data: dict, response_data: dict, call_name: Optional[str] = None
) -> None:
    """
    Write LLM call log to file if a log directory is set.
    Behavior depends on the current log mode:
    - "all": Saves every LLM call
    - "latest": Only keeps the most recent call of each call_name type

    Args:
        request_data: Dictionary containing request information
        response_data: Dictionary containing response information
        call_name: Optional name identifying the purpose of this LLM call
                   (e.g., "detect_interrupt", "generate_agent_message")
    """
    log_dir = llm_log_dir.get()

    if log_dir is None:
        # No log directory set, skip logging
        return

    # Ensure log directory exists
    log_dir.mkdir(parents=True, exist_ok=True)

    # Get current logging mode
    current_log_mode = llm_log_mode.get()

    # If mode is "latest" and call_name is provided, remove existing files with the same call_name
    if current_log_mode == "latest" and call_name:
        # Find and remove existing files with this call_name
        pattern = f"*_{call_name}_*.json"
        existing_files = list(log_dir.glob(pattern))
        for existing_file in existing_files:
            try:
                existing_file.unlink()
            except FileNotFoundError:
                # File might have been removed by another thread, ignore
                pass

    # Create a new file for this LLM call
    call_id = str(uuid.uuid4())[:8]  # Use short UUID for readability
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # milliseconds

    # Include call_name in filename if provided
    if call_name:
        log_file = log_dir / f"{timestamp}_{call_name}_{call_id}.json"
    else:
        log_file = log_dir / f"{timestamp}_{call_id}.json"

    # Create complete JSON structure with both request and response
    call_data = {
        "call_id": call_id,
        "call_name": call_name,
        "timestamp": datetime.now().isoformat(),
        "request": request_data,
        "response": response_data,
    }

    # Write to file with indentation
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(call_data, f, indent=2)


def generate(
    model: str,
    messages: list[Message],
    tools: Optional[list[Tool]] = None,
    tool_choice: Optional[str] = None,
    call_name: Optional[str] = None,
    **kwargs: Any,
) -> UserMessage | AssistantMessage:
    """
    Generate a response from the model.

    Args:
        model: The model to use.
        messages: The messages to send to the model.
        tools: The tools to use.
        tool_choice: The tool choice to use.
        call_name: Optional name identifying the purpose of this LLM call
                   (e.g., "detect_interrupt", "generate_agent_message").
                   Used for logging and debugging.
        **kwargs: Additional arguments to pass to the model.

    Returns: A tuple containing the message and the cost.
    """
    validate_message_history(messages)
    text_tool_calls = bool(kwargs.pop("text_tool_calls", False))
    if kwargs.get("num_retries") is None:
        kwargs["num_retries"] = DEFAULT_MAX_RETRIES
    _apply_default_llm_routing(kwargs)

    # Vertex AI Gemini 3 models require VERTEXAI_LOCATION="global"
    if model.startswith("vertex_ai/gemini-3") and not os.environ.get(
        "VERTEXAI_LOCATION"
    ):
        os.environ["VERTEXAI_LOCATION"] = "global"

    litellm_messages = (
        to_litellm_messages_text_tools(messages)
        if text_tool_calls
        else to_litellm_messages(messages)
    )
    tools_schema = [tool.openai_schema for tool in tools] if tools else None
    completion_tools_schema = None if text_tool_calls else tools_schema
    if text_tool_calls and tools_schema:
        _append_text_tool_prompt(litellm_messages, tools_schema)
        _append_text_tool_reminder(litellm_messages)
        tool_choice = None
    elif tools_schema and tool_choice is None:
        tool_choice = "auto"

    # Prepare request data for logging
    formatted_messages = _format_messages_for_logging(litellm_messages)
    request_data = {
        "model": model,
        "messages": formatted_messages,
        "tools": completion_tools_schema,
        "tool_choice": tool_choice,
        "kwargs": {
            k: _redact_llm_kwarg(k, v)
            for k, v in kwargs.items()
        },
    }
    request_timestamp = datetime.now().isoformat()

    start_time = time.perf_counter()
    try:
        response = completion(
            model=model,
            messages=litellm_messages,
            tools=completion_tools_schema,
            tool_choice=tool_choice,
            **kwargs,
        )
    except Exception as e:
        logger.error(e)
        raise e
    generation_time_seconds = time.perf_counter() - start_time
    cost = get_response_cost(response)
    usage = get_response_usage(response)

    response_choice = response.choices[0]
    try:
        finish_reason = response_choice.finish_reason
        if finish_reason == "length":
            logger.warning("Output might be incomplete due to token limit!")
    except Exception as e:
        logger.error(e)
        raise e
    assert response_choice.message.role == "assistant", (
        "The response should be an assistant message"
    )
    content = response_choice.message.content
    raw_tool_calls = response_choice.message.tool_calls or []
    tool_calls = [
        ToolCall(
            id=tool_call.id,
            name=tool_call.function.name,
            arguments=json.loads(tool_call.function.arguments),
        )
        for tool_call in raw_tool_calls
    ]
    if text_tool_calls and content:
        text_tool_calls_parsed = _parse_text_tool_calls(content)
        tool_calls.extend(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:24]}",
                name=tool_call["name"],
                arguments=tool_call["arguments"],
            )
            for tool_call in text_tool_calls_parsed
        )
    tool_calls = tool_calls or None

    message = AssistantMessage(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        cost=cost,
        usage=usage,
        raw_data=response.to_dict(),
        generation_time_seconds=generation_time_seconds,
    )

    # Log complete LLM call (request + response)
    response_data = {
        "timestamp": datetime.now().isoformat(),
        "content": content,
        "tool_calls": [tc.model_dump() for tc in tool_calls] if tool_calls else None,
        "cost": cost,
        "usage": usage,
        "generation_time_seconds": generation_time_seconds,
        "text_tool_calls_mode": text_tool_calls,
        "text_tool_call_format_stats": _text_tool_call_format_stats(content)
        if text_tool_calls
        else None,
    }
    # Add timestamp to request data
    request_data["timestamp"] = request_timestamp
    _write_llm_log(request_data, response_data, call_name=call_name)

    return message


def get_cost(messages: list[Message]) -> tuple[float, float] | None:
    """
    Get the cost of the interaction between the agent and the user.
    Returns None if any message has no cost.
    """
    agent_cost = 0
    user_cost = 0
    for message in messages:
        if isinstance(message, ToolMessage):
            continue
        if message.cost is not None:
            if isinstance(message, AssistantMessage):
                agent_cost += message.cost
            elif isinstance(message, UserMessage):
                user_cost += message.cost
        else:
            logger.warning(f"Message {message.role}: {message.content} has no cost")
            return None
    return agent_cost, user_cost


def get_token_usage(messages: list[Message]) -> dict:
    """
    Get the token usage of the interaction between the agent and the user.
    """
    usage = {"completion_tokens": 0, "prompt_tokens": 0}
    for message in messages:
        if isinstance(message, ToolMessage):
            continue
        if message.usage is None:
            logger.warning(f"Message {message.role}: {message.content} has no usage")
            continue
        usage["completion_tokens"] += message.usage["completion_tokens"]
        usage["prompt_tokens"] += message.usage["prompt_tokens"]
    return usage


def extract_json_from_llm_response(response: str) -> str:
    """
    Extract JSON from an LLM response, handling markdown code blocks.
    """
    # Try to extract JSON from markdown code blocks
    # Match ```json ... ``` or ``` ... ```
    pattern = r"```(?:json)?\s*([\s\S]*?)```"
    match = re.search(pattern, response)
    if match:
        return match.group(1).strip()

    # If no code block, try to find JSON object directly
    # Look for content between first { and last }
    start = response.find("{")
    end = response.rfind("}")
    if start != -1 and end != -1 and end > start:
        return response[start : end + 1]

    # Return original response as fallback
    return response
