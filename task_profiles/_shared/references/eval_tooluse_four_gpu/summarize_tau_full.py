#!/usr/bin/env python3
"""Create a stable JSON summary from TauBench clean-tools result files."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


EXPECTED_TASK_COUNTS = {"airline": 20, "retail": 40}
SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "proxy_authorization",
    "headers",
    "proxy_api_key",
    "openai_api_key",
    "openrouter_api_key",
    "token",
    "secret",
    "secret_key",
    "private_key",
    "password",
    "passwd",
}
_NON_SECRET_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "eos_token",
        "bos_token",
        "pad_token",
        "unk_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "stop_token",
        "special_token",
        "end_token",
        "start_token",
        "chat_token",
        "tool_token",
    }
)
_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_token",
    "_secret",
    "_secret_key",
    "_private_key",
    "_password",
    "_passwd",
    "_authorization",
)


def _is_sensitive_key(key: str) -> bool:
    k = re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")
    if not k or k in _NON_SECRET_TOKEN_KEYS:
        return False
    return k in SENSITIVE_KEYS or k.endswith(_SENSITIVE_KEY_SUFFIXES)


def _redact_secret_text(text: str) -> str:
    text = re.sub(r"(?i)((?:bearer|apikey)\s+)[^\s\"',\\}\]]+", r"\1[REDACTED]", text)
    text = re.sub(
        r"""(?i)((?:authorization|proxy[_-]?authorization)['"]?\s*[=:]\s*['"]?(?:(?:bearer|basic|digest|token)\s+)?)[^"'\n;}\]]+""",
        r"\1[REDACTED]",
        text,
    )
    text = re.sub(
        r"""(?i)(\b(?!(?:eos|bos|pad|unk|sep|cls|mask|stop|special|end|start|chat|tool)[_-]token\b)[a-z0-9_-]*(?:api[_-]?key|token|secret(?:[_-]?key)?|private[_-]?key|password|passwd)['"]?\s*[=:]\s*['"]?)[^\s,;'"\\}\]]+""",
        r"\1[REDACTED]",
        text,
    )
    return text


def redact_transport_secrets(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED]"
                if isinstance(key, str) and _is_sensitive_key(key)
                else redact_transport_secrets(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_transport_secrets(item) for item in value]
    if isinstance(value, str):
        return _redact_secret_text(value)
    return value


# Shared Tau context-overflow vs. infrastructure-error classification contract
# (single source of truth imported by lib/operator_final.py and joint_eval/preflight.py).
TAU_NORMAL_TERMINATIONS: frozenset[str] = frozenset({"user_stop", "agent_stop"})
TAU_PROTOCOL_ZERO_TERMINATIONS: frozenset[str] = frozenset(
    {"max_steps", "timeout", "too_many_errors", "agent_error", "user_error"}
)
TAU_OVERFLOW_TERMINATIONS: frozenset[str] = frozenset({"context_window_exceeded"})
TAU_INFRA_TERMINATIONS: frozenset[str] = frozenset({"infrastructure_error", "unexpected_error"})
TAU_KNOWN_TERMINATIONS: frozenset[str] = (
    TAU_NORMAL_TERMINATIONS
    | TAU_PROTOCOL_ZERO_TERMINATIONS
    | TAU_OVERFLOW_TERMINATIONS
    | TAU_INFRA_TERMINATIONS
)

CONTEXT_OVERFLOW_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bcontext_length_exceeded\b",
        r"\bcontextwindowexceeded(?:error)?\b",
        r"\b(?:this\s+model'?s\s+)?maximum\s+context\s+length\s+is\s+\d+(?:,\d{3})*\s+tokens?\b",
        r"\bmaximum\s+context\s+length\s*(?:exceeded|overflow|reached|limit\s+exceeded)\b",
        r"\b(?:exceeds?|exceeded|over|above|beyond|longer\s+than)\s+(?:the\s+)?(?:model'?s?\s+)?maximum\s+context(?:\s+length)?\b",
        r"\bcontext\s+length\s+(?:exceeded|overflow)\b",
        r"\bexceed(?:s|ed)?\s+(?:the\s+)?context\s+window\b",
        r"\bcontext\s+window\s+(?:exceeded|overflow)\b",
        r"\bprompt\s+is\s+too\s+long\b",
        r"\binput\s+(?:is\s+)?too\s+long\s+for\s+(?:the\s+)?model\b",
        r"\b(?:exceeds?|exceeded)\s+(?:the\s+)?(?:maximum\s+model\s+length|max_model_len)\b",
        r"\bmax_model_len\s*(?:exceeded|overflow)\b",
    )
)
NON_OVERFLOW_INFRA_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"""\b(?:context[\s_-]*(?:length|window)[\s_-]*(?:exceeded|overflow)|max_model_len[\s_-]*(?:exceeded|overflow)|(?:context[\s_-]*)?overflow)\b['"]?\s*[:=]\s*['"]?(?:false|0|no)\b""",
        r"\b(?:did\s+not|didn't|does\s+not|has\s+not|was\s+not|is\s+not|not|never)\s+(?:exceed(?:s|ed)?|overflow(?:ed)?|too\s+long)\b",
        r"\b(?:within|below|under)\s+(?:the\s+)?(?:model'?s?\s+)?(?:maximum\s+context(?:\s+length)?|context\s+(?:length|window)|max_model_len)\b",
        r"\b(?:crash(?:ed|ing)?|backend\s+(?:error|failure|crash(?:ed)?|down|unavailable)|server\s+crash(?:ed)?|worker\s+(?:died|crashed|exited)|segmentation\s+fault|sigsegv|sigkill|cuda\s+(?:error|oom|out\s+of\s+memory)|out\s+of\s+memory)\b",
        r"\brate[\s_-]?limit(?:ed|ing|er|error|s)?\b",
        r"\bthrottl(?:ed|ing)\b",
        r"\btoo\s+many\s+requests\b",
        r"\bper[\s-]minute\b",
        r"\bquota\b",
        r"(?:^\s*|\b(?:http(?:/[\d.]+)?|status(?:[\s_-]?code)?|error(?:[\s_-]?code)?|code)\s*[:=#-]?\s*)429\b(?![\s-]+tokens?\b)",
        r"\b429\s*:(?!\s*tokens?\b)",
        r"\b429\s+(?:too\s+many|rate|quota|client\s+error|resource|input_tokens)",
        r"\b(?:timeout|timed\s+out|timeouterror|readtimeout|connecttimeout|apitimeouterror|pooltimeout)\b",
        r"\b(?:connection\s+(?:refused|reset|error|aborted|closed)|(?:api)?connection(?:error|refused|reset|aborted|closed|timeout)|connecterror|service\s+unavailable|serviceunavailableerror|bad\s+gateway|badgatewayerror|gateway\s+timeout|gatewaytimeouterror|internal\s+server\s+error|internalservererror|overloadederror|proxyerror|sslerror|remoteprotocolerror|server\s+overloaded|upstream\s+(?:error|timeout|unavailable|failure|disconnect))\b",
        r"\b(?:dns\s+(?:failure|error|lookup\s+failed|resolution\s+failed)|name\s+or\s+service\s+not\s+known|socket\s+error|ssl\s*(?:error|certificate)|broken\s+pipe|eof\s+occurred)\b",
        r"(?:^\s*|\b(?:http(?:/[\d.]+)?|status(?:[\s_-]?code)?|error(?:[\s_-]?code)?|code)\s*[:=#-]?\s*)(?:401|403|408|500|502|503|504)\b(?![\s-]+tokens?\b)",
        r"\b(?:401|403|408|500|502|503|504)\s*:(?!\s*tokens?\b)",
        r"\b(?:401|403|408|500|502|503|504)\s+(?:unauthorized|forbidden|request\s+timeout|internal\s+server\s+error|bad\s+gateway|service\s+unavailable|gateway\s+timeout|client\s+error|server\s+error)",
        r"\b(?:unauthorized|authentication\s*(?:error|failed)|authenticationerror|permission\s*denied|permissiondeniederror)\b",
    )
)


def _tau_container_error(simulation: dict) -> str | None:
    """Validate optional container and error-field types before classification."""
    for key in ("info", "diagnostic", "reward_info"):
        if key in simulation and simulation[key] is not None and not isinstance(simulation[key], dict):
            return f"malformed {key} container: {type(simulation[key]).__name__}"
    info = simulation.get("info") if isinstance(simulation.get("info"), dict) else {}
    diagnostic = simulation.get("diagnostic") if isinstance(simulation.get("diagnostic"), dict) else {}
    for container, field in (
        (info, "error_type"),
        (info, "error"),
        (diagnostic, "error_type"),
        (diagnostic, "error_message"),
    ):
        if field in container and container[field] is not None and not isinstance(container[field], str):
            return f"malformed {field} field: {type(container[field]).__name__}"
    return None


def _tau_error_fields(simulation: dict) -> tuple[str, ...]:
    info = simulation.get("info") if isinstance(simulation.get("info"), dict) else {}
    diagnostic = simulation.get("diagnostic") if isinstance(simulation.get("diagnostic"), dict) else {}
    fields: list[str] = []
    for value in (
        info.get("error_type"),
        info.get("error"),
        diagnostic.get("error_type"),
        diagnostic.get("error_message"),
    ):
        if isinstance(value, str):
            text = value.strip()
            if text:
                fields.append(text)
    return tuple(fields)


def is_context_overflow_error(error_text: str) -> bool:
    text = (error_text or "").strip()
    if not text:
        return False
    if any(pat.search(text) for pat in NON_OVERFLOW_INFRA_PATTERNS):
        return False
    return any(pat.search(text) for pat in CONTEXT_OVERFLOW_PATTERNS)


def _tau_fields_is_context_overflow(fields: tuple[str, ...]) -> bool:
    if not fields:
        return False
    if any(any(pat.search(f) for pat in NON_OVERFLOW_INFRA_PATTERNS) for f in fields):
        return False
    combined = " ".join(fields).strip()
    return is_context_overflow_error(combined)


def _tau_sim_is_context_overflow(simulation: dict) -> bool:
    if _tau_container_error(simulation) is not None:
        return False
    return _tau_fields_is_context_overflow(_tau_error_fields(simulation))


def _tau_sim_has_explicit_infra_error(simulation: dict) -> bool:
    if _tau_container_error(simulation) is not None:
        return True
    fields = _tau_error_fields(simulation)
    return bool(fields) and not _tau_fields_is_context_overflow(fields)


def _parse_unit_reward(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        return None
    return val


def _extract_tau_reward_status(simulation: dict) -> tuple[str | None, str | None]:
    slots: list[tuple[str, str | None]] = []
    if "reward_status" in simulation:
        raw = simulation["reward_status"]
        if raw is None:
            slots.append(("reward_status", None))
        elif not isinstance(raw, str) or not raw.strip():
            return None, f"invalid reward_status: {raw!r}"
        else:
            slots.append(("reward_status", raw.strip().lower()))
    diagnostic = simulation.get("diagnostic")
    if isinstance(diagnostic, dict) and "reward_status" in diagnostic:
        raw_d = diagnostic["reward_status"]
        if raw_d is None:
            slots.append(("diagnostic.reward_status", None))
        elif not isinstance(raw_d, str) or not raw_d.strip():
            return None, f"invalid diagnostic.reward_status: {raw_d!r}"
        else:
            slots.append(("diagnostic.reward_status", raw_d.strip().lower()))
    if not slots:
        return None, None
    non_null = [(name, val) for name, val in slots if val is not None]
    if any(val is None for _name, val in slots) and non_null:
        return None, f"contradictory null vs non-null reward_status: {slots!r}"
    if not non_null:
        return None, None
    first_name, first_val = non_null[0]
    for other_name, other_val in non_null[1:]:
        if other_val != first_val:
            return None, f"contradictory reward_status: {first_name}={first_val!r} != {other_name}={other_val!r}"
    if first_val not in {"scored", "context_overflow_zero"}:
        return first_val, f"unresolved or invalid reward_status: {first_val!r}"
    return first_val, None


def _extract_tau_reward_value(simulation: dict) -> tuple[float | None, str | None]:
    """Extract a finite unit reward enforcing agreement across reward representations."""
    all_slots: list[tuple[str, float | None]] = []
    primary_numeric: list[tuple[str, float]] = []

    if "reward" in simulation:
        raw_top = simulation["reward"]
        if raw_top is None:
            all_slots.append(("reward", None))
        else:
            top_val = _parse_unit_reward(raw_top)
            if top_val is None:
                return None, f"invalid top-level reward: {raw_top!r}"
            all_slots.append(("reward", top_val))
            primary_numeric.append(("reward", top_val))

    if "reward_info" in simulation and simulation["reward_info"] is not None:
        rinfo = simulation["reward_info"]
        if not isinstance(rinfo, dict):
            return None, f"invalid reward_info container: {type(rinfo).__name__}"
        if "reward" in rinfo:
            raw_nested = rinfo["reward"]
            if raw_nested is None:
                all_slots.append(("reward_info.reward", None))
            else:
                nested_val = _parse_unit_reward(raw_nested)
                if nested_val is None:
                    return None, f"invalid reward_info.reward: {raw_nested!r}"
                all_slots.append(("reward_info.reward", nested_val))
                primary_numeric.append(("reward_info.reward", nested_val))

    diagnostic = simulation.get("diagnostic")
    if isinstance(diagnostic, dict) and "reward" in diagnostic:
        raw_diag = diagnostic["reward"]
        if raw_diag is None:
            all_slots.append(("diagnostic.reward", None))
        else:
            diag_val = _parse_unit_reward(raw_diag)
            if diag_val is None:
                return None, f"invalid diagnostic.reward: {raw_diag!r}"
            all_slots.append(("diagnostic.reward", diag_val))

    if not all_slots:
        return None, None
    numeric_slots = [(name, val) for name, val in all_slots if val is not None]
    if any(val is None for _name, val in all_slots) and numeric_slots:
        return None, f"contradictory null vs numeric reward fields: {all_slots!r}"
    if not numeric_slots:
        return None, None
    if not primary_numeric:
        return None, f"diagnostic.reward cannot manufacture missing primary reward: {numeric_slots!r}"

    first_name, first_val = numeric_slots[0]
    for other_name, other_val in numeric_slots[1:]:
        if other_val != first_val:
            return None, f"contradictory reward fields: {first_name}={first_val} != {other_name}={other_val}"
    return first_val, None


def classify_failure(simulation: dict) -> str | None:
    """Return a stable, non-secret failure category for one simulation."""
    raw_term = simulation.get("termination_reason")
    termination = raw_term.strip().lower() if isinstance(raw_term, str) else ""
    if _tau_container_error(simulation) is not None:
        return "infrastructure_error"
    fields = _tau_error_fields(simulation)
    error_lower = " ".join(fields).strip().lower()
    if _tau_fields_is_context_overflow(fields) or (
        termination in TAU_OVERFLOW_TERMINATIONS and not _tau_sim_has_explicit_infra_error(simulation)
    ):
        return "context_overflow"
    if "timeout" in termination or "timed out" in error_lower or "timeout" in error_lower:
        return "timeout"
    if "max_steps" in termination:
        return "max_steps"
    if termination in TAU_INFRA_TERMINATIONS or "infrastructure_error" in termination or error_lower:
        return "infrastructure_error"
    return None


def safe_error_message(simulation: dict) -> str | None:
    info = simulation.get("info") if isinstance(simulation.get("info"), dict) else {}
    existing_diag = simulation.get("diagnostic") if isinstance(simulation.get("diagnostic"), dict) else {}
    error = info.get("error")
    if not isinstance(error, str) or not error.strip():
        error = existing_diag.get("error_message")
    if not isinstance(error, str) or not error.strip():
        return None
    redacted = _redact_secret_text(error)
    if len(redacted) <= 1000:
        return redacted
    # Keep head + tail when truncating very long tracebacks so trailing error details survive.
    return f"{redacted[:450]} ... {redacted[-545:]}"


def extract_reward(simulation: dict) -> tuple[float | None, str]:
    """Return ``(reward, status)`` without silently coercing infra/missing failures."""
    if _tau_container_error(simulation) is not None:
        return None, "infrastructure_error"
    raw_term = simulation.get("termination_reason")
    termination = raw_term.strip().lower() if isinstance(raw_term, str) else None
    reward_val, reward_err = _extract_tau_reward_value(simulation)
    if reward_err is not None:
        return None, "infrastructure_error"
    effective_rstatus, rstatus_err = _extract_tau_reward_status(simulation)
    if rstatus_err is not None:
        return None, ("missing_reward" if effective_rstatus == "missing_reward" else "infrastructure_error")
    if termination is None or termination not in TAU_KNOWN_TERMINATIONS:
        return None, "infrastructure_error"

    is_overflow = _tau_sim_is_context_overflow(simulation)
    if _tau_sim_has_explicit_infra_error(simulation):
        return None, "infrastructure_error"
    if termination in TAU_INFRA_TERMINATIONS and effective_rstatus and effective_rstatus != "context_overflow_zero":
        return None, "infrastructure_error"
    effective_overflow = is_overflow or termination in TAU_OVERFLOW_TERMINATIONS
    if effective_rstatus == "context_overflow_zero" and not effective_overflow:
        return None, "infrastructure_error"
    if effective_overflow:
        if reward_val is not None and reward_val != 0.0:
            return None, "infrastructure_error"
        return 0.0, "context_overflow_zero"
    if termination in TAU_INFRA_TERMINATIONS:
        return None, "infrastructure_error"
    if termination in TAU_PROTOCOL_ZERO_TERMINATIONS:
        if reward_val is None:
            return None, "missing_reward"
        if reward_val != 0.0:
            return None, "infrastructure_error"
        return 0.0, "scored"
    if termination in TAU_NORMAL_TERMINATIONS:
        if reward_val is None:
            return None, "missing_reward"
        return reward_val, "scored"
    return None, "infrastructure_error"


def reward_value(simulation: dict) -> float | None:
    reward, _status = extract_reward(simulation)
    return reward


def simulation_diagnostic(simulation: dict) -> dict:
    info = simulation.get("info") if isinstance(simulation.get("info"), dict) else {}
    existing_diag = simulation.get("diagnostic") if isinstance(simulation.get("diagnostic"), dict) else {}
    reward, reward_status = extract_reward(simulation)
    raw_etype = info.get("error_type")
    if not isinstance(raw_etype, str) or not raw_etype.strip():
        raw_etype = existing_diag.get("error_type")
    error_type = _redact_secret_text(raw_etype.strip()) if isinstance(raw_etype, str) and raw_etype.strip() else None
    diagnostic = {
        "task_id": simulation.get("task_id"),
        "trial": simulation.get("trial"),
        "termination_reason": simulation.get("termination_reason"),
        "reward": reward,
        "reward_status": reward_status,
        "failure_category": classify_failure(simulation),
        "error_type": error_type,
        "error_message": safe_error_message(simulation),
        **call_stats(simulation),
    }
    return {key: value for key, value in diagnostic.items() if value is not None}


def sanitize_agent_visible_results(payload: dict) -> dict:
    """Expose actual trajectories without benchmark gold actions or hidden state."""
    simulations = []
    for simulation in payload.get("simulations") or []:
        if not isinstance(simulation, dict):
            continue
        raw_rinfo = simulation.get("reward_info")
        reward_info = raw_rinfo if isinstance(raw_rinfo, dict) else {}
        raw_db = reward_info.get("db_check")
        db_check = raw_db if isinstance(raw_db, dict) else {}
        reward, reward_status = extract_reward(simulation)
        raw_messages = simulation.get("messages")
        visible = {
            "task_id": simulation.get("task_id"),
            "trial": simulation.get("trial"),
            "seed": simulation.get("seed"),
            "timestamp": simulation.get("timestamp"),
            "duration": simulation.get("duration"),
            "termination_reason": simulation.get("termination_reason"),
            "messages": redact_transport_secrets(raw_messages if isinstance(raw_messages, list) else []),
            "reward": reward,
            "reward_status": reward_status,
            "reward_breakdown": redact_transport_secrets(reward_info.get("reward_breakdown")),
            "db_check": redact_transport_secrets(
                {
                    key: db_check.get(key)
                    for key in ("db_match", "db_reward")
                    if key in db_check
                }
            ),
            "diagnostic": simulation_diagnostic(simulation),
        }
        simulations.append(
            {key: value for key, value in visible.items() if value is not None or key == "reward"}
        )
    return {
        "schema_version": 2,
        "visibility": "agent_visible_no_gold",
        "simulations": simulations,
    }


def copy_sanitized_results(source: Path, destination: Path) -> None:
    payload = json.loads(source.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            sanitize_agent_visible_results(payload),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def call_stats(simulation: dict) -> dict:
    calls: list[tuple[object, object]] = []
    text_turns = 0
    literal_tool_text_turns = 0
    raw_messages = simulation.get("messages")
    for message in raw_messages if isinstance(raw_messages, list) else []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            text_turns += 1
            literal_tool_text_turns += int("<tool_call" in content.lower())
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = call.get("name") or function.get("name")
            arguments = call.get("arguments") if "arguments" in call else function.get("arguments")
            calls.append((name, arguments))
    canonical = [json.dumps(value, sort_keys=True, ensure_ascii=False) for value in calls]
    adjacent_duplicates = sum(
        canonical[index] == canonical[index - 1] for index in range(1, len(canonical))
    )
    return {
        "calls": len(calls),
        "unique_calls": len(set(canonical)),
        "adjacent_duplicate_calls": adjacent_duplicates,
        "assistant_text_turns": text_turns,
        "literal_tool_text_turns": literal_tool_text_turns,
    }


def domain_summary(path: Path, exposed_results_file: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    simulations = payload.get("simulations") or []
    extracted = [extract_reward(item) for item in simulations]
    scored_rewards = [r for r, _status in extracted if r is not None]
    missing_reward_count = sum(1 for r, status in extracted if r is None and status == "missing_reward")
    infrastructure_error_count = sum(1 for r, status in extracted if r is None and status == "infrastructure_error")
    context_overflow_count = sum(1 for _r, status in extracted if status == "context_overflow_zero")
    unresolved_count = missing_reward_count + infrastructure_error_count
    stats = [call_stats(item) for item in simulations]
    termination = Counter(str(item.get("termination_reason")) for item in simulations)
    failure_categories = Counter(
        category
        for item in simulations
        if (category := classify_failure(item)) is not None
    )
    count = len(simulations)
    return {
        "count": count,
        "scored_count": len(scored_rewards),
        "missing_reward_count": missing_reward_count,
        "infrastructure_error_count": infrastructure_error_count,
        "context_overflow_count": context_overflow_count,
        "unresolved_failure_count": unresolved_count,
        "successes": sum(reward > 0 for reward in scored_rewards),
        "average_reward": (
            sum(scored_rewards) / count
            if count and unresolved_count == 0
            else None
        ),
        "termination_reasons": dict(sorted(termination.items())),
        "failure_categories": dict(sorted(failure_categories.items())),
        "failure_diagnostics": [
            simulation_diagnostic(item)
            for item in simulations
            if classify_failure(item) is not None or extract_reward(item)[0] is None
        ],
        "average_calls": sum(item["calls"] for item in stats) / count if count else 0.0,
        "rows_with_adjacent_duplicate_calls": sum(
            item["adjacent_duplicate_calls"] > 0 for item in stats
        ),
        "average_assistant_text_turns": (
            sum(item["assistant_text_turns"] for item in stats) / count if count else 0.0
        ),
        "rows_with_literal_tool_text": sum(item["literal_tool_text_turns"] > 0 for item in stats),
        "results_file": exposed_results_file,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--domains", nargs="+", default=["airline", "retail"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--artifacts-dir")
    parser.add_argument("--agent-artifacts-root")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow subset/proxy runs whose task counts are smaller than the full 20+40 split",
    )
    args = parser.parse_args()

    root = Path(args.data_dir) / "simulations"
    domains = {}
    missing = []
    count_mismatches = {}
    for domain in args.domains:
        path = root / f"{args.prefix}_clean_tools_{domain}_{args.split}_all" / "results.json"
        if not path.exists():
            missing.append(str(path))
            continue
        exposed_results_file = str(path)
        if args.artifacts_dir:
            copied = Path(args.artifacts_dir) / domain / "results.json"
            copy_sanitized_results(path, copied)
            if args.agent_artifacts_root:
                exposed_results_file = (
                    f"{args.agent_artifacts_root.rstrip('/')}/{domain}/results.json"
                )
            else:
                exposed_results_file = str(copied)
        domains[domain] = domain_summary(path, exposed_results_file)
        expected_count = EXPECTED_TASK_COUNTS.get(domain)
        if not args.allow_partial and expected_count is not None and domains[domain]["count"] != expected_count:
            count_mismatches[domain] = {
                "expected": expected_count,
                "observed": domains[domain]["count"],
            }

    total = sum(item["count"] for item in domains.values())
    total_unresolved = sum(item["unresolved_failure_count"] for item in domains.values())
    total_missing_rewards = sum(item["missing_reward_count"] for item in domains.values())
    total_infra_errors = sum(item["infrastructure_error_count"] for item in domains.values())
    all_domains_scored = bool(domains) and all(
        item["average_reward"] is not None for item in domains.values()
    )
    weighted_reward = (
        sum(item["average_reward"] * item["count"] for item in domains.values()) / total
        if total and all_domains_scored and total_unresolved == 0
        else None
    )
    macro_reward = (
        sum(item["average_reward"] for item in domains.values()) / len(domains)
        if domains and all_domains_scored and total_unresolved == 0
        else None
    )
    complete = (
        not missing
        and not count_mismatches
        and set(domains) == set(args.domains)
        and total_unresolved == 0
    )
    summary = {
        "schema_version": 1,
        "benchmark": "taubench_clean_tools_proxy" if args.allow_partial else "taubench_clean_tools_full",
        "scope": "proxy" if args.allow_partial else "full",
        "prefix": args.prefix,
        "split": args.split,
        "complete": complete,
        "missing_results": missing,
        "task_count_mismatches": count_mismatches,
        "missing_reward_count": total_missing_rewards,
        "infrastructure_error_count": total_infra_errors,
        "unresolved_failure_count": total_unresolved,
        "expected_task_counts": {
            domain: EXPECTED_TASK_COUNTS.get(domain) for domain in args.domains
        },
        "total_tasks": total,
        "micro_average_reward": weighted_reward,
        "macro_average_reward": macro_reward,
        "domains": domains,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if (complete and total > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
