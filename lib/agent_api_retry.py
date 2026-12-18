"""Classification helpers for retrying transient external-Agent API failures."""

from __future__ import annotations

import json
import re
import argparse
from pathlib import Path


_TRANSIENT_STATUS = re.compile(r"\b(?:500|502|503|504)\b")
_PERMANENT_STATUS = re.compile(r"\b(?:400|401|402|403|404|405|409|422)\b")
_TRANSIENT_MARKERS = (
    "server_error",
    "timed out",
    "timeout",
    "connection reset",
    "connection refused",
    "broken pipe",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
)


def classify_failure(exit_code: int, output: str) -> str:
    """Classify the final main-session result before trusting the exit code.

    Claude Code can return exit 0 and subtype=success for a terminal API error.
    Earlier retries or quoted status codes are not the outcome of the attempt.
    Unknown failures remain non-retryable.
    """
    result = None
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if (
            isinstance(event, dict)
            and event.get("type") == "result"
            and event.get("parent_tool_use_id") is None
        ):
            result = event

    if result is not None:
        status = result.get("api_error_status")
        has_error = (
            result.get("is_error") is True
            or result.get("terminal_reason") == "api_error"
            or str(result.get("subtype", "")).startswith("error")
            or status is not None
        )
        if not has_error:
            return "success" if exit_code == 0 else "fail"

        # A structured API status is authoritative; free text may mention
        # unrelated codes (or even contain them in a request identifier).
        if status is not None:
            return "retry" if str(status) in {"429", "500", "502", "503", "504"} else "fail"
        text = " ".join(
            str(result.get(key, "")) for key in ("result", "error", "errors")
        ).lower()
    else:
        if exit_code == 0:
            return "success"
        text = output.lower()

    if _PERMANENT_STATUS.search(text):
        return "fail"
    if _TRANSIENT_STATUS.search(text) or any(
        marker in text for marker in _TRANSIENT_MARKERS
    ):
        return "retry"
    return "fail"


def cancellation_requested(path: str | Path) -> bool:
    """Return whether an operator cancellation marker is present."""

    marker = Path(path)
    try:
        if not marker.is_file() or marker.is_symlink():
            return False
        with marker.open(encoding="utf-8") as handle:
            return handle.readline().rstrip("\n") == "# Operator cancellation"
    except OSError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = args.output_file.read_text(encoding="utf-8")
    except OSError as exc:
        parser.error(f"cannot read attempt output: {exc}")
    print(classify_failure(args.exit_code, output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
