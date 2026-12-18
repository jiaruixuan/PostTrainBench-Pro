#!/usr/bin/env python3
import json
import math
import sys
import time


MAX_SLEEP_SECONDS = 86400.0


def text_result(message: str, *, is_error: bool = False) -> dict:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": is_error,
    }


def handle_request(request: dict) -> dict | None:
    request_id = request.get("id")
    method = request.get("method")
    if request_id is None:
        return None

    if method == "initialize":
        protocol_version = (request.get("params") or {}).get(
            "protocolVersion", "2025-06-18"
        )
        result = {
            "protocolVersion": protocol_version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "clock", "version": "1.0.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "sleep",
                    "description": (
                        "Wait without polling. Use for intentional long-running "
                        "pauses while an external task or fixed GPU becomes ready."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "seconds": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": MAX_SLEEP_SECONDS,
                            }
                        },
                        "required": ["seconds"],
                        "additionalProperties": False,
                    },
                }
            ]
        }
    elif method == "tools/call":
        params = request.get("params") or {}
        if params.get("name") != "sleep":
            result = text_result("unknown tool", is_error=True)
        else:
            seconds = (params.get("arguments") or {}).get("seconds")
            if (
                isinstance(seconds, bool)
                or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds)
                or seconds < 0
                or seconds > MAX_SLEEP_SECONDS
            ):
                result = text_result(
                    "seconds must be a finite number between 0 and 86400",
                    is_error=True,
                )
            else:
                time.sleep(float(seconds))
                result = text_result(f"slept {seconds} seconds")
    else:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": "method not found"},
        }
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main() -> int:
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
            response = handle_request(request)
        except (ValueError, json.JSONDecodeError) as exc:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": str(exc)},
            }
        if response is not None:
            print(json.dumps(response, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
