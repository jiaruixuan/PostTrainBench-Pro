#!/usr/bin/env python3
"""Attach immutable evaluator identity and neutral evaluation scope to a summary."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"expected a JSON object: {path}")
    return value


def write_atomic(path: Path, value: dict) -> None:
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
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol-id", required=True)
    parser.add_argument("--protocol-hash", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    summary_path = out / "summary.json"
    generation = read_json(out / "generation_config.json")
    diagnostics = read_json(out / "diagnostics.json")
    summary = read_json(summary_path)
    if generation.get("protocol_id") != args.protocol_id or generation.get("protocol_hash") != args.protocol_hash:
        raise SystemExit("generation protocol identity mismatch")
    if diagnostics.get("protocol_id") != args.protocol_id or diagnostics.get("protocol_hash") != args.protocol_hash:
        raise SystemExit("diagnostics protocol identity mismatch")

    limit = generation.get("limit_per_benchmark")
    if limit is not None:
        limit = int(limit)
    summary["evaluation_protocol"] = {
        "protocol_id": args.protocol_id,
        "protocol_hash": args.protocol_hash,
        "model": generation.get("model") or args.model,
        "scope": "full" if limit is None else "subset",
        "limit_per_benchmark": limit,
        "subset_seed": generation.get("subset_seed"),
        "subset_strategy": generation.get("subset_strategy"),
        "prompt_contract_path": generation.get("prompt_contract_path"),
        "prompt_contract_sha256": generation.get("prompt_contract_sha256"),
    }
    summary["output_diagnostics"] = {
        "path": str(out / "diagnostics.json"),
        "non_blocking": True,
        "overall": diagnostics.get("overall"),
    }
    write_atomic(summary_path, summary)
    print(json.dumps({"summary": str(summary_path), "scope": summary["evaluation_protocol"]["scope"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
