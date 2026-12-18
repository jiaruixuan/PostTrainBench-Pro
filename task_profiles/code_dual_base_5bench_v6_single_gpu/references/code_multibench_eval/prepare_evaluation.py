#!/usr/bin/env python3
"""Prevent an output directory from mixing generations from different requests."""

import argparse
import json
import os
import tempfile
from pathlib import Path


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
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol-id", required=True)
    parser.add_argument("--protocol-hash", required=True)
    parser.add_argument("--prompt-contract-sha256", required=True)
    parser.add_argument("--limit", default="")
    parser.add_argument("--subset-seed", required=True, type=int)
    parser.add_argument("--max-new-tokens", required=True, type=int)
    parser.add_argument("--max-model-len", required=True, type=int)
    args = parser.parse_args()

    limit = None if args.limit == "" else int(args.limit)
    if limit is not None and limit <= 0:
        raise SystemExit("LIMIT_PER_BENCH must be a positive integer")
    request = {
        "schema_version": 1,
        "model": os.path.realpath(args.model),
        "protocol_id": args.protocol_id,
        "protocol_hash": args.protocol_hash,
        "prompt_contract_sha256": args.prompt_contract_sha256,
        "limit_per_benchmark": limit,
        "subset_seed": args.subset_seed,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
    }

    out = Path(args.out)
    request_path = out / "evaluation_request.json"
    if request_path.is_file():
        existing = json.loads(request_path.read_text(encoding="utf-8"))
        if existing != request:
            raise SystemExit(
                "evaluation output directory belongs to a different request; "
                "choose a new OUT directory"
            )
        print(f"evaluation_request=reused path={request_path}")
        return 0
    answers = out / "answers"
    if answers.is_dir() and any(path.stat().st_size for path in answers.glob("*.jsonl")):
        raise SystemExit(
            "generated answers exist without evaluation_request.json; choose a new OUT directory"
        )
    write_atomic(request_path, request)
    print(f"evaluation_request=created path={request_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
