#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path


def canonical_hash(protocol: dict) -> str:
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    generation = protocol["generation"]
    subset = protocol["subset"]
    contract = protocol["prompt_contract"]
    record = {
        "id": protocol["id"],
        "hash": canonical_hash(protocol),
        "default_subset_seed": int(subset["default_seed"]),
        "max_new_tokens": int(generation["max_new_tokens"]),
        "max_model_len": int(generation["max_model_len"]),
        "prompt_contract_path": contract["path"],
        "prompt_contract_sha256": contract["sha256"],
    }
    if args.json:
        print(json.dumps(record, sort_keys=True))
        return 0
    for key in (
        "id",
        "hash",
        "default_subset_seed",
        "max_new_tokens",
        "max_model_len",
        "prompt_contract_path",
        "prompt_contract_sha256",
    ):
        print(record[key])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
