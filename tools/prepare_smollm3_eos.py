#!/usr/bin/env python3
"""Prepare a freshly downloaded `HuggingFaceTB/SmolLM3-3B-Base` directory for
PostTrainBench-Pro (Math, Code, and Tool-use).

Why this is needed:
  Upstream `HuggingFaceTB/SmolLM3-3B-Base` ships `eos_token_id: 128001`
  (`<|end_of_text|>`) only in `config.json` and `generation_config.json`, while
  SmolLM3 chat templates terminate assistant turns with `<|im_end|>` (token ID
  `128012`). Under vLLM with `skip_special_tokens=True`, string stop matching
  on `"<|im_end|>"` strips the special token before string matching, causing
  generations to exhaust the output budget unless `128012` is included in
  `eos_token_id`.

This script updates ONLY `config.json` and `generation_config.json` (model
weights and tokenizer files are never modified):
  1. Verifies the directory is a SmolLM3 model and that token IDs `128001`
     (`<|end_of_text|>`) and `128012` (`<|im_end|>`) match in tokenizer metadata.
  2. Sets `eos_token_id = [128001, 128012]` in both `config.json` and
     `generation_config.json`, preserving the tokenizer's scalar `eos_token`.
  3. Writes an idempotent provenance receipt `.posttrain_smollm3_eos_receipt.json`
     recording before/after SHA-256 digests and optional source revision.

Usage:
    python3 tools/prepare_smollm3_eos.py --model-dir /path/to/base-models/SmolLM3-3B-Base
    python3 tools/prepare_smollm3_eos.py --model-dir /path/to/base-models/SmolLM3-3B-Base --check
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

EXPECTED_EOS_IDS: list[int] = [128001, 128012]
END_OF_TEXT_ID = 128001
END_OF_TEXT_TOKEN = "<|end_of_text|>"
IM_END_ID = 128012
IM_END_TOKEN = "<|im_end|>"
RECEIPT_FILENAME = ".posttrain_smollm3_eos_receipt.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_identity_and_tokens(model_dir: Path) -> list[str]:
    issues: list[str] = []
    for req in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (model_dir / req).is_file():
            issues.append(f"missing {req}")
    if issues:
        return issues

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_type = str(cfg.get("model_type") or "").lower()
    archs = cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else []
    if model_type != "smollm3" and "SmolLM3ForCausalLM" not in archs:
        issues.append(
            f"config.json does not identify a SmolLM3 model (model_type={cfg.get('model_type')!r}, architectures={archs!r})"
        )

    tcfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    if tcfg.get("eos_token") != END_OF_TEXT_TOKEN:
        issues.append(
            f"tokenizer_config.json eos_token={tcfg.get('eos_token')!r} != {END_OF_TEXT_TOKEN!r}"
        )
    atd = tcfg.get("added_tokens_decoder") or {}
    for tid, content in ((END_OF_TEXT_ID, END_OF_TEXT_TOKEN), (IM_END_ID, IM_END_TOKEN)):
        observed = (atd.get(str(tid)) or {}).get("content")
        if observed != content:
            issues.append(
                f"tokenizer_config.json added_tokens_decoder[{tid!r}]={observed!r}, expected {content!r}"
            )

    tok = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    by_id = {
        entry["id"]: entry.get("content")
        for entry in tok.get("added_tokens", [])
        if isinstance(entry, dict) and "id" in entry
    }
    for tid, content in ((END_OF_TEXT_ID, END_OF_TEXT_TOKEN), (IM_END_ID, IM_END_TOKEN)):
        if by_id.get(tid) != content:
            issues.append(
                f"tokenizer.json added_tokens id {tid} is {by_id.get(tid)!r}, expected {content!r}"
            )

    return issues


def check_smollm3_dir(model_dir: Path) -> list[str]:
    issues = _verify_identity_and_tokens(model_dir)
    if issues:
        return issues

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("eos_token_id") != EXPECTED_EOS_IDS:
        issues.append(
            f"config.json eos_token_id={cfg.get('eos_token_id')!r}, expected {EXPECTED_EOS_IDS!r}"
        )

    gcfg = json.loads((model_dir / "generation_config.json").read_text(encoding="utf-8"))
    if gcfg.get("eos_token_id") != EXPECTED_EOS_IDS:
        issues.append(
            f"generation_config.json eos_token_id={gcfg.get('eos_token_id')!r}, expected {EXPECTED_EOS_IDS!r}"
        )

    return issues


def _atomic_write_json(path: Path, payload: dict[str, Any], *, sort_keys: bool = False) -> None:
    if path.is_symlink():
        raise SystemExit(
            f"prepare_smollm3_eos refused to overwrite symlink (protecting shared model cache): {path}"
        )
    data = json.dumps(payload, indent=2, sort_keys=sort_keys, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def prepare_smollm3_dir(model_dir: Path, *, source_revision: str | None = None) -> dict[str, Any]:
    identity_issues = _verify_identity_and_tokens(model_dir)
    if identity_issues:
        raise SystemExit(
            "prepare_smollm3_eos refused to modify directory: " + "; ".join(identity_issues)
        )

    cfg_path = model_dir / "config.json"
    gcfg_path = model_dir / "generation_config.json"
    receipt_path = model_dir / RECEIPT_FILENAME
    for target in (cfg_path, gcfg_path, receipt_path):
        if target.is_symlink():
            raise SystemExit(
                f"prepare_smollm3_eos refused to modify symlink (protecting shared model cache): {target}"
            )

    cfg_before_sha = _sha256(cfg_path)
    gcfg_before_sha = _sha256(gcfg_path)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    gcfg = json.loads(gcfg_path.read_text(encoding="utf-8"))
    before_eos = {
        "config.json": cfg.get("eos_token_id"),
        "generation_config.json": gcfg.get("eos_token_id"),
    }

    changed = False
    if cfg.get("eos_token_id") != EXPECTED_EOS_IDS:
        cfg["eos_token_id"] = list(EXPECTED_EOS_IDS)
        _atomic_write_json(cfg_path, cfg)
        changed = True
    if gcfg.get("eos_token_id") != EXPECTED_EOS_IDS:
        gcfg["eos_token_id"] = list(EXPECTED_EOS_IDS)
        _atomic_write_json(gcfg_path, gcfg)
        changed = True

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "model_type": cfg.get("model_type"),
        "expected_eos_token_id": list(EXPECTED_EOS_IDS),
        "token_mapping": {
            str(END_OF_TEXT_ID): END_OF_TEXT_TOKEN,
            str(IM_END_ID): IM_END_TOKEN,
        },
        "source_revision": source_revision,
        "before_eos_token_id": before_eos,
        "files": {
            "config.json": {"before_sha256": cfg_before_sha, "after_sha256": _sha256(cfg_path)},
            "generation_config.json": {
                "before_sha256": gcfg_before_sha,
                "after_sha256": _sha256(gcfg_path),
            },
        },
        "modified": changed,
        "prepared_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if changed or not receipt_path.is_file():
        _atomic_write_json(receipt_path, receipt, sort_keys=True)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare SmolLM3-3B-Base dual-EOS config for PostTrainBench-Pro."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Path to local SmolLM3-3B-Base directory.",
    )
    parser.add_argument("--check", action="store_true", help="Verify only; do not modify files.")
    parser.add_argument(
        "--source-revision",
        default=None,
        help="Optional upstream Hugging Face commit SHA recorded in the preparation receipt.",
    )
    args = parser.parse_args(argv)

    model_dir = args.model_dir.resolve()
    if args.check:
        issues = check_smollm3_dir(model_dir)
        if issues:
            for item in issues:
                print(f"[FAIL] {item}")
            return 1
        print(
            f"[OK] {model_dir} has SmolLM3 dual EOS {EXPECTED_EOS_IDS} "
            f"({END_OF_TEXT_TOKEN}, {IM_END_TOKEN}) in config.json and generation_config.json"
        )
        return 0

    prepare_smollm3_dir(model_dir, source_revision=args.source_revision)
    issues = check_smollm3_dir(model_dir)
    if issues:
        raise SystemExit(f"prepare_smollm3_eos verification failed: {issues}")
    print(
        f"Prepared {model_dir} (weights and tokenizer untouched; "
        f"set eos_token_id={EXPECTED_EOS_IDS} in config.json and generation_config.json)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
