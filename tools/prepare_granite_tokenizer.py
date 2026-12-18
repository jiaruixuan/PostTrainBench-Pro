#!/usr/bin/env python3
"""Prepare a freshly downloaded `ibm-granite/granite-3.3-2b-base` directory for
PostTrainBench-Pro (Math, Code, and Tool-use).

Why this is needed:
  IBM's `granite-3.3-2b-base` weight matrix already has `vocab_size = 49159`,
  reserving token IDs 49152..49158 for the 7 official Granite role/tool tokens,
  and ID 0 for `<|end_of_text|>`, but the Hugging Face Base repo ships a bare
  tokenizer without those 7 tokens or `chat_template.jinja`.

This script updates ONLY the tokenizer metadata files (model weights are never
touched):
  1. Aligns token ID 0 to `<|end_of_text|>` (BOS/EOS/PAD/UNK) matching IBM's
     official `granite-3.3-2b-instruct` tokenizer.
  2. Registers the 7 official Granite special tokens at IDs 49152..49158.
  3. Installs `env_specs/granite_chat_template.jinja` (official Granite template
     with lossless OpenAI assistant `tool_calls` history) into both
     `chat_template.jinja` and `tokenizer_config.json`.

Usage:
    python3 tools/prepare_granite_tokenizer.py --model-dir /path/to/base-models/Granite-3.3-2B-Base
    python3 tools/prepare_granite_tokenizer.py --model-dir /path/to/base-models/Granite-3.3-2B-Base --check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO_ROOT / "env_specs/granite_chat_template.jinja"

NATIVE_TOKENS: tuple[tuple[int, str], ...] = (
    (49152, "<|start_of_role|>"),
    (49153, "<|end_of_role|>"),
    (49154, "<|tool_call|>"),
    (49155, "<|start_of_cite|>"),
    (49156, "<|end_of_cite|>"),
    (49157, "<|start_of_plugin|>"),
    (49158, "<|end_of_plugin|>"),
)
EOS_TOKEN = "<|end_of_text|>"


def _token_entry(content: str, token_id: int | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "content": content,
        "lstrip": False,
        "normalized": False,
        "rstrip": False,
        "single_word": False,
        "special": True,
    }
    if token_id is not None:
        entry["id"] = token_id
    return entry


def check_granite_dir(model_dir: Path) -> list[str]:
    issues: list[str] = []
    expected_template = TEMPLATE_PATH.read_text(encoding="utf-8")

    for req in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        if not (model_dir / req).is_file():
            issues.append(f"missing {req}")
    if issues:
        return issues

    if (model_dir / "chat_template.jinja").read_text(encoding="utf-8") != expected_template:
        issues.append("chat_template.jinja does not match env_specs/granite_chat_template.jinja")

    tcfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
        if tcfg.get(key) != EOS_TOKEN:
            issues.append(f"tokenizer_config.json {key}={tcfg.get(key)!r} != {EOS_TOKEN!r}")
    if tcfg.get("chat_template") != expected_template:
        issues.append("tokenizer_config.json chat_template mismatch")
    atd = tcfg.get("added_tokens_decoder") or {}
    for tid, content in NATIVE_TOKENS:
        if (atd.get(str(tid)) or {}).get("content") != content:
            issues.append(f"tokenizer_config.json missing token {tid}:{content}")

    tok = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry["content"] for entry in tok.get("added_tokens", []) if "id" in entry}
    if by_id.get(0) != EOS_TOKEN:
        issues.append(f"tokenizer.json id 0 is {by_id.get(0)!r}, expected {EOS_TOKEN!r}")
    for tid, content in NATIVE_TOKENS:
        if by_id.get(tid) != content:
            issues.append(f"tokenizer.json missing added token {tid}:{content}")

    return issues


def prepare_granite_dir(model_dir: Path) -> None:
    for req in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if not (model_dir / req).is_file():
            raise SystemExit(f"prepare_granite_tokenizer: missing {model_dir / req}")

    template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    (model_dir / "chat_template.jinja").write_text(template_text, encoding="utf-8")

    # 1. tokenizer.json
    tok_path = model_dir / "tokenizer.json"
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    added = list(tok.get("added_tokens", []))
    by_id = {entry["id"]: i for i, entry in enumerate(added) if "id" in entry}
    if 0 in by_id:
        added[by_id[0]] = _token_entry(EOS_TOKEN, 0)
    else:
        added.insert(0, _token_entry(EOS_TOKEN, 0))
        by_id = {entry["id"]: i for i, entry in enumerate(added) if "id" in entry}
    for tid, content in NATIVE_TOKENS:
        if tid in by_id:
            added[by_id[tid]] = _token_entry(content, tid)
        else:
            added.append(_token_entry(content, tid))
    added.sort(key=lambda e: e.get("id", 0))
    tok["added_tokens"] = added
    # Also update vocab entry for ID 0 if present as <|endoftext|>
    vocab = (tok.get("model") or {}).get("vocab")
    if isinstance(vocab, dict) and vocab.get("<|endoftext|>") == 0:
        vocab[EOS_TOKEN] = vocab.pop("<|endoftext|>")
    tok_path.write_text(json.dumps(tok, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. tokenizer_config.json
    tcfg_path = model_dir / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
    atd = dict(tcfg.get("added_tokens_decoder") or {})
    atd["0"] = _token_entry(EOS_TOKEN)
    for tid, content in NATIVE_TOKENS:
        atd[str(tid)] = _token_entry(content)
    tcfg["added_tokens_decoder"] = atd
    tcfg["additional_special_tokens"] = [content for _, content in NATIVE_TOKENS]
    tcfg["add_bos_token"] = False
    tcfg["bos_token"] = EOS_TOKEN
    tcfg["eos_token"] = EOS_TOKEN
    tcfg["pad_token"] = EOS_TOKEN
    tcfg["unk_token"] = EOS_TOKEN
    tcfg["errors"] = "replace"
    tcfg["extra_special_tokens"] = {}
    tcfg["chat_template"] = template_text
    tcfg_path.write_text(json.dumps(tcfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. special_tokens_map.json
    stm_path = model_dir / "special_tokens_map.json"
    eos_obj = {
        "content": EOS_TOKEN,
        "lstrip": False,
        "normalized": False,
        "rstrip": False,
        "single_word": False,
    }
    stm = {
        "additional_special_tokens": [content for _, content in NATIVE_TOKENS],
        "bos_token": dict(eos_obj),
        "eos_token": dict(eos_obj),
        "pad_token": dict(eos_obj),
        "unk_token": dict(eos_obj),
    }
    stm_path.write_text(json.dumps(stm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Granite-3.3-2B-Base tokenizer for PostTrainBench-Pro.")
    parser.add_argument("--model-dir", required=True, type=Path, help="Path to local Granite-3.3-2B-Base directory.")
    parser.add_argument("--check", action="store_true", help="Verify only; do not modify files.")
    args = parser.parse_args(argv)

    model_dir = args.model_dir.resolve()
    if args.check:
        issues = check_granite_dir(model_dir)
        if issues:
            for item in issues:
                print(f"[FAIL] {item}")
            return 1
        print(f"[OK] {model_dir} has official Granite native tokens (49152..49158) and lossless chat_template.jinja")
        return 0

    prepare_granite_dir(model_dir)
    issues = check_granite_dir(model_dir)
    if issues:
        raise SystemExit(f"prepare_granite_tokenizer verification failed: {issues}")
    print(f"Prepared {model_dir} (weights untouched; registered 7 native tokens + chat_template.jinja)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
