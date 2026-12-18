#!/usr/bin/env python3
import argparse
from pathlib import Path


LEGACY_MARKER = "# Native harness: keep merged-export stopping behavior aligned with the tokenizer."
MARKER = "# Native harness v2: preserve list-valued EOS and align merged-export stopping with tokenizer."
ANCHOR = "    model = load_model(tokenizer, model_args, finetuning_args)  # must after fixing tokenizer to resize vocab\n"

LEGACY_BLOCK = f"""

    {LEGACY_MARKER}
    if tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.eos_token_id = tokenizer.eos_token_id
"""

LEGACY_PATCH = ANCHOR + LEGACY_BLOCK

PATCH_BLOCK = f"""

    {MARKER}
    if tokenizer.eos_token_id is not None:
        def _ptbp_merge_eos_ids(existing, tok_eos, model_type):
            tok_list = list(tok_eos) if isinstance(tok_eos, (list, tuple)) else [tok_eos]
            is_smollm3 = str(model_type or "").lower() == "smollm3"
            merged = []
            if isinstance(existing, (list, tuple)):
                for item in list(existing) + tok_list:
                    if isinstance(item, int) and not isinstance(item, bool) and item not in merged:
                        merged.append(item)
            else:
                for item in tok_list:
                    if isinstance(item, int) and not isinstance(item, bool) and item not in merged:
                        merged.append(item)
            if is_smollm3:
                im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
                if isinstance(im_end_id, int) and not isinstance(im_end_id, bool) and im_end_id >= 0 and im_end_id not in merged:
                    merged.append(im_end_id)
            if len(merged) > 1:
                return merged
            return merged[0] if merged else tok_eos
        _ptbp_model_type = getattr(model.config, "model_type", None)
        _ptbp_cfg_eos = _ptbp_merge_eos_ids(
            getattr(model.config, "eos_token_id", None), tokenizer.eos_token_id, _ptbp_model_type
        )
        model.config.eos_token_id = _ptbp_cfg_eos
        if getattr(model, "generation_config", None) is not None:
            _ptbp_gen_existing = getattr(model.generation_config, "eos_token_id", None)
            if _ptbp_gen_existing is None:
                _ptbp_gen_existing = _ptbp_cfg_eos
            model.generation_config.eos_token_id = _ptbp_merge_eos_ids(
                _ptbp_gen_existing, tokenizer.eos_token_id, _ptbp_model_type
            )
"""

PATCH = ANCHOR + PATCH_BLOCK


def patch_llamafactory(root: Path) -> str:
    path = root / "src" / "llamafactory" / "train" / "tuner.py"
    if not path.is_file():
        return f"skipped: LLaMA-Factory exporter not found under {root}"

    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        return f"unchanged: {path}"
    if LEGACY_PATCH in source:
        path.write_text(source.replace(LEGACY_PATCH, PATCH, 1), encoding="utf-8")
        return f"migrated: {path}"
    if LEGACY_MARKER in source:
        raise RuntimeError(
            f"cannot safely migrate modified legacy LLaMA-Factory exporter patch in {path}"
        )
    if source.count(ANCHOR) != 1:
        raise RuntimeError(f"cannot safely patch LLaMA-Factory exporter; expected one anchor in {path}")

    path.write_text(source.replace(ANCHOR, PATCH, 1), encoding="utf-8")
    return f"patched: {path}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply posttrain-environment runtime source compatibility fixes.")
    parser.add_argument("--llamafactory-root", required=True)
    args = parser.parse_args()
    print(patch_llamafactory(Path(args.llamafactory_root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
