"""Single canonical registry of supported base models across Math, Code, Tool-use, and Joint."""

from __future__ import annotations

BASE_MODEL_IDS: tuple[str, ...] = (
    "Qwen3-4B-Base",
    "SmolLM3-3B-Base",
    "Granite-3.3-2B-Base",
)

MODEL_TO_VARIANT: dict[str, str] = {
    "Qwen3-4B-Base": "qwen3_4b",
    "SmolLM3-3B-Base": "smollm3",
    "Granite-3.3-2B-Base": "granite",
}

VARIANT_TO_MODEL: dict[str, str] = {v: k for k, v in MODEL_TO_VARIANT.items()}

MODEL_TO_TOOL_PARSER: dict[str, str] = {
    "Qwen3-4B-Base": "hermes",
    "SmolLM3-3B-Base": "qwen3_xml",
    "Granite-3.3-2B-Base": "granite",
}
