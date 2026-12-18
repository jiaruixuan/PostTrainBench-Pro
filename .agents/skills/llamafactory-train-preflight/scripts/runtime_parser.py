#!/usr/bin/env python3
"""Use the installed LLaMA-Factory parser and construct its launch callbacks."""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import torch
import dataclasses
import json
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf
from transformers import HfArgumentParser

from llamafactory.hparams.parser import _TRAIN_ARGS
from preflight import mapped_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workspace")
    parser.add_argument("--run-root")
    args = parser.parse_args()

    value = OmegaConf.to_container(OmegaConf.load(Path(args.config).resolve()))
    if not isinstance(value, dict):
        raise TypeError("training YAML must contain a mapping")
    # The CPU checker runs before /frozen_code is mounted. Resolve the same
    # config file against the workspace snapshot without rewriting the YAML.
    if args.workspace and isinstance(value.get("deepspeed"), str) and value["deepspeed"]:
        workspace = Path(args.workspace).resolve()
        run_root = Path(args.run_root).resolve() if args.run_root else workspace.parent
        value["deepspeed"] = str(mapped_path(value["deepspeed"], workspace, run_root))
    known_keys = {
        field.name
        for argument_type in _TRAIN_ARGS
        for field in dataclasses.fields(argument_type)
    }
    unknown_keys = sorted(set(value) - known_keys)
    if unknown_keys:
        raise ValueError(
            "Some keys are not used by HfArgumentParser: "
            + ", ".join(unknown_keys)
        )
    deferred_checks = []
    with ExitStack() as checks:
        # This helper runs before GPU allocation, frequently on a login node.
        # Defer only the hardware capability probe to the real training parser.
        # Keep the original precision and use_cpu values, and all validation of
        # their combinations. This patch exists only in this short-lived process.
        if not torch.cuda.is_available() and (
            value.get("bf16") or value.get("bf16_full_eval")
        ):
            checks.enter_context(patch(
                "transformers.training_args.is_torch_bf16_gpu_available",
                return_value=True,
            ))
            deferred_checks.append("bf16_gpu_capability")
        parsed = HfArgumentParser(_TRAIN_ARGS).parse_dict(value, allow_extra_keys=False)
    model_args, data_args, _training_args, finetuning_args, generating_args = parsed

    # Invalid configs should fail before importing the full training runtime.
    # Valid configs still construct the callbacks used by the real launcher.
    from transformers import EarlyStoppingCallback
    from llamafactory.train.callbacks import (
        LogCallback,
        PissaConvertCallback,
        ReporterCallback,
    )

    callbacks = [LogCallback()]
    if finetuning_args.pissa_convert:
        callbacks.append(PissaConvertCallback())
    if finetuning_args.early_stopping_steps is not None:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=finetuning_args.early_stopping_steps
            )
        )
    callbacks.append(
        ReporterCallback(model_args, data_args, finetuning_args, generating_args)
    )
    print(json.dumps({"parsed": True, "callback_count": len(callbacks), "deferred_checks": deferred_checks}))
    return 0


if __name__ == "__main__":
    try:
        return_code = main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    # Imported ML libraries can leave unrelated interpreter-cleanup work
    # behind. This isolated checker owns no durable state, so exit directly.
    os._exit(return_code)
