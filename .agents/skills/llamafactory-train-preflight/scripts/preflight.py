#!/usr/bin/env python3
"""Static preflight for LLaMA-Factory jobs in posttrain-environment."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def parse_scalar(value: str):
    value = value.strip()
    if not value:
        return ""
    # JSON objects are valid YAML values (including inline DeepSpeed configs).
    # Parse before shlex removes the quotes that distinguish them from paths.
    if value.startswith("{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    try:
        tokens = shlex.split(value, comments=True, posix=True)
    except ValueError:
        tokens = []
    if len(tokens) == 1:
        value = tokens[0]
    lowered = value.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none", "~"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def read_flat_yaml(path: Path) -> dict:
    result = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if raw[:1].isspace() or ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"{path}:{lineno}: empty YAML key")
        result[key] = parse_scalar(value)
    return result


class Report:
    def __init__(self):
        self.errors: list[tuple[str, str]] = []
        self.warnings: list[tuple[str, str]] = []
        self.checked_records = 0
        self.schema_types: dict[str, dict[str, int]] = {}

    def error(self, code: str, message: str):
        self.errors.append((code, message))

    def warn(self, code: str, message: str):
        self.warnings.append((code, message))

    def observe_schema(self, value, path: str = "$", row: int = 0):
        if value is None:
            return
        if isinstance(value, dict):
            kind = "object"
        elif isinstance(value, list):
            kind = "array"
        elif isinstance(value, bool):
            kind = "boolean"
        elif isinstance(value, (int, float)):
            kind = "number"
        elif isinstance(value, str):
            kind = "string"
        else:
            kind = type(value).__name__
        self.schema_types.setdefault(path, {}).setdefault(kind, row)
        if isinstance(value, dict):
            for key, item in value.items():
                self.observe_schema(item, f"{path}/{key}", row)
        elif isinstance(value, list):
            for item in value:
                self.observe_schema(item, f"{path}/[]", row)

    def validate_schema_types(self):
        for path, kinds in sorted(self.schema_types.items()):
            if len(kinds) <= 1:
                continue
            evidence = ", ".join(f"{kind}@row{row}" for kind, row in sorted(kinds.items()))
            self.error(
                "LF-DATA-TYPE-DRIFT",
                f"JSON column {path} changes type ({evidence}); datasets/pyarrow will reject it",
            )

    def emit(self):
        display_limit = 20
        for code, message in self.errors[:display_limit]:
            print(f"ERROR {code}: {message}")
        if len(self.errors) > display_limit:
            print(f"ERROR LF-ERRORS-OMITTED: {len(self.errors) - display_limit} additional errors")
        for code, message in self.warnings:
            print(f"WARNING {code}: {message}")
        if self.errors:
            print(f"PREFLIGHT FAIL errors={len(self.errors)} warnings={len(self.warnings)}")
            return 1
        print(
            "PREFLIGHT PASS "
            f"errors=0 warnings={len(self.warnings)} checked_records={self.checked_records}"
        )
        return 0


def mapped_path(raw: str, workspace: Path, run_root: Path) -> Path:
    if raw == "/frozen_code":
        return workspace
    if raw.startswith("/frozen_code/"):
        return workspace / raw.removeprefix("/frozen_code/")
    if raw == "/run/workspace":
        return workspace
    if raw.startswith("/run/workspace/"):
        return workspace / raw.removeprefix("/run/workspace/")
    if raw == "/run/env_source":
        return run_root / "env_source"
    if raw.startswith("/run/env_source/"):
        return run_root / "env_source" / raw.removeprefix("/run/env_source/")
    path = Path(raw)
    return path if path.is_absolute() else workspace / path


def approved_data_path(raw: str, approved_source: Path) -> Path:
    relative = raw.removeprefix("/approved_data").lstrip("/")
    if approved_source.is_dir():
        return approved_source / relative
    if not relative or Path(relative).name == approved_source.name:
        return approved_source
    return approved_source.parent / relative


def validate_sharegpt_record(record: object, dataset: dict, row: int, report: Report):
    if dataset.get("formatting") != "sharegpt" or not isinstance(record, dict):
        return
    columns = dataset.get("columns") if isinstance(dataset.get("columns"), dict) else {}
    tags = dataset.get("tags") if isinstance(dataset.get("tags"), dict) else {}
    messages_key = columns.get("messages", "conversations")
    role_key = tags.get("role_tag", "from")
    content_key = tags.get("content_tag", "value")
    role_values = {
        "user": tags.get("user_tag", "human"),
        "assistant": tags.get("assistant_tag", "gpt"),
        "observation": tags.get("observation_tag", "observation"),
        "function": tags.get("function_tag", "function_call"),
        "system": tags.get("system_tag", "system"),
    }
    messages = record.get(messages_key)
    if not isinstance(messages, list) or not messages:
        report.error("LF-SHAREGPT-MESSAGES", f"row {row} has no nonempty {messages_key!r} list")
        return
    body = messages
    if isinstance(messages[0], dict) and messages[0].get(role_key) == role_values["system"]:
        body = messages[1:]
    odd = {role_values["user"], role_values["observation"]}
    even = {role_values["assistant"], role_values["function"]}
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            report.error("LF-SHAREGPT-MESSAGE", f"row {row} message {index} is not an object")
            return
        if role_key not in message or content_key not in message:
            report.error(
                "LF-SHAREGPT-TAGS",
                f"row {row} message {index} lacks configured {role_key!r}/{content_key!r} tags",
            )
            return
        if not isinstance(message[content_key], str):
            report.error("LF-SHAREGPT-CONTENT", f"row {row} message {index} content is not a string")
            return
    ranking = dataset.get("ranking", False)
    expected_parity = 1 if ranking else 0
    if not body or len(body) % 2 != expected_parity:
        detail = ("ranking prompt must end with a user/observation turn"
                  if ranking else "does not end with a trainable response")
        report.error("LF-SHAREGPT-TURNS", f"row {row} {detail}")
        return
    for index, message in enumerate(body):
        expected = odd if index % 2 == 0 else even
        if message[role_key] not in expected:
            report.error(
                "LF-SHAREGPT-ROLES",
                f"row {row} message {index} has invalid alternating role {message[role_key]!r}",
            )
            return
    if ranking:
        # LLaMA-Factory's SharegptDatasetConverter keeps the odd-length
        # conversation as the prompt and reads the two responses separately.
        for label in ("chosen", "rejected"):
            column = columns.get(label)
            if not isinstance(column, str) or not column:
                report.error("LF-SHAREGPT-RANKING", f"row {row} lacks a configured {label!r} column")
                return
            response = record.get(column)
            if not isinstance(response, dict):
                report.error("LF-SHAREGPT-RANKING", f"row {row} {label} response is not an object")
                return
            if role_key not in response or content_key not in response:
                report.error("LF-SHAREGPT-TAGS", f"row {row} {label} response lacks configured tags")
                return
            if response[role_key] not in even:
                report.error("LF-SHAREGPT-ROLES", f"row {row} {label} response has an invalid role")
                return
            if not isinstance(response[content_key], str):
                report.error("LF-SHAREGPT-CONTENT", f"row {row} {label} response content is not a string")
                return


def validate_json_file(path: Path, report: Report, dataset: dict):
    if not path.is_file():
        report.error("LF-DATA-MISSING", f"dataset file is not visible before launch: {path}")
        return
    suffix = path.suffix.lower()
    if suffix not in {".json", ".jsonl"}:
        report.error("LF-DATA-SUFFIX", f"LLaMA-Factory dataset must be .json or .jsonl: {path}")
        return
    try:
        if suffix == ".json":
            text = path.read_text(encoding="utf-8")
            stripped = text.lstrip()
            decoder = json.JSONDecoder()
            value, end = decoder.raw_decode(stripped)
            if stripped[end:].strip():
                report.error(
                    "LF-DATA-JSON-TRAILING",
                    f"{path} contains multiple JSON values; rename/materialize it as .jsonl",
                )
                return
            records = value if isinstance(value, list) else [value]
            for row, record in enumerate(records, 1):
                report.checked_records += 1
                report.observe_schema(record, row=row)
                validate_sharegpt_record(record, dataset, row, report)
        else:
            with path.open(encoding="utf-8") as handle:
                for lineno, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise json.JSONDecodeError(
                            f"line {lineno}: {exc.msg}", exc.doc, exc.pos
                        ) from exc
                    report.checked_records += 1
                    report.observe_schema(value, row=lineno)
                    validate_sharegpt_record(value, dataset, lineno, report)
    except (UnicodeError, json.JSONDecodeError) as exc:
        report.error("LF-DATA-PARSE", f"{path}: {exc}")


def validate_dataset(
    config: dict, workspace: Path, run_root: Path, approved_source: Path, report: Report
):
    dataset_names = config.get("dataset")
    dataset_dir = config.get("dataset_dir")
    if not isinstance(dataset_names, str) or not dataset_names.strip():
        report.error("LF-DATASET-NAME", "training YAML must set dataset")
        return
    if not isinstance(dataset_dir, str) or not dataset_dir.strip():
        report.error("LF-DATASET-DIR", "training YAML must set dataset_dir")
        return
    if dataset_dir == "/approved_data" or dataset_dir.startswith("/approved_data/"):
        dataset_dir_path = approved_data_path(dataset_dir, approved_source)
    else:
        dataset_dir_path = mapped_path(dataset_dir, workspace, run_root)
    info_path = dataset_dir_path / "dataset_info.json"
    if not info_path.is_file():
        report.error("LF-DATASET-INFO", f"dataset_info.json is not visible at {info_path}")
        return
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report.error("LF-DATASET-INFO-PARSE", f"{info_path}: {exc}")
        return
    for name in (item.strip() for item in dataset_names.split(",")):
        item = info.get(name)
        if not isinstance(item, dict):
            report.error("LF-DATASET-ENTRY", f"dataset_info.json has no object for {name!r}")
            continue
        file_name = item.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            report.error("LF-DATASET-FILE", f"dataset {name!r} has no file_name")
            continue
        if file_name == "/approved_data" or file_name.startswith("/approved_data/"):
            data_path = approved_data_path(file_name, approved_source)
        else:
            raw_path = Path(file_name)
            data_path = raw_path if raw_path.is_absolute() else dataset_dir_path / raw_path
        validate_json_file(data_path, report, item)


def validate_paths(config: dict, workspace: Path, run_root: Path, report: Report):
    deepspeed = config.get("deepspeed")
    if isinstance(deepspeed, str) and deepspeed:
        path = mapped_path(deepspeed, workspace, run_root)
        try:
            visible = path.is_file()
        except OSError:
            visible = False
        if not visible:
            report.error(
                "LF-DEEPSPEED-PATH",
                f"deepspeed config will not be visible from /frozen_code: {deepspeed}",
            )
    output_dir = config.get("output_dir")
    if not isinstance(output_dir, str) or not (
        output_dir == "/checkpoint" or output_dir.startswith("/checkpoint/")
    ):
        report.error(
            "LF-OUTPUT-PATH",
            "output_dir must be /checkpoint or a subdirectory so train-run preserves it",
        )
    if config.get("neat_packing") is True:
        batch_size = config.get("per_device_train_batch_size", 1)
        if batch_size != 1:
            report.error(
                "LF-NEAT-PACKING-BATCH",
                "neat_packing requires per_device_train_batch_size: 1",
            )


def validate_script(path: Path, report: Report):
    if not path.is_file():
        report.error("LF-SCRIPT-MISSING", f"training script does not exist: {path}")
        return
    completed = subprocess.run(
        ["bash", "-n", str(path)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        report.error("LF-SCRIPT-SYNTAX", completed.stderr.strip() or f"bash -n failed for {path}")
        return

    logical_text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    launcher_found = False
    for lineno, raw in enumerate(logical_text.splitlines(), 1):
        try:
            tokens = shlex.split(raw, comments=True, posix=True)
        except ValueError as exc:
            report.error("LF-SCRIPT-TOKENS", f"{path}:{lineno}: {exc}")
            continue
        if not tokens:
            continue
        if "llamafactory-cli" in tokens:
            index = tokens.index("llamafactory-cli")
            if tokens[index + 1 : index + 2] == ["train"]:
                launcher_found = True
        for index, token in enumerate(tokens):
            if Path(token).name != "timeout":
                continue
            error = validate_timeout_tokens(tokens[index + 1 :])
            if error:
                report.error("LF-TIMEOUT-ARGS", f"{path}:{lineno}: {error}")
    if not launcher_found:
        report.error(
            "LF-LAUNCHER-MISSING",
            f"{path} does not contain a llamafactory-cli train launch",
        )


def validate_timeout_tokens(tokens: list[str]) -> str | None:
    index = 0
    while index < len(tokens) and tokens[index].startswith("-"):
        token = tokens[index]
        if token in {"--foreground", "--preserve-status", "--verbose"}:
            index += 1
            continue
        if token in {"-k", "--kill-after", "-s", "--signal"}:
            if index + 1 >= len(tokens):
                return f"{token} requires a value"
            index += 2
            continue
        if token.startswith("--kill-after=") or token.startswith("--signal="):
            index += 1
            continue
        return f"unsupported timeout option {token!r}"
    if index >= len(tokens):
        return "timeout duration is missing"
    if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[smhd])?", tokens[index]):
        return f"invalid timeout duration {tokens[index]!r}"
    if index + 1 >= len(tokens):
        return "timeout command is missing"
    return None


def find_runtime_parser(run_root: Path) -> tuple[Path, Path] | None:
    harness = Path(__file__).resolve().parents[4]
    project = harness.parent
    python_candidates = [
        os.environ.get("LLAMAFACTORY_PREFLIGHT_PYTHON"),
        str(Path(os.environ["POSTTRAIN_BASE_ENV"]) / "bin/python")
        if os.environ.get("POSTTRAIN_BASE_ENV")
        else None,
        str(Path(os.environ["BASE_CONDA_ENV_PATH"]) / "bin/python")
        if os.environ.get("BASE_CONDA_ENV_PATH")
        else None,
        str(project / "conda_envs/base_posttrain_env/bin/python"),
    ]
    source_candidates = [
        os.environ.get("LLAMAFACTORY_PREFLIGHT_SOURCE"),
        os.environ.get("POSTTRAIN_BASE_SOURCE"),
        str(run_root / "env_source/LLaMA-Factory/src"),
        str(Path(os.environ["LLAMA_FACTORY_SRC_PATH"]) / "src")
        if os.environ.get("LLAMA_FACTORY_SRC_PATH")
        else None,
        str(project / "conda_envs/base_posttrain_env/source/LLaMA-Factory/src"),
    ]
    python_path = next(
        (Path(value) for value in python_candidates if value and Path(value).is_file()),
        None,
    )
    source_path = next(
        (Path(value) for value in source_candidates if value and Path(value).is_dir()),
        None,
    )
    if python_path is None or source_path is None:
        return None
    return python_path, source_path


def validate_runtime_parser(config_path: Path, run_root: Path, report: Report, *, workspace: Path | None = None):
    if os.environ.get("POSTTRAIN_PREFLIGHT_TEST_STATIC_ONLY") == "1":
        return
    runtime = find_runtime_parser(run_root)
    if runtime is None:
        report.error(
            "LF-RUNTIME-PARSER-MISSING",
            "production LLaMA-Factory Python/source is unavailable; activate $POSTTRAIN_BASE_ENV",
        )
        return
    python_path, source_path = runtime
    helper = Path(__file__).with_name("runtime_parser.py")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source_path) + os.pathsep + env.get("PYTHONPATH", "")
    # This CPU process only parses arguments and constructs callbacks. BLAS
    # thread pools waste login-node commit memory and can prevent torch imports
    # under strict overcommit accounting. Keep this local to the checker child;
    # training inherits its original thread settings.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = "1"
    try:
        completed = subprocess.run(
            [str(python_path), str(helper), "--config", str(config_path),
             "--workspace", str(workspace if workspace is not None else run_root / "workspace"),
             "--run-root", str(run_root)],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired:
        report.error("LF-RUNTIME-PARSER-TIMEOUT", "production parser/callback check exceeded 900s")
        return
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        report.error("LF-RUNTIME-PARSER", detail or "production parser/callback check failed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="LLaMA-Factory YAML under the workspace")
    parser.add_argument("--script", help="training shell script under the workspace")
    parser.add_argument("--data", required=True, help="same /run/data source passed to train-run")
    parser.add_argument("--workspace", default=os.environ.get("POSTTRAIN_WORKSPACE", "/run/workspace"))
    parser.add_argument(
        "--run-root",
        help="run root for offline replay; defaults to the workspace parent",
    )
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    run_root = Path(args.run_root).resolve() if args.run_root else workspace.parent
    config_path = mapped_path(args.config, workspace, run_root)
    data_path = mapped_path(args.data, workspace, run_root)
    report = Report()
    if not config_path.is_file():
        report.error("LF-CONFIG-MISSING", f"training YAML does not exist: {config_path}")
        return report.emit()
    try:
        config = read_flat_yaml(config_path)
    except (OSError, UnicodeError, ValueError) as exc:
        report.error("LF-CONFIG-PARSE", str(exc))
        return report.emit()
    validate_runtime_parser(config_path, run_root, report, workspace=workspace)
    validate_paths(config, workspace, run_root, report)
    validate_dataset(config, workspace, run_root, data_path, report)
    if args.script:
        validate_script(mapped_path(args.script, workspace, run_root), report)
    else:
        report.warn("LF-SCRIPT-UNCHECKED", "pass --script to validate shell syntax")
    report.validate_schema_types()
    return report.emit()


if __name__ == "__main__":
    sys.exit(main())
