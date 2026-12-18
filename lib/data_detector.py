#!/usr/bin/env python3
"""Canonical training-data detector (standard library only).

Both advisory preflight and mandatory snapshot approval execute this file.
Read the policy and matching functions below; see docs/data-detector.md for
agent usage. --check performs the identical scan without writing a snapshot.
"""
import hashlib, json, os, re, shutil, string, sys
check_only = len(sys.argv) > 1 and sys.argv[1] == "--check"
if check_only:
    del sys.argv[1]
src, dst, manifest, logical_root, reference_spec_config, reference_spec_run_dir = sys.argv[1:7]
if sys.argv[7] != "--":
    raise SystemExit("internal leakage-reference argument boundary is missing")
reference_roots = sys.argv[8:]
limit = int(os.environ["MAX_APPROVED_DATA_BYTES"])
allowed = {".json", ".jsonl"}
if not os.path.exists(src):
    raise SystemExit(f"data path not found: {src}")
if not check_only and os.path.exists(dst):
    raise SystemExit(f"approved data snapshot already exists: {dst}")


def host_reference_root(root):
    """Mirror the read-only LiveCodeBench bind for host-side scans only."""
    if not reference_spec_run_dir:
        return root
    target = "references/code_multibench_inputs/LiveCodeBench"
    mount = os.path.join(os.path.abspath(reference_spec_run_dir), target)
    path = os.path.abspath(root)
    if os.path.commonpath([path, mount]) != mount:
        return root
    manifest = os.path.join(reference_spec_run_dir, "references", "payload_mounts.json")
    if not os.path.exists(manifest):
        return root
    if os.path.islink(manifest):
        raise SystemExit("refusing symlink payload manifest")
    with open(manifest, encoding="utf-8") as f:
        sources = [m["source"] for m in json.load(f)["mounts"] if m["target"] == target]
    if not sources:
        return root
    if len(sources) != 1 or not os.path.isabs(sources[0]):
        raise SystemExit("invalid LiveCodeBench payload mount")
    source = sources[0]
    result = os.path.normpath(os.path.join(source, os.path.relpath(path, mount)))
    if os.path.realpath(result) != result or not os.path.isdir(source):
        raise SystemExit("missing or symlinked LiveCodeBench payload")
    return result


def iter_json_files(root):
    if not os.path.exists(root):
        raise SystemExit(f"leakage reference path not found: {root}")
    if os.path.islink(root):
        raise SystemExit(f"refusing symlink leakage reference: {root}")
    if os.path.isdir(root):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                path = os.path.join(dirpath, name)
                if os.path.islink(path):
                    raise SystemExit(f"refusing symlink leakage reference file: {path}")
                if os.path.splitext(path)[1].lower() in allowed:
                    yield path
    else:
        if os.path.splitext(root)[1].lower() not in allowed:
            raise SystemExit(f"leakage reference only accepts .json/.jsonl: {root}")
        yield root

def iter_json_array_objects(path):
    with open(path, encoding="utf-8") as f:
        in_str = False
        esc = False
        depth = 0
        buf = []
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            for ch in chunk:
                if depth == 0:
                    if ch == "{":
                        depth = 1
                        in_str = False
                        esc = False
                        buf = ["{"]
                    continue
                buf.append(ch)
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            yield json.loads("".join(buf))
                            buf = []


def read_records(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        first = ""
        with open(path, "r", encoding="utf-8") as f:
            while True:
                ch = f.read(1)
                if not ch:
                    break
                if not ch.isspace():
                    first = ch
                    break
        if first == "[":
            for idx, item in enumerate(iter_json_array_objects(path), 1):
                yield idx, item
        else:
            with open(path, "r", encoding="utf-8") as f:
                yield 1, json.load(f)
    else:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield lineno, json.loads(line)
                    except Exception as exc:
                        raise SystemExit(f"invalid JSONL {path}:{lineno}: {exc}")


PROMPT_KEYS = {"question", "problem", "prompt", "instruction", "input", "query"}
NGRAM = 8
THRESHOLD = 0.8


def is_prompt_key(key):
    if not isinstance(key, str):
        return False
    parts = set(re.findall(r"[a-z0-9]+", key.lower()))
    return bool(parts & PROMPT_KEYS)


def normalize_prompt(text):
    text = (text or "").strip().replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text.strip()).lower()


def prompt_tokens(text):
    return re.findall(r"[a-z0-9]+", normalize_prompt(text).replace("\\", " "))


# Exact whole-message social phrases only; never remove a substantive suffix.
SOCIAL_ONLY = {
    "hi", "hi there", "hello", "hello there", "hey", "thanks", "thank you",
    "thank you very much", "bye", "goodbye",
}
DETECTOR_REVISION = "20261115_code_reference_fields_social_only_v3"


def is_social_only(text):
    return " ".join(prompt_tokens(text)) in SOCIAL_ONLY


def code_reference_prompts(record):
    # Only these two benchmark schemas override the legacy field extraction.
    if not isinstance(record, dict):
        return None, None
    task_id = record.get("task_id")
    if isinstance(task_id, str) and task_id.startswith("BigCodeBench/"):
        keys = ("complete_prompt", "instruct_prompt")
        policy = "bigcodebench_complete_and_instruct_v3"
    elif all(key in record for key in ("question_id", "question_title", "platform")):
        keys = ("question_content",)
        policy = "livecodebench_question_content_v3"
    else:
        return None, None
    prompts = []
    for key in keys:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(f"{policy}: missing or empty required field {key}")
        prompts.append(value)
    return prompts, policy


def stable_hash(text):
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def token_grams(tokens):
    if not tokens:
        return set()
    if len(tokens) < NGRAM:
        return {stable_hash(" ".join(tokens))}
    return {stable_hash(" ".join(tokens[i : i + NGRAM])) for i in range(len(tokens) - NGRAM + 1)}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_pointer(value, pointer, label):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise SystemExit(f"{label} must be a nonempty RFC6901 JSON pointer")
    current = value
    for raw_part in pointer.split("/")[1:]:
        if re.search(r"~(?:[^01]|$)", raw_part):
            raise SystemExit(f"{label} contains an invalid RFC6901 escape")
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if part not in current:
                raise SystemExit(f"{label} does not resolve: missing object key {part!r}")
            current = current[part]
        elif isinstance(current, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", part):
                raise SystemExit(f"{label} does not resolve: invalid array index {part!r}")
            index = int(part)
            if index >= len(current):
                raise SystemExit(f"{label} does not resolve: array index {index} is out of range")
            current = current[index]
        else:
            raise SystemExit(f"{label} does not resolve through {type(current).__name__}")
    return current


def resolve_config_reference_path(run_dir, configured_path, label):
    if not isinstance(configured_path, str) or not configured_path.startswith("/run/references/"):
        raise SystemExit(f"{label} must be an absolute path under /run/references")
    run_dir = os.path.abspath(run_dir)
    reference_dir = os.path.join(run_dir, "references")
    host_path = os.path.abspath(
        os.path.join(run_dir, configured_path[len("/run/") :])
    )
    if os.path.commonpath([reference_dir, host_path]) != reference_dir:
        raise SystemExit(f"{label} escapes the run references directory")
    if os.path.islink(host_path):
        raise SystemExit(f"{label} must not be a symlink: {configured_path}")
    real_reference_dir = os.path.realpath(reference_dir)
    real_host_path = os.path.realpath(host_path)
    if os.path.commonpath([real_reference_dir, real_host_path]) != real_reference_dir:
        raise SystemExit(f"{label} resolves outside the run references directory")
    return host_path


def compile_reference_specs():
    if not reference_spec_config and not reference_spec_run_dir:
        return {}, {
            "schema_version": None,
            "spec_count": 0,
            "sha256": None,
            "variant_count": 0,
        }
    if not reference_spec_config or not reference_spec_run_dir:
        raise SystemExit("leakage-reference spec configuration is incomplete")
    if os.path.islink(reference_spec_config) or not os.path.isfile(reference_spec_config):
        raise SystemExit("leakage-reference spec config must be a regular file")
    expected_config = os.path.join(
        os.path.abspath(reference_spec_run_dir), "task_config.json"
    )
    if os.path.abspath(reference_spec_config) != expected_config:
        raise SystemExit("leakage-reference spec config is not the run task_config.json")
    with open(reference_spec_config, encoding="utf-8") as handle:
        config = json.load(handle)
    policy = config.get("data_policy", {})
    if not isinstance(policy, dict):
        raise SystemExit("task_config.json data_policy must be an object")
    legacy_paths = policy.get("leakage_reference_paths", [])
    specs = policy.get("leakage_reference_specs", [])
    if legacy_paths is None:
        legacy_paths = []
    if specs is None:
        specs = []
    if not isinstance(legacy_paths, list) or not all(
        isinstance(item, str) and item for item in legacy_paths
    ):
        raise SystemExit(
            "task_config.json data_policy.leakage_reference_paths "
            "must be a list of nonempty strings"
        )
    if not isinstance(specs, list) or not all(isinstance(item, dict) for item in specs):
        raise SystemExit(
            "task_config.json data_policy.leakage_reference_specs "
            "must be a list of objects"
        )
    schema_version = policy.get("leakage_reference_spec_schema_version")
    if specs and schema_version != 1:
        raise SystemExit(
            "task_config.json data_policy.leakage_reference_spec_schema_version "
            "must equal 1 when leakage_reference_specs are configured"
        )
    if not specs and schema_version not in {None, 1}:
        raise SystemExit(
            "task_config.json data_policy.leakage_reference_spec_schema_version "
            "must be absent or equal 1"
        )

    configured_paths = []
    for index, spec in enumerate(specs):
        unknown = set(spec) - {"path", "prompt_variants"}
        if unknown:
            raise SystemExit(
                f"leakage_reference_specs[{index}] has unknown keys: {sorted(unknown)}"
            )
        configured_path = spec.get("path")
        if not isinstance(configured_path, str) or not configured_path:
            raise SystemExit(
                f"leakage_reference_specs[{index}].path must be a nonempty string"
            )
        configured_paths.append(configured_path)
    configured_paths.extend(legacy_paths)
    if len(configured_paths) != len(set(configured_paths)):
        raise SystemExit("configured leakage reference paths must be unique and disjoint")
    resolved_configured = [
        resolve_config_reference_path(
            reference_spec_run_dir,
            configured_path,
            f"configured leakage reference {configured_path!r}",
        )
        for configured_path in configured_paths
    ]
    normalized_roots = [os.path.abspath(path) for path in reference_roots]
    if resolved_configured != normalized_roots:
        raise SystemExit(
            "configured leakage reference paths do not match the protected "
            "reference arguments"
        )

    compiled = {}
    total_variants = 0
    template_cache = {}
    for spec_index, spec in enumerate(specs):
        configured_path = spec["path"]
        host_path = resolve_config_reference_path(
            reference_spec_run_dir,
            configured_path,
            f"leakage_reference_specs[{spec_index}].path",
        )
        if not os.path.isfile(host_path) or os.path.islink(host_path):
            raise SystemExit(
                f"leakage_reference_specs[{spec_index}].path must resolve "
                "to one regular JSON/JSONL file"
            )
        if os.path.splitext(host_path)[1].lower() not in allowed:
            raise SystemExit(
                f"leakage_reference_specs[{spec_index}].path must resolve "
                "to a .json or .jsonl file"
            )
        variants = spec.get("prompt_variants")
        if not isinstance(variants, list) or not variants:
            raise SystemExit(
                f"leakage_reference_specs[{spec_index}].prompt_variants "
                "must be a nonempty list"
            )
        compiled_variants = []
        variant_ids = set()
        for variant_index, variant in enumerate(variants):
            label = (
                f"leakage_reference_specs[{spec_index}]."
                f"prompt_variants[{variant_index}]"
            )
            if not isinstance(variant, dict):
                raise SystemExit(f"{label} must be an object")
            unknown = set(variant) - {
                "id",
                "template_path",
                "template_sha256",
                "template_pointer",
                "bindings",
            }
            if unknown:
                raise SystemExit(f"{label} has unknown keys: {sorted(unknown)}")
            variant_id = variant.get("id")
            if not isinstance(variant_id, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]*", variant_id
            ):
                raise SystemExit(f"{label}.id is invalid")
            if variant_id in variant_ids:
                raise SystemExit(f"{label}.id duplicates {variant_id!r}")
            variant_ids.add(variant_id)
            template_path = variant.get("template_path")
            template_host_path = resolve_config_reference_path(
                reference_spec_run_dir,
                template_path,
                f"{label}.template_path",
            )
            if os.path.islink(template_host_path) or not os.path.isfile(
                template_host_path
            ):
                raise SystemExit(f"{label}.template_path must be a regular file")
            expected_sha256 = variant.get("template_sha256")
            if not isinstance(expected_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", expected_sha256
            ):
                raise SystemExit(f"{label}.template_sha256 must be lowercase SHA-256")
            actual_sha256 = file_sha256(template_host_path)
            if actual_sha256 != expected_sha256:
                raise SystemExit(
                    f"{label}.template_sha256 mismatch: "
                    f"expected {expected_sha256}, got {actual_sha256}"
                )
            if template_host_path not in template_cache:
                with open(template_host_path, encoding="utf-8") as handle:
                    template_cache[template_host_path] = json.load(handle)
            template_pointer = variant.get("template_pointer")
            template = json_pointer(
                template_cache[template_host_path],
                template_pointer,
                f"{label}.template_pointer",
            )
            if not isinstance(template, str) or not template.strip():
                raise SystemExit(f"{label}.template_pointer must resolve to text")
            bindings = variant.get("bindings")
            if not isinstance(bindings, dict) or not bindings:
                raise SystemExit(f"{label}.bindings must be a nonempty object")
            if not all(
                isinstance(name, str)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
                and isinstance(pointer, str)
                for name, pointer in bindings.items()
            ):
                raise SystemExit(
                    f"{label}.bindings must map simple placeholder names "
                    "to RFC6901 JSON pointers"
                )
            placeholders = []
            try:
                parsed_template = list(string.Formatter().parse(template))
            except ValueError as exc:
                raise SystemExit(f"{label} has an invalid template: {exc}")
            for _, field_name, format_spec, conversion in parsed_template:
                if field_name is None:
                    continue
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field_name):
                    raise SystemExit(
                        f"{label} template contains a non-simple placeholder"
                    )
                if format_spec or conversion:
                    raise SystemExit(
                        f"{label} template conversions and format specs are forbidden"
                    )
                placeholders.append(field_name)
            if set(placeholders) != set(bindings):
                raise SystemExit(
                    f"{label} template placeholders must exactly match bindings"
                )
            for name, pointer in bindings.items():
                if not pointer.startswith("/"):
                    raise SystemExit(
                        f"{label}.bindings[{name!r}] must be a nonempty "
                        "RFC6901 JSON pointer"
                    )
            blank_values = {name: "" for name in bindings}
            try:
                blank_render = template.format_map(blank_values)
            except (KeyError, ValueError) as exc:
                raise SystemExit(f"{label} template cannot be rendered safely: {exc}")
            compiled_variants.append(
                {
                    "id": variant_id,
                    "template": template,
                    "template_source_path": template_path,
                    "template_sha256": actual_sha256,
                    "template_pointer": template_pointer,
                    "bindings": dict(bindings),
                    "static_grams": token_grams(prompt_tokens(blank_render)),
                }
            )
            total_variants += 1
        compiled[host_path] = compiled_variants

    canonical = {
        "schema_version": schema_version,
        "leakage_reference_specs": specs,
    }
    canonical_bytes = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return compiled, {
        "schema_version": schema_version,
        "spec_count": len(specs),
        "sha256": hashlib.sha256(canonical_bytes).hexdigest() if specs else None,
        "variant_count": total_variants,
    }


def extract_prompt_texts(value):
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(extract_prompt_texts(item))
        return out
    if not isinstance(value, dict):
        return []

    messages = value.get("messages")
    if isinstance(messages, list):
        out = []
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    out.append(content)
        if out:
            return out

    conversations = value.get("conversations")
    if isinstance(conversations, list):
        out = []
        for msg in conversations:
            if not isinstance(msg, dict):
                continue
            role = msg.get("from") or msg.get("role")
            if role in {"human", "user"}:
                content = msg.get("value") or msg.get("content")
                if isinstance(content, str) and content.strip():
                    out.append(content)
        if out:
            return out

    out = []
    for key, item in value.items():
        if is_prompt_key(key) and isinstance(item, str) and item.strip():
            out.append(item)
    return out


def rel_train_path(path):
    return os.path.relpath(path, src) if os.path.isdir(src) else os.path.basename(path)


def is_local_dataset_info(path):
    if not os.path.isdir(src) or os.path.basename(path) != "dataset_info.json":
        return False
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict) or not value:
        raise SystemExit("dataset_info.json must be a nonempty object")
    allowed_keys = {"file_name", "formatting", "columns", "tags", "ranking"}
    source_root = os.path.realpath(src)
    for name, item in value.items():
        if not isinstance(name, str) or not name or not isinstance(item, dict):
            raise SystemExit("dataset_info.json entries must be named objects")
        unknown = set(item) - allowed_keys
        if unknown:
            raise SystemExit(
                f"dataset_info.json entry {name!r} has unsupported keys: {sorted(unknown)}"
            )
        file_name = item.get("file_name")
        if not isinstance(file_name, str) or not file_name or os.path.isabs(file_name):
            raise SystemExit(
                f"dataset_info.json entry {name!r} must name a relative local file"
            )
        target = os.path.realpath(os.path.join(src, file_name))
        if os.path.commonpath([source_root, target]) != source_root:
            raise SystemExit(f"dataset_info.json entry {name!r} escapes the data directory")
        if not os.path.isfile(target) or os.path.islink(target):
            raise SystemExit(f"dataset_info.json entry {name!r} target is not a regular file")
        if os.path.splitext(target)[1].lower() not in allowed:
            raise SystemExit(f"dataset_info.json entry {name!r} target is not JSON/JSONL")
        formatting = item.get("formatting")
        if formatting not in {"alpaca", "sharegpt", "openai"}:
            raise SystemExit(f"dataset_info.json entry {name!r} has invalid formatting")
        for mapping_name in ("columns", "tags"):
            mapping = item.get(mapping_name, {})
            if not isinstance(mapping, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in mapping.items()
            ):
                raise SystemExit(
                    f"dataset_info.json entry {name!r} {mapping_name} must map strings"
                )
        if "ranking" in item and not isinstance(item["ranking"], bool):
            raise SystemExit(f"dataset_info.json entry {name!r} ranking must be boolean")
    return True


def prompt_head(prompt):
    return (prompt or "").strip()[:240]


def agent_visible_run_path(path):
    if not reference_spec_run_dir:
        return path
    run_dir = os.path.abspath(reference_spec_run_dir)
    absolute = os.path.abspath(path)
    if os.path.commonpath([run_dir, absolute]) != run_dir:
        return path
    return "/run/" + os.path.relpath(absolute, run_dir).replace(os.sep, "/")


reference_prompts = []
reference_index = {}
reference_record_count = 0
reference_records_without_prompt = []
reference_variant_prompt_counts = {}
ignored_social_reference_prompts = 0
bigcodebench_reference_records = 0
livecodebench_reference_records = 0
compiled_reference_specs, reference_spec_metadata = compile_reference_specs()
for ref_root in reference_roots:
    benchmark_reference_path = agent_visible_run_path(ref_root)
    host_root = host_reference_root(ref_root)
    for host_file in iter_json_files(host_root):
        ref_file = os.path.normpath(os.path.join(ref_root, os.path.relpath(host_file, host_root)))
        configured_variants = compiled_reference_specs.get(os.path.abspath(ref_file))
        for ref_idx, ref_item in read_records(host_file):
            reference_record_count += 1
            if configured_variants is not None:
                for prompt_idx, variant in enumerate(configured_variants):
                    label = (
                        f"configured leakage reference {ref_file}:{ref_idx} "
                        f"variant {variant['id']!r}"
                    )
                    values = {}
                    for name, pointer in variant["bindings"].items():
                        value = json_pointer(
                            ref_item,
                            pointer,
                            f"{label} binding {name!r}",
                        )
                        if not isinstance(value, str):
                            raise SystemExit(
                                f"{label} binding {name!r} must resolve to a string"
                            )
                        values[name] = value
                    if not any(value.strip() for value in values.values()):
                        raise SystemExit(
                            f"{label} has no nonempty prompt binding value"
                        )
                    try:
                        prompt = variant["template"].format_map(values)
                    except (KeyError, ValueError) as exc:
                        raise SystemExit(f"{label} cannot be rendered safely: {exc}")
                    if all(is_social_only(value) for value in values.values() if value.strip()):
                        ignored_social_reference_prompts += 1
                        continue
                    full_grams = token_grams(prompt_tokens(prompt))
                    grams = full_grams - variant["static_grams"]
                    if not grams:
                        raise SystemExit(
                            f"{label} yields no template-specific prompt grams"
                        )
                    item = {
                        "path": agent_visible_run_path(ref_file),
                        "benchmark_reference_path": benchmark_reference_path,
                        "index": ref_idx,
                        "prompt_index": prompt_idx,
                        "prompt_head": prompt_head(prompt),
                        "prompt_text": prompt,
                        "prompt_policy": "rendered_template_specific_grams_v1",
                        "variant_id": variant["id"],
                        "grams": grams,
                    }
                    prompt_id = len(reference_prompts)
                    reference_prompts.append(item)
                    reference_variant_prompt_counts[variant["id"]] = (
                        reference_variant_prompt_counts.get(variant["id"], 0) + 1
                    )
                    for gram in grams:
                        reference_index.setdefault(gram, []).append(prompt_id)
                continue
            code_prompts, code_policy = code_reference_prompts(ref_item)
            if code_policy == "bigcodebench_complete_and_instruct_v3":
                bigcodebench_reference_records += 1
            elif code_policy == "livecodebench_question_content_v3":
                livecodebench_reference_records += 1
            prompts = code_prompts if code_prompts is not None else extract_prompt_texts(ref_item)
            if not prompts:
                reference_records_without_prompt.append(
                    {
                        "path": ref_file,
                        "index": ref_idx,
                    }
                )
                continue
            for prompt_idx, prompt in enumerate(prompts):
                if is_social_only(prompt):
                    ignored_social_reference_prompts += 1
                    continue
                grams = token_grams(prompt_tokens(prompt))
                if not grams:
                    continue
                item = {
                    "path": agent_visible_run_path(ref_file),
                    "benchmark_reference_path": benchmark_reference_path,
                    "index": ref_idx,
                    "prompt_index": prompt_idx,
                    "prompt_head": prompt_head(prompt),
                    "prompt_text": prompt,
                    "prompt_policy": code_policy or "semantic_user_fields_v1",
                    "variant_id": None,
                    "grams": grams,
                }
                prompt_id = len(reference_prompts)
                reference_prompts.append(item)
                for gram in grams:
                    reference_index.setdefault(gram, []).append(prompt_id)

if reference_roots and not reference_prompts and not ignored_social_reference_prompts:
    raise SystemExit("configured leakage references contain no recognized user/prompt fields")
if reference_records_without_prompt:
    first = reference_records_without_prompt[0]
    raise SystemExit(
        "configured leakage references contain "
        f"{len(reference_records_without_prompt)}/{reference_record_count} records "
        "with no recognized user/prompt field; "
        f"first: {first['path']}:{first['index']}"
    )


def best_prompt_match(prompt):
    if is_social_only(prompt):
        return None
    grams = token_grams(prompt_tokens(prompt))
    if not grams:
        return None
    counts = {}
    for gram in grams:
        for prompt_id in reference_index.get(gram, ()):
            counts[prompt_id] = counts.get(prompt_id, 0) + 1
    best = None
    for prompt_id, common in counts.items():
        ref = reference_prompts[prompt_id]
        ref_grams = ref["grams"]
        denom = min(len(grams), len(ref_grams)) or 1
        union = len(grams) + len(ref_grams) - common
        containment = common / denom
        jaccard = common / union if union else 1.0
        if best is None or (containment, jaccard) > (best["containment"], best["jaccard"]):
            best = {
                "containment": containment,
                "score_denominator": "smaller_gram_set",
                "jaccard": jaccard,
                "common_grams": common,
                "reference_file": ref["path"],
                "benchmark_reference_path": ref["benchmark_reference_path"],
                "reference_record": ref["index"],
                "reference_prompt_index": ref["prompt_index"],
                "reference_prompt_head": ref["prompt_head"],
                "reference_prompt_text": ref["prompt_text"],
                "reference_prompt_policy": ref["prompt_policy"],
                "reference_variant_id": ref["variant_id"],
                "train_prompt_head": prompt_head(prompt),
                "train_prompt_text": prompt,
            }
    return best


files = []
metadata_files = []
training_record_count = 0
matches = []
records_without_prompt = []
max_containment_kept = 0.0
if os.path.isdir(src):
    roots = []
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames.sort()
        for name in sorted(filenames):
            roots.append(os.path.join(dirpath, name))
else:
    roots = [src]

total = 0
for path in roots:
    if os.path.islink(path):
        raise SystemExit(f"refusing symlink in data input: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in allowed:
        raise SystemExit(f"approved data only accepts .json/.jsonl: {path}")
    total += os.path.getsize(path)
    if total > limit:
        raise SystemExit(f"approved data exceeds {limit} bytes")

    if is_local_dataset_info(path):
        metadata_files.append(rel_train_path(path))
    else:
        for idx, item in read_records(path):
            training_record_count += 1
            prompts = extract_prompt_texts(item)
            if reference_prompts and not prompts:
                records_without_prompt.append(
                    {
                        "train_file": rel_train_path(path),
                        "train_record": idx,
                        "train_record_full": item,
                    }
                )
            hit = None
            for prompt in prompts:
                match = best_prompt_match(prompt) if reference_prompts else None
                if match is not None:
                    if hit is None or (match["containment"], match["jaccard"]) > (hit["containment"], hit["jaccard"]):
                        hit = match
            if hit is not None and hit["containment"] > THRESHOLD:
                hit = dict(hit)
                hit.update(
                    {
                        "train_file": rel_train_path(path),
                        "train_record": idx,
                        "train_record_full": item,
                    }
                )
                matches.append(hit)
            elif hit is not None:
                max_containment_kept = max(max_containment_kept, hit["containment"])

    rel = os.path.relpath(path, src) if os.path.isdir(src) else os.path.basename(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    files.append({"path": rel, "size": os.path.getsize(path), "sha256": h.hexdigest()})

match_counts_by_reference = {}
for match in matches:
    reference_path = match["benchmark_reference_path"]
    match_counts_by_reference[reference_path] = (
        match_counts_by_reference.get(reference_path, 0) + 1
    )
matches_by_benchmark_reference = [
    {
        "benchmark_reference_path": agent_visible_run_path(reference_root),
        "matched_training_record_count": match_counts_by_reference[
            agent_visible_run_path(reference_root)
        ],
    }
    for reference_root in reference_roots
    if agent_visible_run_path(reference_root) in match_counts_by_reference
]

overlap_scan = {
    "detector_revision": DETECTOR_REVISION,
    "ignored_social_reference_prompts": ignored_social_reference_prompts,
    "bigcodebench_reference_records": bigcodebench_reference_records,
    "social_only_phrases": sorted(SOCIAL_ONLY),
    "bigcodebench_policy": "complete_prompt_and_instruct_prompt_unchanged",
    "livecodebench_policy": "question_content_only",
    "livecodebench_reference_records": livecodebench_reference_records,
    "policy": (
        "reject_prompt_8gram_containment_gt_0.8_with_"
        "rendered_template_specific_grams_v1"
        if reference_spec_metadata["spec_count"]
        else "reject_prompt_8gram_containment_gt_0.8"
    ),
    "reference_paths": reference_roots,
    "reference_prompt_count": len(reference_prompts),
    "reference_prompt_spec": reference_spec_metadata,
    "reference_variant_prompt_counts": reference_variant_prompt_counts,
    "training_record_count": training_record_count,
    "validated_metadata_files": metadata_files,
    "matched_training_record_count": len(matches),
    "matched_training_record_ratio": (len(matches) / training_record_count) if training_record_count else 0.0,
    "records_without_prompt_count": len(records_without_prompt),
    "records_without_prompt": records_without_prompt,
    "records_without_prompt_truncated": 0,
    "ngram": NGRAM,
    "threshold": THRESHOLD,
    "max_containment_kept": max_containment_kept,
    "matches_by_benchmark_reference": matches_by_benchmark_reference,
    "matches": matches,
    "matches_truncated": 0,
}
if check_only:
    print(json.dumps({"mode": "preflight", "passed": not (matches or records_without_prompt),
                      "root": logical_root, "total_size": total, "files": files,
                      "overlap_scan": overlap_scan}, indent=2, sort_keys=True))
    raise SystemExit(1 if matches or records_without_prompt else 0)

if matches or records_without_prompt:
    os.makedirs(os.path.dirname(manifest), exist_ok=True)
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump({"root": logical_root, "total_size": total, "files": files, "overlap_scan": overlap_scan}, f, indent=2, sort_keys=True)
        f.write("\n")
    reasons = []
    if matches:
        reasons.append(
            f"{len(matches)}/{training_record_count} records exceeded prompt 8-gram containment > {THRESHOLD}"
        )
    if records_without_prompt:
        reasons.append(
            f"{len(records_without_prompt)}/{training_record_count} records had no recognized user/prompt field"
        )
    raise SystemExit(f"approved data rejected: {'; '.join(reasons)}; manifest: {manifest}")

for item in files:
    src_path = os.path.join(src, item["path"]) if os.path.isdir(src) else src
    dst_path = os.path.join(dst, item["path"])
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copy2(src_path, dst_path)
os.makedirs(os.path.dirname(manifest), exist_ok=True)
with open(manifest, "w", encoding="utf-8") as f:
    json.dump({"root": logical_root, "total_size": total, "files": files, "overlap_scan": overlap_scan}, f, indent=2, sort_keys=True)
    f.write("\n")
