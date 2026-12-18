"""Host-only projection of evidence and command output for an agent container."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading


# New operator records stay private until explicitly selected here.
RECORDS = {
    "run_config.json": "run_id default_base_model runtime_env_default default_cpus_per_gpu default_mem_per_gpu_mb",
    "base_model_manifest.json": "model_id checkpoint_path container_path",
    "run_evidence.json": "artifact_type generated_at interpretation_policy observed_facts schema_version",
    "evaluation_preflight.json": "artifact_type attested_assets evaluation_config_sha256 evaluation_script exit_code generated_at preflight_script protocol_contract_sha256 report schema_version status",
    "gpu_quota_ledger.jsonl": "op gpus charged_gpus start_time end_time elapsed_seconds gpu_seconds gpu_hours exit_code accounting_status",
    "gpu_debug_runs.jsonl": "run_id timestamp_start timestamp_end runtime_env gpus cpus memory_mb status exit_code evaluation_observation_id",
    "external_gpu_operations.jsonl": "request_id status model resource_usage wall_seconds active_gpus allocated_gpus active_gpu_hours allocated_gpu_hours accounting_scope start_time end_time",
    "approved_data/*.json": "files root total_size overlap_scan",
    "preallocation_failures/*.json": "run_id train_run_id status reason timestamp data_gate_rejection data_gate_manifest_sha256",
    "train_runs/*/train_run_manifest.json": (
        "run_id train_run_id runtime_env script timestamp_start timestamp_end gpus cpus memory_mb "
        "exit_code effective_exit_code completion_status postsave_recovery preflight stdout_agent_path "
        "stderr_agent_path output_checkpoint_container_path approved_data_manifest checkpoint_manifest "
        "source_manifest environment_source_manifest python_user_manifest"
    ),
    "train_runs/*/train_preflight.json": "status timestamp checks framework configs script runtime_env",
    **{f"train_runs/*/{name}_manifest.json": "root files entries total_size valid schema_version"
       for name in ("source", "environment_source", "python_user", "checkpoint")},
    "submissions/*.submitted_ckpt_manifest.json": (
        "schema_version status accepted valid run_id train_run_id submitted_path submitted_run_path "
        "created_at completion_validated files checkpoint_manifest_sha256 train_run_manifest_sha256"
    ),
}
PROMPTS = ("codex_prompts/*.md", "agent_prompts/*/*.md")
PRIVATE = re.compile(
    r"^(backend$|accounting$|container$|gpu$|job$|slurm_|allocation_|physical_gpu|owner_|scheduler_|site_|container_runtime|resource_backend|"
    r"image_path|billing_basis|step_id|lease_id|pid|pgid|node$|hostname$|host_path$|.*_host_path$|"
    r".*(?:auth_path|api_key|secret|password|access_token))", re.I)
STATUS = re.compile(
    r"^(?:run_id|unified_status|current_phase|last_successful_operation|blocking_reason|gpu_status|"
    r"gpu_step|can_submit|default_cpus_per_gpu|default_memory_mb_per_gpu|gpu_quota|"
    r"(?:gpu_hours|gpus|records)\.\w+|\w+_size|train_runs):|^train_run_\d+$")


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


class AgentView:
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.root = self.run / "agent_view"
        self.source = self.run / "provenance"
        self.dest = self.root / "provenance"
        self.lock = threading.Lock()
        self.stamps = {}
        self.log_stamps = {}
        if self.root.is_symlink():
            raise ValueError("agent view must be a private run directory")
        for folder in (self.dest, self.root / "logs"):
            if folder.is_symlink():
                raise ValueError("agent view directory may not be a symlink")
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        cfg = self.source / "run_config.json"
        config = json.loads(cfg.read_text()) if cfg.exists() else {}
        paths = {str(self.run): "/run"}
        for key, alias in {
            "base_model_root": "/base-models", "base_conda_env_path": "/opt/posttrain_envs/base",
            "verl_conda_env_path": "/opt/posttrain_envs/verl", "image_path": "[runtime image]",
            "llama_factory_src_path": "/run/env_source/LLaMA-Factory", "verl_src_path": "/run/env_source/verl",
        }.items():
            if config.get(key):
                paths[config[key]] = alias
        for key, alias in (("CONDA_ROOT_PATH", "/opt/conda"), ("CUDA_TOOLKIT_PATH", "/opt/cuda"),
                           ("ENVIRONMENT_DIR", "[harness]"), ("PROJECT_ROOT", "[project]")):
            if os.environ.get(key, "").startswith("/"):
                paths.setdefault(os.environ[key], alias)
        conda = os.environ.get("CONDA_ROOT_PATH")
        if conda:
            prefix = os.environ.get("CONTAINER_CONDA_ROOT_PATH") or "/opt/conda"
            paths[conda] = prefix
            hook = Path(conda) / "etc/profile.d/conda.sh"
            if hook.is_file() and prefix != conda:
                # The installed entry point's shebang would restore host prefixes on activation.
                script = hook.read_text().replace(conda, prefix)
                script += '\n__conda_exe() ( "$POSTTRAIN_CONDA_ROOT/bin/python" -m conda "$@" )\n'
                publish(self.root / "conda.sh", script.encode())
        mounts = self.run / "references/payload_mounts.json"
        if mounts.is_file():
            targets = []
            for item in json.loads(mounts.read_text())["mounts"]:
                paths[item["source"]] = "/run/" + item["target"]
                targets.append({"target": item["target"]})
            publish(self.root / "payload_mounts.json", json.dumps({"mounts": targets}).encode())
        for key in ("codex_vendor_path", "codex_auth_path", "posttrain_root", "run_root"):
            if config.get(key):
                paths.setdefault(config[key], "[operator]")
        self.paths = {k.rstrip("/"): v for k, v in paths.items() if k.startswith("/") and k.strip("/")}
        alternatives = "|".join(map(re.escape, sorted(self.paths, key=len, reverse=True)))
        self.prefix = re.compile(r"(?<![\w./-])(?:" + alternatives + r")(?![\w.-])")
        self.nodes = {config.get(k) for k in ("allocation_node", "physical_gpu_node")}

    def text(self, value):
        value = self.prefix.sub(lambda m: self.paths[m[0]], value)
        value = re.sub(r"physical GPU \d+ (?:on .*? is reserved by another run|is busy on this compute node); waiting[^\n]*",
                       "Waiting for the requested GPU to become available", value)
        for node in self.nodes:
            if node:
                value = re.sub(r"(?<![\w.-])" + re.escape(node) + r"(?![\w.-])", "[worker]", value)
        return re.sub(r"(?m)^INFO:\s+Mounting image with FUSE\.\s*$", "", value)

    def clean(self, obj):
        if isinstance(obj, dict):
            return {self.text(k): self.clean(v) for k, v in obj.items() if not PRIVATE.match(k)}
        if isinstance(obj, list):
            return [self.clean(v) for v in obj]
        return self.text(obj) if isinstance(obj, str) else obj

    def response(self, command, output):
        if command in ("status", "quota") and not output.lstrip().startswith("{"):
            lines = []
            for line in output.splitlines():
                stripped = line.strip()
                if stripped.startswith("active:"):
                    fields = re.findall(r"\b(?:op|charged_gpus|elapsed_seconds)=\S+", stripped)
                    lines.append("active: " + " ".join(fields))
                elif stripped.startswith("orphan Tau step:"):
                    lines.append("Tau cleanup unconfirmed. Use posttrainctl cancel or contact the operator.")
                elif STATUS.match(stripped):
                    if stripped.startswith("gpu_step:"):
                        line = re.sub(r"(gpu_step: )\S+ (?=\S+ (?:running|stale) )", r"\1", line)
                        line = line.split(" log=", 1)[0]
                    lines.append(line)
            return self.text("\n".join(lines) + "\n")
        if command in ("quota", "status", "evidence", "check-data", "eval-preflight", "eval-tau", "train-run"):
            try:
                data = json.loads(output)
            except ValueError:
                pass
            else:
                if isinstance(data, dict) and command == "quota":
                    data = {k: v for k, v in data.items() if k in (
                        "active", "max_gpus", "finalized_records", "max_gpu_hours", "max_gpu_seconds",
                        "active_gpu_hours", "active_gpu_seconds", "used_gpu_hours", "used_gpu_seconds",
                        "finalized_gpu_hours", "finalized_gpu_seconds", "remaining_gpu_hours", "remaining_gpu_seconds")}
                    data["active"] = [{k: v for k, v in item.items() if k in
                                       ("op", "gpus", "charged_gpus", "elapsed_seconds", "gpu_seconds", "status")}
                                      for item in data.get("active", [])]
                return json.dumps(self.clean(data), ensure_ascii=False, indent=2) + "\n"
        return self.text(output)

    def record(self, path, fields):
        raw = path.read_bytes()
        target = self.dest / path.relative_to(self.source)
        if fields is None:
            publish(target, raw)  # exact task input, used by launchers and resume
            return

        def project(blob):
            item = json.loads(blob)
            if not isinstance(item, dict):
                raise ValueError("invalid record")
            selected = {k: item[k] for k in fields.split() if k in item}
            if path.name == "run_config.json":
                task = self.run / "task_config.json"
                if task.is_file():
                    limits = json.loads(task.read_text()).get("resource_policy") or {}
                    selected.update({k: limits[k] for k in ("max_gpus", "max_gpu_hours", "max_gpu_seconds") if k in limits})
            return json.dumps(self.clean(selected), ensure_ascii=False).encode() + b"\n"

        if path.suffix == ".jsonl":
            data = b"".join(project(line) for line in raw.splitlines() if line.strip())
        else:
            data = project(raw)
        if path.name.endswith(".submitted_ckpt_manifest.json"):
            # Harbor binds final results to the original bytes, not to a rewritten summary.
            digest = hashlib.sha256
            binding = {"original": digest(raw).hexdigest(), "view": digest(data).hexdigest()}
            publish(target.with_suffix(".binding"), json.dumps(binding).encode())
        publish(target, data)
        os.utime(target, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))

    def refresh(self):
        with self.lock:
            for entry in self.root.rglob("*"):
                if entry.is_symlink():
                    raise ValueError("symlink in private agent view")
            seen = set()
            for pattern, fields in list(RECORDS.items()) + [(p, None) for p in PROMPTS]:
                for path in self.source.glob(pattern):
                    if path in seen or not path.is_file() or path.resolve() != path:
                        continue
                    seen.add(path)
                    stat = path.stat()
                    stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                    if self.stamps.get(path) == stamp:
                        continue
                    try:
                        self.record(path, fields)
                    except (ValueError, FileNotFoundError):
                        seen.discard(path)
                        # The writer may still be appending a record. Never fall back to raw bytes.
                        continue
                    self.stamps[path] = stamp
            for path in self.stamps.keys() - seen:
                del self.stamps[path]
            # Remove stale records on resume, including bindings for revoked submissions.
            expected = {self.dest / path.relative_to(self.source) for path in seen}
            for dest in self.dest.rglob("*"):
                if dest.suffix == ".binding" and dest.with_suffix(".json") in expected:
                    continue
                if dest.is_file() and dest not in expected:
                    dest.unlink(missing_ok=True)
            self.logs()

    def logs(self):
        expected = set()
        for path in (self.run / "logs/train_runs").glob("*/*.log"):
            if path.name not in ("stdout.log", "stderr.log") or path.resolve() != path or not path.is_file():
                continue
            dst = self.root / path.relative_to(self.run)
            expected.add(dst)
            # Copy only appended complete lines during a run. Flush any partial
            # final line once the authoritative training result is published.
            meta = path.stat()
            previous, offset = self.log_stamps.get(path, (None, 0))
            if previous != meta.st_ino or meta.st_size < offset or not dst.exists():
                offset = 0
            final = (self.source / "train_runs" / path.parent.name / "train_run_manifest.json").is_file()
            if meta.st_size == offset and dst.exists() and previous == meta.st_ino:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with path.open("rb") as stream, dst.open("ab" if offset else "wb") as out:
                stream.seek(offset)
                for line in stream:
                    if not final and not line.endswith(b"\n"):
                        break
                    out.write(self.text(line.decode(errors="replace")).encode())
                    offset += len(line)
            self.log_stamps[path] = meta.st_ino, offset
        for dst in (self.root / "logs").rglob("*"):
            if dst.is_file() and dst not in expected:
                dst.unlink(missing_ok=True)


if __name__ == "__main__":
    # Standalone GPU debug only needs the mount list created at initialization.
    import sys
    AgentView(sys.argv[1])
