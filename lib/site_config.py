#!/usr/bin/env python3
"""Site configuration: deployment facts, and nothing that can move a score.

A site file describes one deployment -- which scheduler and container runtime it
has, where its storage lives, how a container gets its network and its GPUs.
Protocols, sampling parameters, output limits and prompt rendering are
deliberately rejected: if they could be set here, a site would become a second
source of truth for the numbers we publish (see docs/site-config.md).

The validator is fail-closed in the three ways that matter:

* unknown keys are an error, so a typo cannot fall back to a value nobody chose;
* placeholder values (``CHANGEME``, ``<host>``, ``TODO``) are an error, so a
  half-filled example cannot look like a working site;
* keys that only make sense for another backend are an error, so a file cannot
  claim to run on Slurm while carrying fields another backend needs.

Usage:
    python3 lib/site_config.py check site.json [--json]
    python3 lib/site_config.py show  site.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# A backend is shipped as lib/backends/adapters/<name>.sh, so the accepted set is
# whatever this site has; the schema does not carry a list that can drift from it.
ADAPTER_DIR = Path(__file__).resolve().parent / "backends" / "adapters"


def available_backends() -> tuple[str, ...]:
    if not ADAPTER_DIR.is_dir():
        return ()
    return tuple(sorted(path.stem for path in ADAPTER_DIR.glob("*.sh")))
RUNTIMES = ("singularity", "apptainer", "docker")
STRENGTHS = ("device", "env")
ISOLATIONS = ("isolated", "shared")
PORT_LEASES = ("lease", "none")

# Evaluators only know these fixed container paths (see docs/site-config.md).
READ_ONLY_TARGETS = ("/assets/benchmarks", "/assets/baselines", "/checkpoints/base_models")
WRITABLE_TARGETS = ("/run/workspace", "/run/checkpoints", "/run/outputs")
FIXED_TARGETS = READ_ONLY_TARGETS + WRITABLE_TARGETS

# Anything that decides what a score means belongs in a protocol, not here.
PROTOCOL_KEYS = frozenset(
    {
        "max_new_tokens",
        "max_model_len",
        "max_tokens",
        "min_tokens",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "stop",
        "stops",
        "stop_token",
        "prompt",
        "prompt_mode",
        "prompt_date",
        "prompt_contract",
        "seed",
        "protocol",
        "protocol_id",
        "protocol_hash",
        "benchmark",
        "score",
        "scoring",
        "evaluator",
        "yarn",
        "rope_scaling",
    }
)

PLACEHOLDER_PATTERNS = (
    re.compile(r"CHANGEME", re.IGNORECASE),
    re.compile(r"REPLACE_ME", re.IGNORECASE),
    re.compile(r"\bTODO\b", re.IGNORECASE),
    re.compile(r"^<[^>]*>$"),
)

GRES_PATTERN = re.compile(r"^gpu:[A-Za-z0-9_.-]+:[1-9][0-9]*$")
DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")

ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "": frozenset({"name", "description", "resource", "gpu_binding", "container", "storage", "network"}),
    "resource": frozenset({"backend", "partition", "gres", "limits"}),
    "resource.limits": frozenset({"cpus", "mem_mb", "cpus_per_gpu", "mem_mb_per_gpu"}),
    "gpu_binding": frozenset({"strength", "index_mapping", "physical_lock"}),
    "container": frozenset(
        {
            "runtime",
            "image",
            "image_digest",
            "network_isolation",
            "mounts",
            "overlay_size_mb",
            "shm_size_mb",
            "trusted_python",
            "cuda_path",
        }
    ),
    "container.mounts[]": frozenset({"source", "target", "read_only"}),
    "storage": frozenset({"run_root", "asset_root", "cache_root"}),
    "network": frozenset({"egress", "proxy_url", "port_lease"}),
}


class SiteConfigError(SystemExit):
    """A site file that must not be used."""


@dataclass(frozen=True)
class Mount:
    source: str
    target: str
    read_only: bool


@dataclass(frozen=True)
class SiteConfig:
    name: str
    description: str
    backend: str
    partition: str | None
    gres: str | None
    cpus: int | None
    mem_mb: int | None
    cpus_per_gpu: int | None
    mem_mb_per_gpu: int | None
    gpu_binding_strength: str
    gpu_index_mapping: str | None
    gpu_physical_lock: bool
    runtime: str
    image: str
    image_digest: str
    network_isolation: str
    port_lease: str
    mounts: tuple[Mount, ...]
    overlay_size_mb: int | None
    shm_size_mb: int | None
    trusted_python: str | None
    cuda_path: str | None
    run_root: str
    asset_root: str
    cache_root: str
    egress: bool
    proxy_url: str | None


def _fail(path: str, message: str) -> None:
    raise SiteConfigError(f"site config: {path}: {message}")


def _walk(node: Any, prefix: str) -> None:
    if isinstance(node, dict):
        allowed = ALLOWED_KEYS.get(prefix)
        if allowed is None:
            return
        for key in node:
            if key in PROTOCOL_KEYS:
                _fail(
                    f"{prefix}.{key}" if prefix else key,
                    "is a protocol/score field; it belongs in a protocol, not in a site file",
                )
            if key not in allowed:
                _fail(
                    f"{prefix}.{key}" if prefix else key,
                    f"unknown key (allowed here: {', '.join(sorted(allowed))})",
                )
            child = f"{prefix}.{key}" if prefix else key
            if key == "mounts":
                _walk_list(node[key], child)
            else:
                _walk(node[key], child)
    elif isinstance(node, list):
        _walk_list(node, prefix)


def _walk_list(node: Any, prefix: str) -> None:
    if not isinstance(node, list):
        _fail(prefix, "must be a list")
    for index, item in enumerate(node):
        _walk(item, f"{prefix}[]" if not prefix.endswith("[]") else prefix)


def _text(node: dict, path: str, key: str, *, required: bool) -> str | None:
    value = node.get(key)
    if value is None:
        if required:
            _fail(f"{path}.{key}" if path else key, "is required")
        return None
    if not isinstance(value, str) or not value.strip():
        _fail(f"{path}.{key}" if path else key, "must be a non-empty string")
    for pattern in PLACEHOLDER_PATTERNS:
        if pattern.search(value):
            _fail(f"{path}.{key}" if path else key, f"is a placeholder ({value!r})")
    return value


def _choice(node: dict, path: str, key: str, choices: tuple[str, ...]) -> str:
    value = _text(node, path, key, required=True)
    assert value is not None
    if value not in choices:
        _fail(
            f"{path}.{key}" if path else key,
            f"must be one of {', '.join(choices)}; got {value!r}",
        )
    return value


def _section(node: dict, path: str, key: str, *, required: bool) -> dict:
    value = node.get(key)
    qualified = f"{path}.{key}" if path else key
    if value is None:
        if required:
            _fail(qualified, "is required")
        return {}
    if not isinstance(value, dict):
        _fail(qualified, "must be an object")
    return value


def _positive_int(node: dict, path: str, key: str, *, required: bool) -> int | None:
    value = node.get(key)
    if value is None:
        if required:
            _fail(f"{path}.{key}" if path else key, "is required")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        _fail(f"{path}.{key}" if path else key, "must be a positive integer")
    return value


def _bool(node: dict, path: str, key: str, *, required: bool) -> bool | None:
    value = node.get(key)
    if value is None:
        if required:
            _fail(f"{path}.{key}" if path else key, "is required")
        return None
    if not isinstance(value, bool):
        _fail(f"{path}.{key}" if path else key, "must be true or false")
    return value


def load_site_config(path: Path) -> SiteConfig:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SiteConfigError(f"site config: {path}: does not exist") from None
    except json.JSONDecodeError as error:
        raise SiteConfigError(f"site config: {path}: invalid JSON: {error}") from None
    if not isinstance(payload, dict):
        _fail(str(path), "must be a JSON object")
    return validate_site_config(payload)


def validate_site_config(payload: dict) -> SiteConfig:
    _walk(payload, "")

    name = _text(payload, "", "name", required=True)
    assert name is not None
    description = _text(payload, "", "description", required=False) or ""

    resource = _section(payload, "", "resource", required=True)
    backend = _choice(resource, "resource", "backend", available_backends())
    partition = _text(resource, "resource", "partition", required=backend != "local")
    gres = _text(resource, "resource", "gres", required=backend != "local")
    limits = _section(resource, "resource", "limits", required=backend != "local")
    cpus = _positive_int(limits, "resource.limits", "cpus", required=False)
    mem_mb = _positive_int(limits, "resource.limits", "mem_mb", required=False)

    if backend == "local":
        if partition is not None:
            _fail("resource.partition", "is a scheduler fact; remove it for backend=local")
        if gres is not None:
            _fail("resource.gres", "is a scheduler fact; remove it for backend=local")
    if gres is not None and not GRES_PATTERN.match(gres):
        _fail(
            "resource.gres",
            "must name the device type, e.g. gpu:h100:8 (a bare gpu:8 can silently "
            "land on a different card model)",
        )

    capacity = int(gres.rsplit(":", 1)[1]) if gres else 1
    per_gpu = {}
    for key, total in (("cpus", cpus), ("mem_mb", mem_mb)):
        value = _positive_int(limits, "resource.limits", f"{key}_per_gpu", required=False)
        if total is not None:
            if total % capacity:
                _fail(f"resource.limits.{key}", "legacy total must divide exactly by the GRES count; use the per_gpu field")
            converted = total // capacity
            if value is not None and value != converted:
                _fail(f"resource.limits.{key}_per_gpu", "conflicts with the legacy total")
            value = converted
        if value is None and backend != "local":
            _fail(f"resource.limits.{key}_per_gpu", "is required (or supply an exactly divisible legacy total)")
        if value is not None and value <= 0:
            _fail(f"resource.limits.{key}_per_gpu", "must be positive")
        per_gpu[key] = value

    binding = _section(payload, "", "gpu_binding", required=True)
    strength = _choice(binding, "gpu_binding", "strength", STRENGTHS)
    index_mapping = _text(binding, "gpu_binding", "index_mapping", required=False)
    if index_mapping not in (None, "identity"):
        _fail("gpu_binding.index_mapping", "only identity is supported; automatic scheduler-to-host translation is not implemented")
    physical_lock = _bool(binding, "gpu_binding", "physical_lock", required=True)

    container = _section(payload, "", "container", required=True)
    runtime = _choice(container, "container", "runtime", RUNTIMES)
    if not physical_lock and (backend == "local" or runtime == "docker"):
        _fail("gpu_binding.physical_lock", "local and Docker sites require physical_lock=true and an explicit physical GPU")
    image = _text(container, "container", "image", required=True)
    image_digest = _text(container, "container", "image_digest", required=True)
    assert image_digest is not None
    if not DIGEST_PATTERN.match(image_digest):
        _fail(
            "container.image_digest",
            "must pin the image bytes (e.g. sha256:<hex>); a tag alone can point "
            "at different bytes a week later",
        )
    isolation = _choice(container, "container", "network_isolation", ISOLATIONS)
    overlay = _positive_int(
        container, "container", "overlay_size_mb", required=False
    )
    if runtime == "docker" and overlay is not None:
        _fail("container.overlay_size_mb", "is a Singularity/Apptainer concept; remove it for docker")
    shm_size = _positive_int(container, "container", "shm_size_mb", required=False)
    if runtime != "docker" and shm_size is not None:
        _fail("container.shm_size_mb", "is only supported by Docker; Singularity uses the host shared memory")
    if runtime == "docker" and shm_size is None:
        shm_size = 8192
    trusted_python = _text(container, "container", "trusted_python", required=False)
    cuda_path = _text(container, "container", "cuda_path", required=False)
    for key, value in (("trusted_python", trusted_python), ("cuda_path", cuda_path)):
        if value is not None and (not value.startswith("/") or ".." in Path(value).parts
                                  or value == "/run" or value.startswith("/run/")
                                  or value == "/tmp" or value.startswith("/tmp/")):
            _fail(f"container.{key}", "must name an absolute image or read-only environment path")

    raw_mounts = container.get("mounts")
    if raw_mounts is None:
        _fail("container.mounts", "is required")
    if not isinstance(raw_mounts, list) or not raw_mounts:
        _fail("container.mounts", "must be a non-empty list")
    mounts: list[Mount] = []
    seen_targets: set[str] = set()
    for index, entry in enumerate(raw_mounts):
        where = f"container.mounts[{index}]"
        if not isinstance(entry, dict):
            _fail(where, "must be an object")
        source = _text(entry, where, "source", required=True)
        assert source is not None
        if not source.startswith("/"):
            _fail(f"{where}.source", "must be an absolute host path")
        target = _text(entry, where, "target", required=True)
        assert target is not None
        if target == "/run" or target.startswith("/run/"):
            _fail(f"{where}.target", "must not override the framework's per-run mounts")
        if target not in FIXED_TARGETS:
            _fail(
                f"{where}.target",
                f"must be one of the fixed container paths: {', '.join(FIXED_TARGETS)}",
            )
        if target in seen_targets:
            _fail(f"{where}.target", f"duplicate mount target {target}")
        seen_targets.add(target)
        read_only = _bool(entry, where, "read_only", required=True)
        assert read_only is not None
        if target in READ_ONLY_TARGETS and not read_only:
            _fail(f"{where}.read_only", f"{target} is read-only by contract")
        if target in WRITABLE_TARGETS and read_only:
            _fail(f"{where}.read_only", f"{target} is this run's writable area")
        mounts.append(Mount(source=source, target=target, read_only=read_only))

    storage = _section(payload, "", "storage", required=True)
    run_root = _text(storage, "storage", "run_root", required=True)
    asset_root = _text(storage, "storage", "asset_root", required=True)
    cache_root = _text(storage, "storage", "cache_root", required=True)
    for key, value in (("run_root", run_root), ("asset_root", asset_root), ("cache_root", cache_root)):
        assert value is not None
        if not value.startswith("/"):
            _fail(f"storage.{key}", "must be an absolute host path")

    network = _section(payload, "", "network", required=False)
    egress = _bool(network, "network", "egress", required=False)
    proxy_url = _text(network, "network", "proxy_url", required=False)
    port_lease = _choice(network, "network", "port_lease", PORT_LEASES) if network.get("port_lease") else None
    if port_lease is None:
        _fail("network.port_lease", "is required: a shared network must lease ports, an isolated one must not")
    if proxy_url is not None and not egress:
        _fail("network.proxy_url", "requires network.egress to be true")

    if isolation == "isolated" and port_lease != "none":
        _fail(
            "network.port_lease",
            "must be 'none' for network_isolation=isolated: the namespace already "
            "owns its ports, so a lease would only hide mistakes",
        )
    if isolation == "shared" and port_lease != "lease":
        _fail(
            "network.port_lease",
            "must be 'lease' for network_isolation=shared: runs share the host port "
            "table and require explicit port leases to prevent cross-run collisions",
        )

    return SiteConfig(
        name=name,
        description=description,
        backend=backend,
        partition=partition,
        gres=gres,
        cpus=cpus,
        mem_mb=mem_mb,
        cpus_per_gpu=per_gpu["cpus"],
        mem_mb_per_gpu=per_gpu["mem_mb"],
        gpu_binding_strength=strength,
        gpu_index_mapping=index_mapping,
        gpu_physical_lock=bool(physical_lock),
        runtime=runtime,
        image=image,
        image_digest=image_digest,
        network_isolation=isolation,
        port_lease=port_lease,
        mounts=tuple(mounts),
        overlay_size_mb=overlay,
        shm_size_mb=shm_size,
        trusted_python=trusted_python,
        cuda_path=cuda_path,
        run_root=run_root,
        asset_root=asset_root,
        cache_root=cache_root,
        egress=bool(egress),
        proxy_url=proxy_url,
    )


def environment(config: SiteConfig) -> dict[str, str]:
    """Map a site file onto the PT_ names an operator would have typed.

    A site file is the typed form of the same choices config.local.sh makes, so
    it emits the short names (docs/environment-variables.md) and config.sh
    decides precedence. SITE_* facts are consumed by the shared execution seams.
    """
    base_model_mount = next(
        (m for m in config.mounts if m.target == "/checkpoints/base_models"), None
    )
    values = {
        "PT_IMAGE": config.image,
        "PT_CONTAINER": config.runtime,
        "PT_NET": config.network_isolation,
        "PT_RUNS": config.run_root,
        "PT_BACKEND": config.backend,
        "PT_PARTITION": config.partition or "",
        "PT_GPU_STRENGTH": config.gpu_binding_strength,
        "PT_GPU_PIN": "1" if config.gpu_physical_lock else "0",
        "PT_GPU_TYPE": config.gres.split(":")[1] if config.gres else "",
        "PT_CPUS_PER_GPU": "" if config.cpus_per_gpu is None else str(config.cpus_per_gpu),
        "PT_MEM_PER_GPU": "" if config.mem_mb_per_gpu is None else str(config.mem_mb_per_gpu),
        "PT_AGENT_NET": "host" if config.egress else "isolated",
        "PT_HF_CACHE": config.cache_root,
        "PT_PROXY": config.proxy_url or "",
        "PT_OVERLAY_SIZE_MB": (
            "" if config.overlay_size_mb is None else str(config.overlay_size_mb)
        ),
        "SITE_NAME": config.name,
        "SITE_GRES": config.gres or "",
        "SITE_CPUS": "" if config.cpus is None else str(config.cpus),
        "SITE_MEM_MB": "" if config.mem_mb is None else str(config.mem_mb),
        "SITE_GPU_INDEX_MAPPING": config.gpu_index_mapping or "",
        "SITE_GPU_PHYSICAL_LOCK": "1" if config.gpu_physical_lock else "0",
        "SITE_IMAGE_DIGEST": config.image_digest,
        "SITE_PORT_LEASE": config.port_lease,
        "SITE_ASSET_ROOT": config.asset_root,
        "SITE_CACHE_ROOT": config.cache_root,
        "SITE_EGRESS": "1" if config.egress else "0",
        "CONTAINER_SHM_SIZE_MB": "" if config.shm_size_mb is None else str(config.shm_size_mb),
        "SITE_MOUNTS_JSON": json.dumps([m.__dict__ for m in config.mounts]),
    }
    if base_model_mount is not None:
        values["PT_MODELS"] = base_model_mount.source
    if config.trusted_python:
        values["CONTAINER_TRUSTED_PYTHON"] = config.trusted_python
    if config.cuda_path:
        values["CONTAINER_CUDA_TOOLKIT_PATH"] = config.cuda_path
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "show", "env"):
        command = sub.add_parser(name)
        command.add_argument("path", type=Path)
        command.add_argument("--json", action="store_true")
    args = parser.parse_args()

    config = load_site_config(args.path)
    if args.command == "env":
        import shlex

        for key, value in environment(config).items():
            print(f"{key}={shlex.quote(value)}")
        return 0
    if args.command == "show":
        print(json.dumps(asdict(config), indent=2, sort_keys=True))
        return 0
    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "name": config.name,
                    "backend": config.backend,
                    "runtime": config.runtime,
                    "network_isolation": config.network_isolation,
                },
                sort_keys=True,
            )
        )
    else:
        print(
            f"ok: {config.name} ({config.backend}, {config.runtime}, "
            f"{config.network_isolation}/{config.port_lease})"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SiteConfigError as error:
        print(error, file=sys.stderr)
        sys.exit(2)
