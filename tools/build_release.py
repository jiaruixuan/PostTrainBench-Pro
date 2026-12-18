#!/usr/bin/env python3
"""Assemble a distribution tree from this checkout.

The checkout is a working tree: run directories, credentials, installed agent
runtimes and machine-local config live beside the source.  A release is the
opposite -- only what a reader needs to understand and run the harness, plus a
manifest of exactly what was shipped.

    python3 tools/build_release.py --version 1.0.1
    python3 tools/build_release.py --version 1.0.1 --test

Writes `dist/posttrain-environment-<version>/`, a tarball beside it, and
`RELEASE_MANIFEST.json` inside that version with every shipped file, its size and sha256, the
list of what was deliberately left out (with the reason), and the result of the
secret/path scan.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIST = REPO / "dist"

# Directories shipped whole.
INCLUDE_DIRS = (
    "bin",
    "lib",
    "task_profiles",
    "tests",
    "tools",
    "runtime",
    "examples",
    "env_specs",
    "integrations",
    ".agents",
)

# Files shipped from the root.
INCLUDE_FILES = (
    "config.sh",
    "config.local.sh.example",
    # The agent-facing runtime reference; init-run installs it as a skill.
    "ENVIRONMENT_DESCRIPTION.md",
    ".gitignore",
    "README.md",
    "TASK_PROMPT_TEMPLATE.md",
    "LICENSE",
    "NOTICE",
    "CONTRIBUTING.md",
    "THIRD_PARTY.md",
)

# Documents shipped; everything else under docs/ is working material (incident
# notes, evidence bundles, planning) and stays out of a release.
DOC_ALLOW = {
    "quickstart.md",
    "infrastructure.png",
    "architecture.md",
    "assets.md",
    "datasets.md",
    "site-config.md",
    "data-detector.md",
    "environment-variables.md",
}

# Paths excluded even when they sit inside an included directory.
EXCLUDE_PARTS = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".sif", ".safetensors", ".bin", ".pt", ".pth", ".ckpt"}
EXCLUDE_NAMES = {"config.local.sh", ".DS_Store"}

# A release ships the two generic adapters.  A site keeps its own next to them in
# lib/backends/adapters/<name>.sh; that file, and the tests for it, are
# site-specific and stay out.
ADAPTER_DIR = Path("lib/backends/adapters")
SHIPPED_ADAPTERS = ("slurm", "local")
EXCLUDED_TREES = ("tests/internal",)

# runtime/dsh carries an agent's config overlays.  One is the shipped default;
# any other .yml there is a site's own provider overlay and stays out.
RUNTIME_PATCH_DIR = Path("runtime/dsh")
SHIPPED_PATCHES = ("default.patch.yml.example",)

# Paths excluded even inside an included directory.
EXCLUDE_GLOBS: tuple[str, ...] = ()

# Root-level things that are explicitly not shipped, with the reason recorded in
# the manifest so a reader can see the decision instead of guessing.
EXCLUDED_ROOTS = {
    "system": "run directories, container images, installed agent runtimes: site-owned",
    ".git": "history; the release is a single tree",
    "dist": "build output",
    "config.local.sh": "machine-local settings and credentials",
    "tests/internal": "site-specific scheduler adapter tests",
    "lib/backends/adapters/*.sh": "only slurm and local ship; a site's own adapter is site-specific",
    "runtime/dsh/*.yml": "the shipped default only; a site's own overlay holds machine-local provider config",
}

# Entries above that thin a directory out rather than drop it: some members
# ship (the allowlists above say which), so naming one is not a contradiction.
PARTIAL_EXCLUSIONS = {
    "lib/backends/adapters/*.sh",
    "runtime/dsh/*.yml",
}

# Shipped on purpose, where a reader might expect otherwise.  These are claims
# about what the release contains, and are checked the same way.
SHIPPED_NOTES = {
    ".agents": "the Agent interface skills; init-run installs them into a run's workspace",
    "ENVIRONMENT_DESCRIPTION.md": "the agent-facing runtime reference; init-run installs it as a skill",
    "task_profiles/**/*_host.sh": "evaluator entry points; their path defaults are overridable environment variables",
}

SECRET_PATTERNS = (
    ("hf token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("aws key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
    ("literal password", re.compile(
        r"""^\s*(?:export\s+)?[A-Z][A-Z0-9_]*PASSWORD\s*=\s*(?:"[^"]{4,}"|'[^']{4,}'|\S{4,})"""
    )),
)
SITE_PATTERNS = (
    ("user home", re.compile(r"/HOME/[A-Za-z0-9._-]+")),
    ("cluster storage path", re.compile(r"/[A-Z]{3,}FS[0-9]*/")),
)


def should_skip(relative: Path) -> bool:
    if any(part in EXCLUDE_PARTS for part in relative.parts):
        return True
    if relative.name in EXCLUDE_NAMES:
        return True
    if relative.suffix in EXCLUDE_SUFFIXES:
        return True
    if str(relative).startswith(EXCLUDED_TREES):
        return True
    if (
        relative.parent == ADAPTER_DIR
        and relative.suffix == ".sh"
        and relative.stem not in SHIPPED_ADAPTERS
    ):
        return True
    if (
        relative.parent == RUNTIME_PATCH_DIR
        and relative.name not in SHIPPED_PATCHES
    ):
        return True
    return any(relative.match(pattern) for pattern in EXCLUDE_GLOBS)


def iter_source_files() -> list[tuple[Path, str]]:
    """(source path, relative destination) for everything the release carries."""
    entries: list[tuple[Path, str]] = []
    for directory in INCLUDE_DIRS:
        root = REPO / directory
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not (path.is_file() or path.is_symlink()) or should_skip(path.relative_to(REPO)):
                continue
            entries.append((path, str(path.relative_to(REPO))))
    for name in INCLUDE_FILES:
        path = REPO / name
        if path.is_file():
            entries.append((path, name))
    docs = REPO / "docs"
    for path in sorted(docs.rglob("*")):
        if not path.is_file():
            continue
        if path.parent != docs or path.name not in DOC_ALLOW:
            continue
        entries.append((path, str(path.relative_to(REPO))))
    for extra in (
        "datasets/manifest.json",
        "datasets/README.md",
        "paper/PostTrainBench-Pro.pdf",
    ):
        path = REPO / extra
        if path.is_file():
            entries.append((path, extra))
    return entries


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan(path: Path, relative: Path) -> tuple[list[dict], list[dict]]:
    """(secret findings, site-specific path findings), each with file and line."""
    secrets, sites = [], []
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return secrets, sites
    # Public examples and owned evaluator references are part of the contract.
    site_paths_matter = True
    for number, line in enumerate(text.splitlines(), 1):
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                secrets.append({"file": str(relative), "line": number, "kind": label})
        if site_paths_matter:
            for label, pattern in SITE_PATTERNS:
                if pattern.search(line):
                    sites.append({"file": str(relative), "line": number, "kind": label})
    return secrets, sites


def verify_exclusions(shipped: list[str]) -> list[str]:
    """Where the manifest's own account of the release disagrees with it.

    `excluded` and `shipped_notes` are read as fact by whoever receives the
    tarball, and neither is derived from the copy: they are hand-maintained
    lists that drift the moment a path moves.  A release that ships what it
    says it withheld -- or documents as present something it dropped -- is
    worse than one that says nothing, so a mismatch stops the build.

    A partial entry thins a directory out instead of dropping it, so members of
    it are expected in `shipped`; only that the pattern still matches something
    in the checkout is worth asserting, and should_skip already enforces which
    members survive.

    `shipped` is what was copied out of the checkout.  The empty system/
    skeleton the build creates afterwards is not part of it: `system` is
    excluded as a source tree, and the skeleton carries nothing from it.
    """
    problems = []
    for entry in sorted(EXCLUDED_ROOTS):
        if entry in PARTIAL_EXCLUSIONS:
            continue
        hits = [path for path in shipped
                if path == entry or path.startswith(entry.rstrip("/") + "/")]
        if hits:
            problems.append(
                f"excluded but shipped: {entry} ({len(hits)} file(s), e.g. {hits[0]})"
            )
    for entry in sorted(SHIPPED_NOTES):
        if any(character in entry for character in "*?"):
            if not any(fnmatch.fnmatch(path, entry) for path in shipped):
                problems.append(f"noted as shipped but absent: {entry}")
            continue
        if not any(path == entry or path.startswith(entry.rstrip("/") + "/")
                   for path in shipped):
            problems.append(f"noted as shipped but absent: {entry}")
    return problems



def build(version: str, run_tests: bool, name: str = "posttrain-environment") -> int:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9._-]+)?", version):
        raise ValueError("version must be a semantic version, not a filesystem path")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("invalid package name")
    target = DIST / f"{name}-{version}"
    tarball = DIST / f"{name}-{version}.tar.gz"
    if target.exists() or target.is_symlink() or tarball.exists() or tarball.is_symlink():
        print(f"refusing to replace an existing release: {target}", file=sys.stderr)
        return 2
    DIST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-{version}-", dir=DIST) as temporary:
        staging = Path(temporary) / target.name
        staging.mkdir()
        result = build_staged(staging, version, run_tests, name)
        if result:
            return result
        staged_archive = Path(temporary) / tarball.name
        with tarfile.open(staged_archive, "w:gz") as archive:
            archive.add(staging, arcname=target.name)
        # Never replace an existing archive, including one created concurrently.
        os.link(staged_archive, tarball)
        try:
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"release appeared during build: {target}")
            staging.rename(target)
        except BaseException:
            tarball.unlink()
            raise
    print(f"release: {target}")
    print(f"tarball: {tarball}")
    return 0


def build_staged(target: Path, version: str, run_tests: bool, name: str) -> int:

    entries = iter_source_files()
    problems = verify_exclusions([relative for _, relative in entries])
    if problems:
        for problem in problems:
            print(f"invalid release manifest: {problem}", file=sys.stderr)
        return 2
    files = []
    secrets: list[dict] = []
    sites: list[dict] = []
    for source, relative in entries:
        if relative == "tools/build_release.py":
            # This file contains the patterns it searches for (and the list of
            # excluded paths); scanning it only reports itself.
            pass
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            # Task profiles share one evaluator through relative symlinks; a
            # release that flattened them into copies would silently double the
            # payload and change what the baseline hashes.
            link = os.readlink(source)
            if Path(link).is_absolute() or not source.resolve().is_relative_to(REPO.resolve()):
                print(f"release symlink escapes source tree: {relative}", file=sys.stderr)
                return 2
            os.symlink(link, destination)
            files.append({"path": relative, "symlink": link, "bytes": 0, "sha256": ""})
            continue
        shutil.copy2(source, destination)
        files.append({"path": relative, "bytes": destination.stat().st_size,
                      "sha256": sha256_of(destination)})
        if relative != "tools/build_release.py" and not source.is_symlink():
            found_secrets, found_sites = scan(destination, Path(relative))
            secrets.extend(found_secrets)
            sites.extend(found_sites)

    for entry in files:
        if "symlink" in entry:
            destination = target / entry["path"]
            if not destination.exists() or not destination.resolve().is_relative_to(target.resolve()):
                print(f"release symlink has no shipped target: {entry['path']}", file=sys.stderr)
                return 2

    # config.sh defaults PT_ROOT to <repo>/system; the directory has to exist and
    # stays empty (runs, images and installed runtimes are site-owned).
    for skeleton in ("runs", "images", "agent_runtimes", "task_assets"):
        directory = target / "system" / skeleton
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".gitkeep").write_text("", encoding="utf-8")
        files.append({"path": f"system/{skeleton}/.gitkeep", "bytes": 0,
                      "sha256": hashlib.sha256(b"").hexdigest()})

    manifest = {
        "schema_version": 1,
        "name": name,
        "version": version,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": files,
        "excluded": [{"path": path, "reason": reason} for path, reason in sorted(EXCLUDED_ROOTS.items())],
        "shipped_notes": [{"path": path, "reason": reason} for path, reason in sorted(SHIPPED_NOTES.items())],
        "secret_scan": secrets,
        "site_path_scan": sites,
        "total_bytes": sum(entry["bytes"] for entry in files),
        "file_count": len(files),
    }
    manifest["manifest_excluded_from_file_count"] = True
    (target / "RELEASE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(f"{len(files)} files, {manifest['total_bytes']/1e6:.1f} MB -> {target}")
    if secrets:
        print(f"\nSECRET SCAN: {len(secrets)} finding(s) -- release must not ship", file=sys.stderr)
        for finding in secrets[:20]:
            print(f"  {finding['kind']}: {finding['file']}:{finding['line']}", file=sys.stderr)
    else:
        print("secret scan: clean")
    print(f"site-specific references: {len(sites)}")
    for finding in sites[:20]:
        print(f"  {finding['kind']}: {finding['file']}:{finding['line']}", file=sys.stderr)
    if secrets or sites:
        print("release blocked by scan findings; no release published", file=sys.stderr)
        return 2

    if run_tests:
        print("\nrunning the suite inside the release tree ...")
        # The suite must not leave .pyc files behind: the tree is what a reader
        # receives, and a stale cache makes a rebuild look different from what
        # was tested.
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=target, text=True, capture_output=True, env=environment,
        )
        for cache in target.rglob("__pycache__"):
            shutil.rmtree(cache, ignore_errors=True)
        test_log = DIST / f"{name}-{version}.tests.log"
        test_log.write_text(result.stdout + result.stderr, encoding="utf-8")
        print(f"complete test log: {test_log}")
        tail = (result.stdout + result.stderr).strip().splitlines()[-8:]
        print("\n".join(tail))
        if result.returncode != 0:
            print("release tests FAILED", file=sys.stderr)
            return result.returncode
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", default="1.0.1")
    parser.add_argument("--name", default="posttrain-environment", help="package name")
    parser.add_argument("--test", action="store_true", help="run the suite inside the staged tree")
    args = parser.parse_args(argv)
    return build(args.version, args.test, args.name)


if __name__ == "__main__":
    sys.exit(main())
