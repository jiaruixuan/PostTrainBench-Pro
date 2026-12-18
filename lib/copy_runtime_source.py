#!/usr/bin/env python3
"""Create an atomic runtime-source snapshot from a Git worktree.

The Git index is the allowlist, but file contents and types come from the
current worktree.  This preserves local tracked changes without copying
ignored files, ordinary untracked files, or repository metadata.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


MARKER_NAME = ".posttrain-source-snapshot-v1.json"
MARKER_POLICY = "git-index-working-tree-v1"
MARKER_PAYLOAD = {
    "policy": MARKER_POLICY,
    "schema_version": 1,
}
MARKER_BYTES = (
    json.dumps(MARKER_PAYLOAD, sort_keys=True, separators=(",", ":")) + "\n"
).encode("utf-8")

_INDEX_RECORD = re.compile(
    rb"(?P<mode>[0-7]{6}) (?P<object>[0-9a-f]+) (?P<stage>[0-3])\t(?P<path>.*)",
    re.DOTALL,
)
_BLOB_MODES = {b"100644", b"100755", b"120000"}
_GITLINK_MODE = b"160000"
_AT_FDCWD = -100
_RENAME_NOREPLACE = 1


class SourceCopyError(RuntimeError):
    """A source tree cannot be copied without weakening the policy."""


class _DestinationAppeared(RuntimeError):
    pass


class _AtomicNoReplaceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class _IndexEntry:
    mode: bytes
    path_bytes: bytes
    parts: tuple[str, ...]


@dataclass(frozen=True)
class _OwnedStage:
    path: Path
    parent: Path
    prefix: str
    device: int
    inode: int


def _git_process(repo: Path, arguments: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    environment = os.environ.copy()
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    environment["GIT_TERMINAL_PROMPT"] = "0"
    environment["LC_ALL"] = "C"
    return subprocess.run(
        ["git", "-C", os.fspath(repo), *arguments],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
    )


def _git(repo: Path, arguments: Sequence[str]) -> bytes:
    result = _git_process(repo, arguments)
    if result.returncode != 0:
        detail = os.fsdecode(result.stderr).strip() or f"exit status {result.returncode}"
        raise SourceCopyError(
            f"Git command failed in {repo}: git {' '.join(arguments)}: {detail}"
        )
    return result.stdout


def _decode_git_line(output: bytes, description: str) -> str:
    if not output.endswith(b"\n"):
        raise SourceCopyError(f"Git returned an invalid {description}")
    return os.fsdecode(output[:-1])


def _canonical_repository(path: Path) -> Path:
    requested = Path(os.path.abspath(os.fspath(path)))
    try:
        resolved = requested.resolve(strict=True)
    except OSError as exc:
        raise SourceCopyError(f"runtime source does not exist: {requested}: {exc}") from exc
    if not resolved.is_dir():
        raise SourceCopyError(f"runtime source is not a directory: {requested}")

    result = _git_process(resolved, ["rev-parse", "--show-toplevel"])
    if result.returncode != 0:
        raise SourceCopyError(f"runtime source is not a Git worktree: {requested}")
    top_text = _decode_git_line(result.stdout, "worktree root")
    try:
        top = Path(top_text).resolve(strict=True)
    except OSError as exc:
        raise SourceCopyError(f"Git worktree root is invalid: {top_text}: {exc}") from exc
    if top != resolved:
        raise SourceCopyError(f"runtime source must be the Git worktree root: {requested}")

    bare = _decode_git_line(
        _git(resolved, ["rev-parse", "--is-bare-repository"]),
        "bare-repository status",
    )
    if bare != "false":
        raise SourceCopyError(f"runtime source is a bare Git repository: {requested}")
    return resolved


def _reject_sparse_repository(repo: Path) -> None:
    sparse = _git_process(repo, ["config", "--bool", "core.sparseCheckout"])
    if sparse.returncode not in (0, 1):
        detail = os.fsdecode(sparse.stderr).strip() or f"exit status {sparse.returncode}"
        raise SourceCopyError(f"cannot inspect sparse-checkout state in {repo}: {detail}")
    if sparse.returncode == 0 and sparse.stdout.strip() == b"true":
        raise SourceCopyError(f"sparse worktrees are not supported: {repo}")

    tagged = _git(repo, ["ls-files", "--cached", "-t", "-z"])
    for record in tagged.split(b"\0"):
        if record.startswith(b"S "):
            raise SourceCopyError(
                f"skip-worktree entries are not supported in runtime source: {repo}"
            )


def _path_parts(path_bytes: bytes, repo: Path) -> tuple[str, ...]:
    components = path_bytes.split(b"/")
    if (
        not path_bytes
        or path_bytes.startswith(b"/")
        or any(component in (b"", b".", b"..") for component in components)
    ):
        raise SourceCopyError(f"Git index contains an unsafe path in {repo}")
    return tuple(os.fsdecode(component) for component in components)


def _index_entries(repo: Path) -> tuple[_IndexEntry, ...]:
    _reject_sparse_repository(repo)
    raw = _git(repo, ["ls-files", "--cached", "--stage", "-z"])
    entries: list[_IndexEntry] = []
    seen: set[bytes] = set()
    for record in raw.split(b"\0"):
        if not record:
            continue
        match = _INDEX_RECORD.fullmatch(record)
        if match is None:
            raise SourceCopyError(f"cannot parse Git index entry in {repo}")
        if match.group("stage") != b"0":
            raise SourceCopyError(f"unmerged Git index is not supported: {repo}")
        mode = match.group("mode")
        if mode not in _BLOB_MODES and mode != _GITLINK_MODE:
            raise SourceCopyError(
                f"unsupported Git index mode {os.fsdecode(mode)} in {repo}"
            )
        path_bytes = match.group("path")
        if path_bytes in seen:
            raise SourceCopyError(f"duplicate Git index path in {repo}")
        seen.add(path_bytes)
        entries.append(
            _IndexEntry(
                mode=mode,
                path_bytes=path_bytes,
                parts=_path_parts(path_bytes, repo),
            )
        )
    return tuple(entries)


def _source_leaf(repo: Path, parts: tuple[str, ...]) -> Path | None:
    current = repo
    for component in parts[:-1]:
        current = current / component
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            return None
        if not stat.S_ISDIR(metadata.st_mode):
            raise SourceCopyError(
                f"tracked path has a non-directory or symlink ancestor: {current}"
            )
    return current / parts[-1]


def _ensure_directory(root: Path, parts: tuple[str, ...]) -> Path:
    current = root
    for component in parts:
        current = current / component
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            current.mkdir(mode=0o755)
            continue
        if not stat.S_ISDIR(metadata.st_mode):
            raise SourceCopyError(f"snapshot path collision at {current}")
    return current


def _copy_regular(source: Path, destination: Path) -> None:
    source_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    source_flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    destination_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    destination_flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        source_fd = os.open(source, source_flags)
    except OSError as exc:
        raise SourceCopyError(f"cannot safely open tracked file {source}: {exc}") from exc

    destination_fd: int | None = None
    try:
        before = os.fstat(source_fd)
        if not stat.S_ISREG(before.st_mode):
            raise SourceCopyError(f"tracked path changed to a special file: {source}")
        destination_fd = os.open(destination, destination_flags, 0o600)
        while True:
            block = os.read(source_fd, 1024 * 1024)
            if not block:
                break
            view = memoryview(block)
            while view:
                written = os.write(destination_fd, view)
                view = view[written:]
        os.fchmod(destination_fd, stat.S_IMODE(before.st_mode))
        after = os.fstat(source_fd)
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
            raise SourceCopyError(f"tracked file changed while being copied: {source}")
    finally:
        os.close(source_fd)
        if destination_fd is not None:
            os.close(destination_fd)

    try:
        os.utime(
            destination,
            ns=(before.st_atime_ns, before.st_mtime_ns),
            follow_symlinks=False,
        )
    except OSError as exc:
        raise SourceCopyError(f"cannot preserve tracked file metadata for {source}: {exc}") from exc


def _copy_symlink(source: Path, destination: Path) -> None:
    try:
        before = os.lstat(source)
        target = os.readlink(source)
        after = os.lstat(source)
    except OSError as exc:
        raise SourceCopyError(f"cannot safely read tracked symlink {source}: {exc}") from exc
    if not stat.S_ISLNK(before.st_mode) or (
        before.st_dev,
        before.st_ino,
        before.st_ctime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_ctime_ns,
    ):
        raise SourceCopyError(f"tracked symlink changed while being copied: {source}")
    os.symlink(target, destination)


def _copy_blob(source: Path | None, destination: Path) -> None:
    if source is None:
        return
    try:
        metadata = os.lstat(source)
    except FileNotFoundError:
        return
    if stat.S_ISREG(metadata.st_mode):
        _copy_regular(source, destination)
    elif stat.S_ISLNK(metadata.st_mode):
        _copy_symlink(source, destination)
    else:
        raise SourceCopyError(
            f"tracked path is neither a regular file nor a symlink: {source}"
        )


def _submodule_root(source: Path, parent_repo: Path) -> Path | None:
    try:
        metadata = os.lstat(source)
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(metadata.st_mode):
        raise SourceCopyError(f"Git submodule path is not a directory: {source}")

    probe = _git_process(source, ["rev-parse", "--show-toplevel"])
    if probe.returncode != 0:
        if os.path.lexists(source / ".git"):
            raise SourceCopyError(f"Git submodule has invalid metadata: {source}")
        return None
    top_text = _decode_git_line(probe.stdout, "submodule worktree root")
    try:
        top = Path(top_text).resolve(strict=True)
        child = source.resolve(strict=True)
    except OSError as exc:
        raise SourceCopyError(f"Git submodule path is invalid: {source}: {exc}") from exc
    if top != child:
        if os.path.lexists(source / ".git"):
            raise SourceCopyError(f"Git submodule has mismatched metadata: {source}")
        return None

    superproject_text = _decode_git_line(
        _git(child, ["rev-parse", "--show-superproject-working-tree"]),
        "submodule superproject root",
    )
    if not superproject_text:
        raise SourceCopyError(f"Gitlink contains a standalone repository: {source}")
    try:
        superproject = Path(superproject_text).resolve(strict=True)
    except OSError as exc:
        raise SourceCopyError(
            f"Git submodule superproject is invalid: {source}: {exc}"
        ) from exc
    if superproject != parent_repo:
        raise SourceCopyError(f"Git submodule belongs to another superproject: {source}")
    return _canonical_repository(child)


def _copy_repository(
    repo: Path,
    snapshot_root: Path,
    destination_prefix: tuple[str, ...],
    visited: set[tuple[int, int]],
) -> None:
    repo = _canonical_repository(repo)
    repo_stat = os.stat(repo)
    identity = (repo_stat.st_dev, repo_stat.st_ino)
    if identity in visited:
        raise SourceCopyError(f"recursive or duplicate Git worktree encountered: {repo}")
    visited.add(identity)

    entries = _index_entries(repo)
    for entry in entries:
        if not destination_prefix and entry.path_bytes == os.fsencode(MARKER_NAME):
            raise SourceCopyError(
                f"runtime source tracks reserved snapshot marker {MARKER_NAME}: {repo}"
            )
        source = _source_leaf(repo, entry.parts)
        output_parts = destination_prefix + entry.parts
        if entry.mode == _GITLINK_MODE:
            output = _ensure_directory(snapshot_root, output_parts)
            if source is None:
                continue
            child = _submodule_root(source, repo)
            if child is not None:
                _copy_repository(child, snapshot_root, output_parts, visited)
            continue

        parent = _ensure_directory(snapshot_root, output_parts[:-1])
        _copy_blob(source, parent / output_parts[-1])

    if entries != _index_entries(repo):
        raise SourceCopyError(f"Git index changed while runtime source was copied: {repo}")


def _write_marker(snapshot: Path) -> None:
    marker = snapshot / MARKER_NAME
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(marker, flags, 0o444)
    try:
        view = memoryview(MARKER_BYTES)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
    finally:
        os.close(descriptor)


def _validate_existing_destination(destination: Path) -> None:
    try:
        metadata = os.lstat(destination)
    except FileNotFoundError as exc:
        raise SourceCopyError(f"runtime source destination disappeared: {destination}") from exc
    if not stat.S_ISDIR(metadata.st_mode):
        raise SourceCopyError(
            f"runtime source destination is not a real directory: {destination}"
        )

    marker = destination / MARKER_NAME
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(marker, flags)
    except OSError as exc:
        raise SourceCopyError(
            f"runtime source destination lacks valid snapshot provenance: {destination}"
        ) from exc
    try:
        marker_stat = os.fstat(descriptor)
        chunks: list[bytes] = []
        remaining = len(MARKER_BYTES) + 1
        while remaining:
            chunk = os.read(descriptor, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        contents = b"".join(chunks)
    finally:
        os.close(descriptor)
    if not stat.S_ISREG(marker_stat.st_mode) or contents != MARKER_BYTES:
        raise SourceCopyError(
            f"runtime source destination has invalid snapshot provenance: {destination}"
        )


def _make_owned_stage(parent: Path, destination_name: str) -> _OwnedStage:
    prefix = f".{destination_name}.source-snapshot."
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    metadata = os.lstat(path)
    if not stat.S_ISDIR(metadata.st_mode):
        raise SourceCopyError(f"temporary snapshot is not a directory: {path}")
    return _OwnedStage(
        path=path,
        parent=parent,
        prefix=prefix,
        device=metadata.st_dev,
        inode=metadata.st_ino,
    )


def _remove_owned_stage(stage: _OwnedStage) -> None:
    if not os.path.lexists(stage.path):
        return
    metadata = os.lstat(stage.path)
    if (
        stage.path.parent != stage.parent
        or not stage.path.name.startswith(stage.prefix)
        or not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_dev != stage.device
        or metadata.st_ino != stage.inode
    ):
        raise SourceCopyError(
            f"refusing to clean unverified temporary snapshot: {stage.path}"
        )
    shutil.rmtree(stage.path)


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        renameat2 = libc.renameat2
    except AttributeError as exc:
        raise _AtomicNoReplaceUnavailable from exc
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        _AT_FDCWD,
        os.fsencode(source),
        _AT_FDCWD,
        os.fsencode(destination),
        _RENAME_NOREPLACE,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in (errno.EEXIST, errno.ENOTEMPTY):
        raise _DestinationAppeared
    unavailable_errors = {
        errno.EINVAL,
        errno.ENOSYS,
        errno.EOPNOTSUPP,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
    if error_number in unavailable_errors:
        raise _AtomicNoReplaceUnavailable
    raise SourceCopyError(
        f"cannot atomically publish runtime source {destination}: "
        f"{os.strerror(error_number)}"
    )


def _publish_over_owned_destination_claim(
    stage: _OwnedStage,
    destination: Path,
) -> None:
    """Publish when ``RENAME_NOREPLACE`` is unsupported.

    ``mkdir`` atomically claims the absent destination without replacing
    anything. After verifying that the claim is still the same empty directory,
    one ordinary directory rename atomically replaces only that owned claim
    with the already-complete, marked stage. An interruption before the rename
    leaves an unmarked destination that future calls reject.
    """

    try:
        destination.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise _DestinationAppeared from exc
    except OSError as exc:
        raise SourceCopyError(
            f"cannot claim runtime source destination {destination}: {exc}"
        ) from exc

    try:
        claimed = os.lstat(destination)
        contents = list(os.scandir(destination))
    except OSError as exc:
        raise SourceCopyError(
            f"cannot verify claimed runtime source destination "
            f"{destination}: {exc}"
        ) from exc
    if not stat.S_ISDIR(claimed.st_mode):
        raise SourceCopyError(
            f"claimed runtime source destination is not a directory: {destination}"
        )
    if contents:
        raise SourceCopyError(
            f"claimed runtime source destination is not empty: {destination}"
        )

    try:
        current = os.lstat(destination)
        if (
            not stat.S_ISDIR(current.st_mode)
            or current.st_dev != claimed.st_dev
            or current.st_ino != claimed.st_ino
        ):
            raise SourceCopyError(
                f"claimed runtime source destination changed identity: {destination}"
            )
        os.rename(stage.path, destination)
    except SourceCopyError:
        raise
    except OSError as exc:
        raise SourceCopyError(
            f"cannot atomically replace owned runtime source destination "
            f"claim {destination}: {exc}"
        ) from exc

    try:
        published = os.lstat(destination)
    except OSError as exc:
        raise SourceCopyError(
            f"cannot verify published runtime source {destination}: {exc}"
        ) from exc
    if (
        not stat.S_ISDIR(published.st_mode)
        or published.st_dev != stage.device
        or published.st_ino != stage.inode
    ):
        raise SourceCopyError(
            f"published runtime source has unexpected identity: {destination}"
        )
    _validate_existing_destination(destination)


def _publish_snapshot(stage: _OwnedStage, destination: Path) -> None:
    try:
        _rename_noreplace(stage.path, destination)
    except _AtomicNoReplaceUnavailable:
        _publish_over_owned_destination_claim(stage, destination)


def copy_runtime_source(source: Path | str, destination: Path | str) -> bool:
    """Copy ``source`` into an absent ``destination``.

    Returns ``True`` when this call publishes the snapshot and ``False`` when
    an already valid snapshot exists. Existing unmarked or malformed
    destinations always fail.
    """

    destination_path = Path(os.path.abspath(os.fspath(destination)))
    if os.path.lexists(destination_path):
        _validate_existing_destination(destination_path)
        return False

    parent_input = destination_path.parent
    parent_input.mkdir(parents=True, exist_ok=True)
    try:
        parent = parent_input.resolve(strict=True)
    except OSError as exc:
        raise SourceCopyError(
            f"runtime source destination parent is invalid: {parent_input}: {exc}"
        ) from exc
    if not parent.is_dir():
        raise SourceCopyError(
            f"runtime source destination parent is not a directory: {parent}"
        )
    destination_path = parent / destination_path.name
    if os.path.lexists(destination_path):
        _validate_existing_destination(destination_path)
        return False

    source_path = _canonical_repository(Path(source))
    if destination_path == source_path or source_path in destination_path.parents:
        raise SourceCopyError(
            f"runtime source destination may not be inside its source: {destination_path}"
        )

    owned_stage = _make_owned_stage(parent, destination_path.name)
    try:
        _copy_repository(source_path, owned_stage.path, (), set())
        _write_marker(owned_stage.path)
        try:
            _publish_snapshot(owned_stage, destination_path)
        except _DestinationAppeared:
            _validate_existing_destination(destination_path)
            return False
        return True
    finally:
        _remove_owned_stage(owned_stage)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "atomically copy current Git-indexed runtime source files while "
            "excluding ignored and untracked artifacts"
        )
    )
    parser.add_argument("source")
    parser.add_argument("destination")
    arguments = parser.parse_args(argv)
    try:
        created = copy_runtime_source(arguments.source, arguments.destination)
    except SourceCopyError as exc:
        print(f"copy-runtime-source: {exc}", file=sys.stderr)
        return 1
    action = "created" if created else "already valid"
    print(f"{action}: {arguments.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
