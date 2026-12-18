import errno
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock


HARNESS = Path(__file__).resolve().parents[1]
LIB = HARNESS / "lib"
sys.path.insert(0, str(LIB))

import copy_runtime_source as copier  # noqa: E402


class RuntimeSourceCopyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, repo, *arguments, check=True):
        result = subprocess.run(
            ["git", "-C", str(repo), *arguments],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if check and result.returncode != 0:
            self.fail(
                f"git {' '.join(arguments)} failed in {repo}:\n{result.stderr}"
            )
        return result

    def initialize_repo(self, name):
        repo = self.root / name
        repo.mkdir()
        subprocess.run(
            ["git", "init", "--quiet", str(repo)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.git(repo, "config", "user.name", "Runtime Source Fixture")
        self.git(repo, "config", "user.email", "fixture@example.invalid")
        return repo

    def commit_all(self, repo, message="fixture"):
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "--quiet", "-m", message)

    @staticmethod
    def write(path, contents):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    def make_repo(self, name, files):
        repo = self.initialize_repo(name)
        for relative, contents in files.items():
            self.write(repo / relative, contents)
        self.commit_all(repo)
        return repo

    def assert_no_staging_directories(self, destination):
        self.assertEqual(
            [
                path
                for path in
                destination.parent.glob(
                    f".{destination.name}.source-snapshot.*"
                )
                if path.is_dir()
            ],
            [],
        )

    def test_copies_current_indexed_worktree_and_filters_artifacts(self):
        repo = self.initialize_repo("source")
        self.write(repo / ".gitignore", "*.cache\nignored-output/\n")
        self.write(repo / "modified.txt", "committed\n")
        self.write(repo / "deleted.txt", "delete me\n")
        self.write(repo / "executable.sh", "#!/bin/sh\nexit 0\n")
        self.write(repo / "space name.txt", "space\n")
        self.write(repo / "-leading-name.txt", "dash\n")
        os.symlink("committed-target", repo / "runtime-link")
        self.commit_all(repo)

        self.write(repo / "modified.txt", "unstaged current bytes\n")
        self.write(repo / "staged.txt", "staged addition\n")
        self.git(repo, "add", "staged.txt")
        self.write(repo / "forced.cache", "tracked despite ignore\n")
        self.git(repo, "add", "-f", "forced.cache")
        (repo / "deleted.txt").unlink()
        (repo / "runtime-link").unlink()
        os.symlink("../../outside-target", repo / "runtime-link")
        (repo / "executable.sh").chmod(0o755)

        self.write(repo / "ordinary-untracked.txt", "must not copy\n")
        self.write(repo / "ignored-output" / "prior.yaml", "must not copy\n")
        self.write(repo / "bytecode.cache", "must not copy\n")

        destination = self.root / "snapshots" / "runtime"
        self.assertTrue(copier.copy_runtime_source(repo, destination))

        self.assertEqual(
            (destination / "modified.txt").read_text(encoding="utf-8"),
            "unstaged current bytes\n",
        )
        self.assertEqual(
            (destination / "staged.txt").read_text(encoding="utf-8"),
            "staged addition\n",
        )
        self.assertEqual(
            (destination / "forced.cache").read_text(encoding="utf-8"),
            "tracked despite ignore\n",
        )
        self.assertFalse((destination / "deleted.txt").exists())
        self.assertTrue((destination / "runtime-link").is_symlink())
        self.assertEqual(
            os.readlink(destination / "runtime-link"),
            "../../outside-target",
        )
        self.assertNotEqual(
            os.stat(destination / "executable.sh").st_mode & 0o111,
            0,
        )
        self.assertTrue((destination / "space name.txt").is_file())
        self.assertTrue((destination / "-leading-name.txt").is_file())

        self.assertFalse(os.path.lexists(destination / ".git"))
        self.assertFalse((destination / "ordinary-untracked.txt").exists())
        self.assertFalse((destination / "ignored-output").exists())
        self.assertFalse((destination / "bytecode.cache").exists())
        self.assertEqual(
            (destination / copier.MARKER_NAME).read_bytes(),
            copier.MARKER_BYTES,
        )

        # Copying is read-only with respect to the shared source.
        self.assertTrue((repo / "ordinary-untracked.txt").is_file())
        self.assertTrue((repo / "ignored-output" / "prior.yaml").is_file())
        self.assert_no_staging_directories(destination)

    def test_valid_existing_destination_is_not_recopied(self):
        repo = self.make_repo("source", {"tracked.txt": "source v1\n"})
        destination = self.root / "runtime"
        self.assertTrue(copier.copy_runtime_source(repo, destination))

        self.write(destination / "tracked.txt", "agent-local edit\n")
        self.write(repo / "tracked.txt", "source v2\n")
        self.assertFalse(copier.copy_runtime_source(repo, destination))
        self.assertEqual(
            (destination / "tracked.txt").read_text(encoding="utf-8"),
            "agent-local edit\n",
        )
        self.assert_no_staging_directories(destination)

    def test_unmarked_corrupt_or_symlink_destination_fails_closed(self):
        repo = self.make_repo("source", {"tracked.txt": "source\n"})

        unmarked = self.root / "unmarked"
        unmarked.mkdir()
        self.write(unmarked / "sentinel", "preserve\n")
        with self.assertRaisesRegex(
            copier.SourceCopyError,
            "lacks valid snapshot",
        ):
            copier.copy_runtime_source(repo, unmarked)
        self.assertEqual(
            (unmarked / "sentinel").read_text(encoding="utf-8"),
            "preserve\n",
        )

        corrupt = self.root / "corrupt"
        self.assertTrue(copier.copy_runtime_source(repo, corrupt))
        corrupt_marker = corrupt / copier.MARKER_NAME
        corrupt_marker.chmod(0o644)
        corrupt_marker.write_bytes(copier.MARKER_BYTES + b" ")
        with self.assertRaisesRegex(copier.SourceCopyError, "invalid snapshot"):
            copier.copy_runtime_source(repo, corrupt)

        target = self.root / "symlink-target"
        target.mkdir()
        (target / copier.MARKER_NAME).write_bytes(copier.MARKER_BYTES)
        linked = self.root / "linked"
        os.symlink(target, linked)
        with self.assertRaisesRegex(copier.SourceCopyError, "not a real directory"):
            copier.copy_runtime_source(repo, linked)

    def test_special_tracked_file_fails_atomically_and_cleans_owned_stage(self):
        repo = self.make_repo("source", {"tracked.txt": "regular\n"})
        (repo / "tracked.txt").unlink()
        os.mkfifo(repo / "tracked.txt")
        destination = self.root / "snapshots" / "runtime"

        with self.assertRaisesRegex(
            copier.SourceCopyError,
            "neither a regular file nor a symlink",
        ):
            copier.copy_runtime_source(repo, destination)

        self.assertFalse(os.path.lexists(destination))
        self.assert_no_staging_directories(destination)

    def test_unsupported_renameat2_uses_owned_directory_claim_fallback(self):
        repo = self.make_repo("source", {"tracked.txt": "source\n"})
        destination = self.root / "snapshots" / "runtime"
        real_rename = os.rename
        rename_calls = []

        with mock.patch.object(
            copier,
            "_rename_noreplace",
            side_effect=copier._AtomicNoReplaceUnavailable,
        ):
            with mock.patch.object(
                copier.os,
                "rename",
                side_effect=lambda source, target: (
                    rename_calls.append((Path(source), Path(target))),
                    real_rename(source, target),
                )[1],
            ):
                self.assertTrue(copier.copy_runtime_source(repo, destination))

        self.assertEqual(
            (destination / "tracked.txt").read_text(encoding="utf-8"),
            "source\n",
        )
        self.assertEqual(
            (destination / copier.MARKER_NAME).read_bytes(),
            copier.MARKER_BYTES,
        )
        self.assertEqual(len(rename_calls), 1)
        self.assertEqual(rename_calls[0][1], destination)
        self.assertTrue(
            rename_calls[0][0].name.startswith(
                f".{destination.name}.source-snapshot."
            )
        )
        self.assert_no_staging_directories(destination)

    def test_fallback_never_replaces_destination_that_appears(self):
        repo = self.make_repo("source", {"tracked.txt": "source\n"})
        destination = self.root / "snapshots" / "runtime"
        destination.parent.mkdir(parents=True)

        def appear_then_report_unsupported(source, target):
            self.assertEqual(Path(target), destination)
            destination.mkdir()
            (destination / "sentinel").write_bytes(b"preserve\n")
            raise copier._AtomicNoReplaceUnavailable

        with mock.patch.object(
            copier,
            "_rename_noreplace",
            side_effect=appear_then_report_unsupported,
        ):
            with self.assertRaisesRegex(
                copier.SourceCopyError,
                "lacks valid snapshot",
            ):
                copier.copy_runtime_source(repo, destination)

        self.assertEqual(
            (destination / "sentinel").read_bytes(),
            b"preserve\n",
        )
        self.assertFalse((destination / copier.MARKER_NAME).exists())
        self.assert_no_staging_directories(destination)

    def test_fallback_rename_error_leaves_unmarked_blocker(self):
        repo = self.make_repo("source", {"tracked.txt": "source\n"})
        destination = self.root / "snapshots" / "runtime"

        with mock.patch.object(
            copier,
            "_rename_noreplace",
            side_effect=copier._AtomicNoReplaceUnavailable,
        ):
            with mock.patch.object(
                copier.os,
                "rename",
                side_effect=OSError(errno.EIO, "injected publication failure"),
                ):
                with self.assertRaisesRegex(
                    copier.SourceCopyError,
                    "owned runtime source destination claim",
                ):
                    copier.copy_runtime_source(repo, destination)

        self.assertTrue(destination.is_dir())
        self.assertEqual(list(destination.iterdir()), [])
        self.assert_no_staging_directories(destination)
        with self.assertRaisesRegex(copier.SourceCopyError, "lacks valid snapshot"):
            copier.copy_runtime_source(repo, destination)

    def test_fallback_refuses_nonempty_owned_claim(self):
        repo = self.make_repo("source", {"tracked.txt": "source\n"})
        destination = self.root / "snapshots" / "runtime"
        real_scandir = os.scandir

        def inject_then_scan(path):
            if isinstance(path, (str, os.PathLike)) and Path(path) == destination:
                (destination / "intruder").write_bytes(b"preserve\n")
            return real_scandir(path)

        with mock.patch.object(
            copier,
            "_rename_noreplace",
            side_effect=copier._AtomicNoReplaceUnavailable,
        ):
            with mock.patch.object(
                copier.os,
                "scandir",
                side_effect=inject_then_scan,
            ):
                with self.assertRaisesRegex(
                    copier.SourceCopyError,
                    "destination is not empty",
                ):
                    copier.copy_runtime_source(repo, destination)

        self.assertEqual(
            (destination / "intruder").read_bytes(),
            b"preserve\n",
        )
        self.assertFalse((destination / copier.MARKER_NAME).exists())
        self.assert_no_staging_directories(destination)

    def test_renameat2_error_classification(self):
        class FakeRenameAt2:
            argtypes = None
            restype = None

            def __call__(self, *arguments):
                return -1

        class FakeLibc:
            renameat2 = FakeRenameAt2()

        source = self.root / "stage"
        destination = self.root / "destination"
        with mock.patch.object(copier.ctypes, "CDLL", return_value=FakeLibc()):
            with mock.patch.object(copier.ctypes, "get_errno", return_value=errno.EINVAL):
                with self.assertRaises(copier._AtomicNoReplaceUnavailable):
                    copier._rename_noreplace(source, destination)

            with mock.patch.object(copier.ctypes, "get_errno", return_value=errno.EIO):
                with self.assertRaisesRegex(
                    copier.SourceCopyError,
                    "cannot atomically publish",
                ):
                    copier._rename_noreplace(source, destination)

    def test_fallback_concurrent_publishers_never_overwrite(self):
        repo = self.make_repo("source", {"tracked.txt": "source\n"})
        destination = self.root / "snapshots" / "runtime"
        ready = threading.Barrier(2)

        def synchronized_unsupported(source, target):
            ready.wait(timeout=10)
            raise copier._AtomicNoReplaceUnavailable

        def publish():
            try:
                return ("result", copier.copy_runtime_source(repo, destination))
            except copier.SourceCopyError as exc:
                return ("error", str(exc))

        with mock.patch.object(
            copier,
            "_rename_noreplace",
            side_effect=synchronized_unsupported,
        ):
            with ThreadPoolExecutor(max_workers=2) as executor:
                outcomes = list(executor.map(lambda _: publish(), range(2)))

        self.assertEqual(outcomes.count(("result", True)), 1)
        loser = [outcome for outcome in outcomes if outcome != ("result", True)]
        self.assertEqual(len(loser), 1)
        self.assertTrue(
            loser[0] == ("result", False)
            or (
                loser[0][0] == "error"
                and "snapshot provenance" in loser[0][1]
            )
        )
        self.assertEqual(
            (destination / "tracked.txt").read_text(encoding="utf-8"),
            "source\n",
        )
        self.assertEqual(
            (destination / copier.MARKER_NAME).read_bytes(),
            copier.MARKER_BYTES,
        )
        self.assert_no_staging_directories(destination)

    def test_non_git_nested_sparse_and_unmerged_sources_are_rejected(self):
        non_git = self.root / "non-git"
        non_git.mkdir()
        with self.assertRaisesRegex(copier.SourceCopyError, "not a Git worktree"):
            copier.copy_runtime_source(non_git, self.root / "non-git-dst")

        repo = self.make_repo("source", {"tracked.txt": "tracked\n"})
        (repo / "nested").mkdir()
        with self.assertRaisesRegex(copier.SourceCopyError, "worktree root"):
            copier.copy_runtime_source(repo / "nested", self.root / "nested-dst")

        self.git(repo, "update-index", "--skip-worktree", "tracked.txt")
        sparse_destination = self.root / "sparse-dst"
        with self.assertRaisesRegex(
            copier.SourceCopyError,
            "skip-worktree",
        ):
            copier.copy_runtime_source(repo, sparse_destination)
        self.assertFalse(sparse_destination.exists())
        self.assert_no_staging_directories(sparse_destination)

        conflict = self.make_repo("conflict", {"conflict.txt": "base\n"})
        initial_branch = self.git(
            conflict, "branch", "--show-current"
        ).stdout.strip()
        self.git(conflict, "checkout", "--quiet", "-b", "side")
        self.write(conflict / "conflict.txt", "side\n")
        self.commit_all(conflict, "side")
        self.git(conflict, "checkout", "--quiet", initial_branch)
        self.write(conflict / "conflict.txt", "main\n")
        self.commit_all(conflict, "main")
        merge = self.git(conflict, "merge", "--quiet", "side", check=False)
        self.assertNotEqual(merge.returncode, 0)

        conflict_destination = self.root / "conflict-dst"
        with self.assertRaisesRegex(copier.SourceCopyError, "unmerged"):
            copier.copy_runtime_source(conflict, conflict_destination)
        self.assertFalse(conflict_destination.exists())
        self.assert_no_staging_directories(conflict_destination)

    def test_initialized_submodule_uses_its_index_and_current_worktree(self):
        child_origin = self.make_repo(
            "child-origin",
            {
                ".gitignore": "*.ignored\n",
                "tracked.txt": "committed child\n",
            },
        )
        parent = self.make_repo("parent", {"parent.txt": "parent\n"})
        self.git(
            parent,
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            "--quiet",
            str(child_origin),
            "module",
        )
        self.commit_all(parent, "add submodule")

        module = parent / "module"
        self.write(module / "tracked.txt", "dirty child worktree\n")
        self.write(module / "staged-child.txt", "staged child\n")
        self.git(module, "add", "staged-child.txt")
        self.write(module / "ordinary-child.txt", "exclude me\n")
        self.write(module / "cache.ignored", "exclude me too\n")

        destination = self.root / "initialized-submodule-dst"
        self.assertTrue(copier.copy_runtime_source(parent, destination))
        copied_module = destination / "module"
        self.assertEqual(
            (copied_module / "tracked.txt").read_text(encoding="utf-8"),
            "dirty child worktree\n",
        )
        self.assertEqual(
            (copied_module / "staged-child.txt").read_text(encoding="utf-8"),
            "staged child\n",
        )
        self.assertFalse((copied_module / "ordinary-child.txt").exists())
        self.assertFalse((copied_module / "cache.ignored").exists())
        self.assertFalse(os.path.lexists(copied_module / ".git"))
        self.assert_no_staging_directories(destination)

    def test_uninitialized_gitlink_is_empty_and_never_descends_into_junk(self):
        child = self.make_repo("child", {"child.txt": "child\n"})
        child_head = self.git(child, "rev-parse", "HEAD").stdout.strip()
        parent = self.make_repo("parent", {"parent.txt": "parent\n"})
        self.git(
            parent,
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{child_head},module",
        )
        self.write(parent / "module" / "junk.txt", "untracked junk\n")
        self.write(parent / "module" / "nested" / "cache.pyc", "junk\n")

        destination = self.root / "uninitialized-submodule-dst"
        self.assertTrue(copier.copy_runtime_source(parent, destination))
        copied_module = destination / "module"
        self.assertTrue(copied_module.is_dir())
        self.assertEqual(list(copied_module.iterdir()), [])
        self.assert_no_staging_directories(destination)

    def test_cli_reports_policy_failure_without_partial_destination(self):
        source = self.root / "plain-directory"
        source.mkdir()
        destination = self.root / "cli-destination"
        result = subprocess.run(
            [
                sys.executable,
                str(LIB / "copy_runtime_source.py"),
                str(source),
                str(destination),
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a Git worktree", result.stderr)
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
