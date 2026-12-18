from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import host_control


class HostControlTest(unittest.TestCase):
    def test_only_private_regular_control_files_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            root = host_control.create(run, "train_runs/one")
            script = root / "launcher.sh"
            script.write_text("exit 0\n")
            script.chmod(0o700)
            host_control.check(script)
            script.chmod(0o770)
            with self.assertRaises(ValueError):
                host_control.check(script)
            script.unlink()
            outside = run / "agent.sh"
            outside.write_text("exit 0\n")
            script.symlink_to(outside)
            with self.assertRaises(ValueError):
                host_control.check(script)
            with self.assertRaises(ValueError):
                host_control.check(outside)

    def test_control_directory_cannot_be_redirected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "tmp").mkdir()
            (run / "host_control").symlink_to(run / "tmp", target_is_directory=True)
            with self.assertRaises(ValueError):
                host_control.create(run)

    def test_subdirectory_cannot_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in ("../tmp", "/tmp"):
                with self.assertRaises(ValueError):
                    host_control.create(Path(tmp), path)
