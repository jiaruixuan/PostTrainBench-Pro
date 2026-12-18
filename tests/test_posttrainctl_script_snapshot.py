import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path


CTL = Path(__file__).resolve().parents[1] / 'bin/posttrainctl'


class ScriptSnapshotTest(unittest.TestCase):
    def assert_live_edit_isolated(self, inherited):
        prefix = CTL.read_text().split('\nENVIRONMENT_DIR=', 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / 'bin/posttrainctl'
            script.parent.mkdir()
            ready, release = root / 'ready', root / 'release'
            body = '''
main() {
  touch "$1"
  while [ ! -e "$2" ]; do sleep 0.01; done
  printf 'COMMAND_COMPLETED\\n'
}
main "$@"
'''
            # Ensure the tail is beyond Bash's input buffer when main waits.
            original = prefix + body + ('# padding\n' * 10000) + "printf 'ORIGINAL_TAIL\\n'\n"
            script.write_text(original)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith('POSTTRAINCTL_')}
            env.update(inherited)
            proc = subprocess.Popen(['bash', str(script), str(ready), str(release)],
                                    env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(ready.exists(), 'fixture did not reach long-running command')
                script.write_text(original.replace('ORIGINAL_TAIL', 'MODIFIED_TAIL'))
                release.touch()
                stdout, stderr = proc.communicate(timeout=5)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertEqual(stdout, 'COMMAND_COMPLETED\nORIGINAL_TAIL\n')
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()

    def test_fresh_command_survives_live_script_edit(self):
        self.assert_live_edit_isolated({})

    def test_legacy_parent_snapshot_marker_does_not_skip_child_snapshot(self):
        self.assert_live_edit_isolated({'POSTTRAINCTL_SCRIPT_SNAPSHOT': '1'})

    def test_parent_process_snapshot_does_not_skip_child_snapshot(self):
        self.assert_live_edit_isolated({'POSTTRAINCTL_SCRIPT_SNAPSHOT': '1',
                                       'POSTTRAINCTL_SCRIPT_SNAPSHOT_PID': str(os.getpid())})


if __name__ == '__main__':
    unittest.main()
