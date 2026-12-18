import os
import subprocess
import unittest
from pathlib import Path
SCRIPT=Path(__file__).resolve().parents[1]/"task_profiles/_shared/references/eval_tooluse_four_gpu/run_tau_clean_tools_accounted_host.sh"
class WatchdogTests(unittest.TestCase):
    def run_iteration(self,pid):
        text=SCRIPT.read_text()
        start=text.index("      for index in")
        end=text.index("      sleep 2",start)
        body=text[start:end]
        return subprocess.run(["bash","-uc","vllm_pids=("+pid+"); worker_pids=();\n"+body],env={**os.environ,"BASH_ENV":"/dev/null"},capture_output=True,text=True)
    def test_live_single_gpu_server_does_not_crash_monitor(self):
        r=self.run_iteration("$$")
        self.assertEqual(r.returncode,0,r.stderr)
    def test_dead_single_gpu_server_is_detected(self):
        r=self.run_iteration("999999999")
        self.assertNotEqual(r.returncode,0)
        self.assertIn("exited during Tau",r.stderr)
