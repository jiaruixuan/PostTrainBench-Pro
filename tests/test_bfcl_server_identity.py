"""The BFCL readiness check must verify *whose* server answered.

Readiness used to mean "something answers on the port", which is how a run that
never started its own server could score another run's model, and two servers
on one port could split requests.  The evaluator now requires the
served-model list to be exactly the alias the framework assigned; this test
executes that check against a stub server.
"""

from __future__ import annotations

import http.server
import json
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
BFCL = (
    HARNESS
    / "task_profiles/_shared/references/eval_tooluse_four_gpu"
    / "eval_bfcl_full_no_web_single_gpu.sh"
)
MARKER = re.compile(r'"\$PY" - "\$BASE_PORT" "\$SERVED" <<\'PY\'\n(.*?)\nPY', re.DOTALL)


class StubModels(http.server.BaseHTTPRequestHandler):
    payload: dict = {"data": []}

    def do_GET(self):  # noqa: N802 - http.server API
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class BfclServerIdentityTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(BFCL.is_file(), "BFCL evaluator entry point is missing")
        match = MARKER.search(BFCL.read_text(encoding="utf-8"))
        self.assertIsNotNone(match, "BFCL evaluator lost its server identity check")
        self.snippet = match.group(1)
        self.server = http.server.HTTPServer(("127.0.0.1", 0), StubModels)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.temp = tempfile.TemporaryDirectory()
        self.script = Path(self.temp.name) / "identity.py"
        self.script.write_text(self.snippet, encoding="utf-8")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def run_check(self, expected: str):
        return subprocess.run(
            [sys.executable, str(self.script), str(self.port), expected],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_accepts_the_assigned_alias(self):
        StubModels.payload = {"data": [{"id": "bfcl-run_abc-e8ec53a4765b"}]}

        result = self.run_check("bfcl-run_abc-e8ec53a4765b")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("served-model identity ok", result.stdout)

    def test_rejects_a_foreign_model(self):
        StubModels.payload = {"data": [{"id": "math-candidate"}]}

        result = self.run_check("bfcl-run_abc-e8ec53a4765b")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("server identity mismatch", result.stderr)
        self.assertIn("math-candidate", result.stderr)

    def test_rejects_an_empty_model_list(self):
        StubModels.payload = {"data": []}

        result = self.run_check("bfcl-run_abc-e8ec53a4765b")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("server identity mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
