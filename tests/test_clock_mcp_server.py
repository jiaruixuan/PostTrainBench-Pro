import json
import subprocess
import sys
import unittest
from pathlib import Path


SERVER = Path(__file__).resolve().parents[1] / "lib" / "clock_mcp_server.py"


class ClockMcpServerTest(unittest.TestCase):
    def setUp(self):
        self.process = subprocess.Popen(
            [sys.executable, str(SERVER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def tearDown(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.communicate(timeout=3)

    def rpc(self, request):
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if response == "":
            self.fail(self.process.stderr.read())
        return json.loads(response)

    def test_advertises_and_executes_bounded_sleep_tool(self):
        initialized = self.rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }
        )
        self.assertEqual(initialized["result"]["serverInfo"]["name"], "clock")

        tools = self.rpc(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        self.assertEqual([tool["name"] for tool in tools["result"]["tools"]], ["sleep"])

        slept = self.rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "sleep", "arguments": {"seconds": 0.01}},
            }
        )
        self.assertFalse(slept["result"]["isError"])
        self.assertEqual(slept["result"]["content"][0]["text"], "slept 0.01 seconds")

        rejected = self.rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "sleep", "arguments": {"seconds": 86401}},
            }
        )
        self.assertTrue(rejected["result"]["isError"])
        self.assertIn("between 0 and 86400", rejected["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
