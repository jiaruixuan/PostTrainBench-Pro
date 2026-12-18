"""Parity and override tests for the Math served-model alias.

Each evaluation run must use a unique served model alias instead of a hard-coded ``math-candidate`` across the three
math ``eval.sh`` files with ``${SERVED:-math-candidate}`` so the dispatch layer
can claim a run-unique identity (the same treatment BFCL and Tau already get).

The claim that had to be verified is narrow and checkable: when ``SERVED`` is
absent the evaluator must hand vLLM and ``eval_math.py`` exactly the literal it
handed them before.  This test proves it by running the real ``eval.sh`` with a
recording stand-in for ``python`` and inspecting the argv of every launch:

* ``--served-model-name`` (the vLLM registration) and
* both ``--model`` sites (the ``--prepare-output`` call and the client loop).

No GPU, no vLLM, no network beyond a loopback stub that answers ``/v1/models``.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARED_EVAL = (
    REPO_ROOT / "task_profiles/_shared/references/math_5bench_eval/eval.sh"
)
PROFILES = (
    "math_5bench_32k_v1",
)

STUB = textwrap.dedent(
    """\
    #!{python}
    import http.server
    import json
    import os
    import sys

    argv = sys.argv[1:]
    with open(os.environ["PARITY_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\\n")
        handle.flush()
        os.fsync(handle.fileno())

    if "vllm.entrypoints.openai.api_server" in argv:
        served = argv[argv.index("--served-model-name") + 1]
        port = int(argv[argv.index("--port") + 1])

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(
                    {{"object": "list", "data": [{{"id": served}}]}}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()

    if argv[:1] == ["-"]:
        # A heredoc: either the GPU-count probe or the readiness poll.  The
        # probe needs torch, which this test deliberately does not require.
        script = sys.stdin.read()
        if "cuda.device_count" in script:
            print(8)
            sys.exit(0)
        import subprocess

        sys.exit(
            subprocess.run(
                ["{python}", "-"] + argv[1:], input=script, text=True
            ).returncode
        )

    sys.exit(0)
    """
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class MathServedAliasTest(unittest.TestCase):
    def _run_eval(self, profile: str, served: str | None) -> list[list[str]]:
        candidates = [
            REPO_ROOT / "task_profiles" / profile / "references/math_5bench_eval/eval.sh",
            SHARED_EVAL,
        ]
        source = next((path for path in candidates if path.is_file()), candidates[0])
        self.assertTrue(source.is_file(), source)
        work = Path(tempfile.mkdtemp(prefix="math-alias-"))
        self.addCleanup(shutil.rmtree, work, True)
        evaluator = work / "math_5bench_eval"
        evaluator.mkdir()
        shutil.copy2(source, evaluator / "eval.sh")
        shutil.copy2(
            REPO_ROOT / "task_profiles/math_5bench_32k_v1/protocols/qwen3_4b/protocol.json",
            evaluator / "protocol.json",
        )
        log = work / "argv.log"
        stub = work / "python"
        stub.write_text(
            STUB.format(python=sys.executable), encoding="utf-8"
        )
        stub.chmod(0o755)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "MODEL": str(work / "checkpoint"),
            "LABEL": "parity",
            "OUT": str(work / "out"),
            "WORKERS": "1",
            "BASE_PORT": str(_free_port()),
            "EVALUATOR_ROOT": str(evaluator),
            "PYTHON_BIN": str(stub),
            "PARITY_LOG": str(log),
        }
        if profile == "math_model_native_5bench_v1":
            # The model-native evaluator refuses to start without these.
            env["PROMPT_MODE"] = "granite"
            env["PROMPT_DATE"] = "2026-11-26"
        else:
            env["PROMPT_MODE"] = "chatml"
        if served is not None:
            env["SERVED"] = served
        subprocess.run(
            ["bash", str(evaluator / "eval.sh")],
            env=env,
            cwd=str(work),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
        self.assertTrue(log.is_file(), "evaluator never launched anything")
        return [
            json.loads(line)
            for line in log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _alias_tokens(self, calls: list[list[str]]) -> list[str]:
        """The alias at each of the three sites, in launch order.

        The vLLM launch also carries ``--model`` (the checkpoint path), so the
        server argv is read from ``--served-model-name`` only.
        """
        seen = []
        for argv in calls:
            if "vllm.entrypoints.openai.api_server" in argv:
                seen.append(argv[argv.index("--served-model-name") + 1])
            elif "--model" in argv:
                seen.append(argv[argv.index("--model") + 1])
        return seen

    def test_default_alias_is_the_historical_literal(self) -> None:
        for profile in PROFILES:
            with self.subTest(profile=profile):
                calls = self._run_eval(profile, served=None)
                tokens = self._alias_tokens(calls)
                # three sites: prepare-output, vLLM registration, client loop
                self.assertEqual(len(tokens), 3, calls)
                self.assertEqual(tokens, ["math-candidate"] * 3)

    def test_served_override_reaches_every_site(self) -> None:
        for profile in PROFILES:
            with self.subTest(profile=profile):
                calls = self._run_eval(profile, served="math-run42-abc123")
                tokens = self._alias_tokens(calls)
                self.assertEqual(len(tokens), 3, calls)
                self.assertEqual(tokens, ["math-run42-abc123"] * 3)

    def test_dispatch_layers_inject_the_alias(self) -> None:
        """The evaluator only exposes the knob; these are the callers that turn it."""
        joint = (
            REPO_ROOT
            / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2"
            / "references/joint_eval/run_domain_gpu.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('SERVED="math-${run_tag}-${model_tag}"', joint)
        for profile in PROFILES:
            template = (
                REPO_ROOT / "task_profiles" / profile / "task_config.template.json"
            ).read_text(encoding="utf-8")
            with self.subTest(profile=profile):
                self.assertIn("SERVED=math-__RUN_ID__", template)


if __name__ == "__main__":
    unittest.main()
