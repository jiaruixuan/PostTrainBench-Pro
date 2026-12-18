from __future__ import annotations

import base64
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODEX_LOGIN = REPO / "lib" / "codex_login.py"
COMMON_SH = REPO / "lib" / "common.sh"

sys.path.insert(0, str(REPO / "lib"))
import codex_login  # noqa: E402


def make_jwt(exp_offset_seconds: float, sub: str = "acct_test") -> str:
    header = base64.urlsafe_b64encode(
        json.dumps({"alg": "RS256", "typ": "JWT"}).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    payload = base64.urlsafe_b64encode(
        json.dumps({"sub": sub, "exp": int(time.time() + exp_offset_seconds)}).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    return f"{header}.{payload}.signature"


def make_oauth_login(
    exp_offset_seconds: float,
    refresh_token: str = "rt_initial",
    account_id: str = "acct_12345",
    last_refresh: str = "2025-01-01T00:00:00Z",
) -> dict:
    return {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "last_refresh": last_refresh,
        "tokens": {
            "id_token": "id_initial",
            "access_token": make_jwt(exp_offset_seconds, sub=account_id),
            "refresh_token": refresh_token,
            "account_id": account_id,
        },
    }


class _MockOAuthServer:
    """Single-use refresh-token OAuth server matching OpenAI token rotation."""

    def __init__(self, new_exp_offset: float = 10 * 24 * 3600, delay_sec: float = 0.0):
        self.new_exp_offset = new_exp_offset
        self.delay_sec = delay_sec
        self.lock = threading.Lock()
        self.used_tokens: set[str] = set()
        self.request_count = 0
        self.issued_access_token = make_jwt(new_exp_offset, sub="acct_12345")
        self.issued_refresh_token = "rt_rotated_1"
        self.issued_id_token = "id_rotated_1"
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                rt = body.get("refresh_token", "")
                if parent.delay_sec:
                    time.sleep(parent.delay_sec)
                with parent.lock:
                    parent.request_count += 1
                    if rt in parent.used_tokens:
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(
                            json.dumps({"error": "refresh_token_reused"}).encode("utf-8")
                        )
                        return
                    parent.used_tokens.add(rt)
                    resp = {
                        "access_token": parent.issued_access_token,
                        "refresh_token": parent.issued_refresh_token,
                        "id_token": parent.issued_id_token,
                    }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}/oauth/token"

    def __enter__(self) -> _MockOAuthServer:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()


class CodexLoginUnitTest(unittest.TestCase):
    def test_prepare_strips_refresh_token_without_hitting_endpoint_when_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            login_path = root / "auth.json"
            out_path = root / "staged" / "auth.json"
            original = make_oauth_login(exp_offset_seconds=72 * 3600)
            original_text = json.dumps(original, indent=2) + "\n"
            login_path.write_text(original_text, encoding="utf-8")

            with _MockOAuthServer() as srv:
                env = {**os.environ, codex_login.TOKEN_URL_ENV: srv.url}
                proc = subprocess.run(
                    [sys.executable, "-I", str(CODEX_LOGIN), "prepare", str(login_path), str(out_path), "48"],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=True,
                )
                self.assertEqual(srv.request_count, 0)
                self.assertIn("access token valid for", proc.stdout)

            # Host file untouched
            self.assertEqual(login_path.read_text(encoding="utf-8"), original_text)

            # Staged file has 0600 perms, placeholder refresh token, fresh last_refresh
            self.assertEqual(out_path.stat().st_mode & 0o777, 0o600)
            staged = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(staged["tokens"]["access_token"], original["tokens"]["access_token"])
            self.assertEqual(staged["tokens"]["refresh_token"], codex_login.NO_REFRESH_TOKEN)
            self.assertNotEqual(staged["last_refresh"], original["last_refresh"])

    def test_concurrent_prepare_refreshes_once_in_place_preserving_inode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            login_path = root / "auth.json"
            login_path.write_text(
                json.dumps(make_oauth_login(exp_offset_seconds=2 * 3600), indent=2) + "\n",
                encoding="utf-8",
            )
            login_path.chmod(0o600)
            original_ino = login_path.stat().st_ino

            with _MockOAuthServer(delay_sec=0.15) as srv:
                env = {**os.environ, codex_login.TOKEN_URL_ENV: srv.url}
                outputs = [root / f"run_{i}" / "auth.json" for i in range(6)]
                procs = [
                    subprocess.Popen(
                        [sys.executable, "-I", str(CODEX_LOGIN), "prepare", str(login_path), str(out), "48"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=env,
                    )
                    for out in outputs
                ]
                results = [(p.communicate(timeout=30), p.returncode) for p in procs]
                for (stdout, stderr), rc in results:
                    self.assertEqual(rc, 0, f"prepare failed: stdout={stdout!r} stderr={stderr!r}")

                # Strictly one refresh across all 6 racing workers
                self.assertEqual(srv.request_count, 1)

                # Host login updated in place (same inode) with rotated refresh token
                self.assertEqual(login_path.stat().st_ino, original_ino)
                host_data = json.loads(login_path.read_text(encoding="utf-8"))
                self.assertEqual(host_data["tokens"]["access_token"], srv.issued_access_token)
                self.assertEqual(host_data["tokens"]["refresh_token"], srv.issued_refresh_token)
                self.assertEqual(host_data["tokens"]["id_token"], srv.issued_id_token)
                self.assertFalse(login_path.with_name("auth.json.refreshed").exists())
                self.assertFalse((root / codex_login.LOCK_NAME).exists())

                # Every run got the new access token and NO real refresh token
                for out in outputs:
                    staged = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual(staged["tokens"]["access_token"], srv.issued_access_token)
                    self.assertEqual(staged["tokens"]["refresh_token"], codex_login.NO_REFRESH_TOKEN)
                    self.assertEqual(out.stat().st_mode & 0o777, 0o600)

    def test_stale_lock_is_reaped_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            login_path = root / "auth.json"
            out_path = root / "out" / "auth.json"
            login_path.write_text(
                json.dumps(make_oauth_login(exp_offset_seconds=1800), indent=2) + "\n",
                encoding="utf-8",
            )
            lock_path = root / codex_login.LOCK_NAME
            lock_path.write_text("", encoding="utf-8")
            old = time.time() - (codex_login.LOCK_STALE_SECONDS + 60)
            os.utime(lock_path, (old, old))

            with _MockOAuthServer() as srv:
                env = {**os.environ, codex_login.TOKEN_URL_ENV: srv.url}
                subprocess.run(
                    [sys.executable, "-I", str(CODEX_LOGIN), "prepare", str(login_path), str(out_path), "48"],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=True,
                )
                self.assertEqual(srv.request_count, 1)
                self.assertFalse(lock_path.exists())

    def test_orphan_refreshed_spare_blocks_until_recovered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            login_path = root / "auth.json"
            spare_path = root / "auth.json.refreshed"
            out_path = root / "out" / "auth.json"
            login_path.write_text(
                json.dumps(make_oauth_login(exp_offset_seconds=1800), indent=2) + "\n",
                encoding="utf-8",
            )
            spare_path.write_text(
                json.dumps(
                    make_oauth_login(exp_offset_seconds=200 * 3600, refresh_token="rt_recovered"),
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            with _MockOAuthServer() as srv:
                env = {**os.environ, codex_login.TOKEN_URL_ENV: srv.url}
                proc = subprocess.run(
                    [sys.executable, "-I", str(CODEX_LOGIN), "prepare", str(login_path), str(out_path), "48"],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("auth.json.refreshed", proc.stderr)
                self.assertEqual(srv.request_count, 0)

    def test_stage_supports_non_oauth_api_key_auth_and_rejects_broken_oauth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            api_auth = root / "api_auth.json"
            api_auth.write_text('{"OPENAI_API_KEY": "sk-test"}\n', encoding="utf-8")
            out_api = root / "staged" / "auth.json"

            proc = subprocess.run(
                [sys.executable, "-I", str(CODEX_LOGIN), "stage", str(api_auth), str(out_api), "48"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("non-oauth auth copy", proc.stdout)
            self.assertEqual(out_api.read_text(encoding="utf-8"), '{"OPENAI_API_KEY": "sk-test"}\n')
            self.assertEqual(out_api.stat().st_mode & 0o777, 0o600)

            broken = root / "broken.json"
            broken.write_text('{"auth_mode": "chatgpt", "tokens": {"refresh_token": "only"}}\n', encoding="utf-8")
            proc_bad = subprocess.run(
                [sys.executable, "-I", str(CODEX_LOGIN), "stage", str(broken), str(root / "bad.json"), "48"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertIn("incomplete ChatGPT OAuth login", proc_bad.stderr)

    def test_symlink_defense_on_output_and_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            login_path = root / "auth.json"
            login_path.write_text(
                json.dumps(make_oauth_login(exp_offset_seconds=72 * 3600), indent=2) + "\n",
                encoding="utf-8",
            )
            real_dir = root / "real_dir"
            real_dir.mkdir()
            link_dir = root / "link_dir"
            link_dir.symlink_to(real_dir)

            proc = subprocess.run(
                [sys.executable, "-I", str(CODEX_LOGIN), "prepare", str(login_path), str(link_dir / "auth.json"), "48"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("symlink", proc.stderr.lower())

            # Target file symlink is atomically replaced, never followed
            victim = root / "victim.txt"
            victim.write_text("DO_NOT_TOUCH", encoding="utf-8")
            out_link = real_dir / "auth.json"
            out_link.symlink_to(victim)
            subprocess.run(
                [sys.executable, "-I", str(CODEX_LOGIN), "prepare", str(login_path), str(out_link), "48"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertFalse(out_link.is_symlink())
            self.assertEqual(victim.read_text(encoding="utf-8"), "DO_NOT_TOUCH")


class CodexContainerIntegrationTest(unittest.TestCase):
    def test_container_codex_args_stages_token_only_copy_and_resume_updates_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run1"
            run_dir.mkdir()
            vendor = root / "vendor"
            (vendor / "bin").mkdir(parents=True)
            codex_bin = vendor / "bin" / "codex"
            codex_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            codex_bin.chmod(0o755)

            host_codex = root / "host_codex"
            host_codex.mkdir()
            host_auth = host_codex / "auth.json"
            host_auth.write_text(
                json.dumps(make_oauth_login(exp_offset_seconds=72 * 3600, refresh_token="rt_secret_host"), indent=2) + "\n",
                encoding="utf-8",
            )

            script = f"""
set -euo pipefail
ENVIRONMENT_DIR={REPO!s}
source {COMMON_SH!s}
ENABLE_CODEX_BIND=1
CODEX_VENDOR_PATH={vendor!s}
CODEX_AUTH_PATH={host_auth!s}
CODEX_AUTH_MIN_VALID_HOURS=48
CONTAINER_CODEX_VENDOR_PATH=/opt/codex
CONTAINER_CODEX_AUTH_ROOT=/opt/codex-auth
container_codex_args {run_dir!s}
"""
            res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
            lines = res.stdout.splitlines()
            expected_staged = run_dir / "host_control" / "codex_auth" / "auth.json"
            self.assertIn(f"{expected_staged}:/opt/codex-auth/auth.json:ro", lines)
            self.assertFalse(any(str(host_auth) in line for line in lines))
            staged_data = json.loads(expected_staged.read_text(encoding="utf-8"))
            self.assertEqual(staged_data["tokens"]["refresh_token"], codex_login.NO_REFRESH_TOKEN)
            self.assertNotIn("rt_secret_host", expected_staged.read_text(encoding="utf-8"))

            # Verify container_agent_env_prefix installs token-only copy and overwrites stale cache on resume
            cache_dir = run_dir / "cache" / "codex_home"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_auth = cache_dir / "auth.json"
            cache_auth.write_text(
                json.dumps(make_oauth_login(exp_offset_seconds=-3600, refresh_token=codex_login.NO_REFRESH_TOKEN)) + "\n",
                encoding="utf-8",
            )
            env_script = f"""
set -euo pipefail
ENVIRONMENT_DIR={REPO!s}
source {COMMON_SH!s}
RUN_ID=run1
CONTAINER_CODEX_HOME={cache_dir!s}
CONTAINER_CODEX_AUTH_ROOT={expected_staged.parent!s}
CODEX_AUTH_PATH={host_auth!s}
CONTAINER_CODEX_VENDOR_PATH=/opt/codex
CONTAINER_HARNESS_RPC_ROOT=/run/rpc
CONTAINER_HARNESS_BIN=/opt/posttrain/bin
CONTAINER_CONDA_ROOT_PATH=/opt/conda
CONTAINER_CUDA_TOOLKIT_PATH=/opt/cuda
CONTAINER_VERL_CONDA_ENV_PATH=/opt/verl
CONTAINER_BASE_CONDA_ENV_PATH=/opt/base
CONTAINER_VERL_SRC_PATH=/opt/verl-src
CONTAINER_LLAMA_FACTORY_SRC_PATH=/opt/llama-src
HF_HUB_ETAG_TIMEOUT=10
HF_HUB_DOWNLOAD_TIMEOUT=10
TORCH_CUDA_ARCH_LIST=9.0
ENABLE_CODEX_BIND=1
AGENT_HF_ENDPOINT=
eval "$(container_agent_env_prefix codex)"
"""
            subprocess.run(["bash", "-c", env_script], check=True)
            updated_cache = json.loads(cache_auth.read_text(encoding="utf-8"))
            self.assertEqual(updated_cache["tokens"]["access_token"], staged_data["tokens"]["access_token"])
            self.assertEqual(updated_cache["tokens"]["refresh_token"], codex_login.NO_REFRESH_TOKEN)


if __name__ == "__main__":
    unittest.main()
