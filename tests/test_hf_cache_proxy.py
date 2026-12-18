import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


HARNESS = Path(__file__).resolve().parents[1]
PROXY = HARNESS / "lib" / "hf_cache_proxy.py"
SPEC = importlib.util.spec_from_file_location("hf_cache_proxy", PROXY)
HF_CACHE_PROXY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HF_CACHE_PROXY)


class QuietHandler(BaseHTTPRequestHandler):
    def log_message(self, _format, *_args):
        pass


class HfCacheProxyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.servers = []
        self.processes = []
        self.ready_files = []
        self.provenance_logs = []

    def tearDown(self):
        for process in self.processes:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
        self.assertTrue(
            all(not path.exists() for path in self.ready_files),
            "proxy readiness file survived proxy exit",
        )
        for server in self.servers:
            server.shutdown()
            server.server_close()
        self.tmp.cleanup()

    def start_server(self, handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    def start_proxy(
        self,
        upstream,
        fallback=None,
        stale_lock_seconds="300",
        hf_fallbacks=None,
    ):
        ready = self.root / f"ready-{len(self.processes)}.json"
        provenance = self.root / f"provenance-{len(self.processes)}.jsonl"
        self.ready_files.append(ready)
        self.provenance_logs.append(provenance)
        command = [
            sys.executable,
            str(PROXY),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--cache-dir",
            str(self.root / "cache"),
            "--upstream",
            upstream,
            "--download-attempts",
            "2",
            "--retry-base-seconds",
            "0",
            "--stale-lock-seconds",
            stale_lock_seconds,
            "--ready-file",
            str(ready),
            "--provenance-log",
            str(provenance),
        ]
        for hf_fallback in hf_fallbacks or []:
            command.extend(["--upstream", hf_fallback])
        if fallback:
            command.extend(["--dataset-fallback", fallback])
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.processes.append(process)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not ready.is_file():
            if process.poll() is not None:
                self.fail(f"proxy exited early: {process.stderr.read()}")
            time.sleep(0.02)
        self.assertTrue(ready.is_file())
        return json.loads(ready.read_text(encoding="utf-8"))["endpoint"]

    def test_dataset_fallback_reclaims_stale_lock_and_then_hits_cache(self):
        class Primary(QuietHandler):
            def do_GET(self):
                self.send_error(503)

        requests = []

        class Fallback(QuietHandler):
            def do_GET(self):
                requests.append(self.path)
                payload = b"cached dataset payload\n"
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        primary = self.start_server(Primary)
        fallback_server = ThreadingHTTPServer(("127.0.0.1", 0), Fallback)
        threading.Thread(target=fallback_server.serve_forever, daemon=True).start()
        self.servers.append(fallback_server)
        fallback = f"http://127.0.0.1:{fallback_server.server_port}/api/v1/datasets"

        path = "/datasets/open-r1/OpenR1-Math-220k/resolve/main/data/train.parquet"
        resolved = HF_CACHE_PROXY.split_resolve_path(path)
        key = hashlib.sha256(
            HF_CACHE_PROXY.resolved_cache_identity(resolved).encode()
        ).hexdigest()
        stale_lock = self.root / "cache" / "http" / "locks" / key
        stale_lock.mkdir(parents=True)
        old = time.time() - 60
        os.utime(stale_lock, (old, old))

        proxy = self.start_proxy(primary, fallback, stale_lock_seconds="1")
        with urllib.request.urlopen(proxy + path, timeout=3) as response:
            self.assertEqual(response.read(), b"cached dataset payload\n")
            self.assertEqual(response.headers["X-Cache-Proxy"], "posttrain-environment")

        self.assertEqual(len(requests), 1)
        self.assertIn("/api/v1/datasets/open-r1/OpenR1-Math-220k/repo?", requests[0])
        self.assertIn("FilePath=data%2Ftrain.parquet", requests[0])
        self.assertIn("Revision=master", requests[0])

        fallback_server.shutdown()
        with urllib.request.urlopen(proxy + path, timeout=3) as response:
            self.assertEqual(response.read(), b"cached dataset payload\n")
        self.assertEqual(len(requests), 1)
        self.assertFalse(stale_lock.exists())

    def test_missing_modelscope_dataset_falls_back_to_huggingface_file(self):
        primary_requests = []
        fallback_requests = []

        class Primary(QuietHandler):
            def do_GET(self):
                primary_requests.append(self.path)
                payload = b"huggingface dataset payload\n"
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        class Fallback(QuietHandler):
            def do_GET(self):
                fallback_requests.append(self.path)
                self.send_error(404)

        primary = self.start_server(Primary)
        fallback = self.start_server(Fallback) + "/api/v1/datasets"
        proxy = self.start_proxy(primary, fallback)
        path = "/datasets/nvidia/OpenCodeReasoning/resolve/main/split_0/train.parquet"

        with urllib.request.urlopen(proxy + path, timeout=3) as response:
            self.assertEqual(response.read(), b"huggingface dataset payload\n")

        self.assertEqual(primary_requests, [path])
        self.assertEqual(len(fallback_requests), 2)
        self.assertIn("/nvidia/OpenCodeReasoning/repo?", fallback_requests[0])
        self.assertEqual(
            fallback_requests[1],
            "/api/v1/datasets/nvidia/OpenCodeReasoning",
        )

    def test_socks5_connector_uses_remote_dns_hostname(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        observed = []

        def serve():
            connection, _ = listener.accept()
            with connection:
                self.assertEqual(connection.recv(3), b"\x05\x01\x00")
                connection.sendall(b"\x05\x00")
                prefix = connection.recv(5)
                self.assertEqual(prefix[:4], b"\x05\x01\x00\x03")
                host = connection.recv(prefix[4]).decode("ascii")
                port = int.from_bytes(connection.recv(2), "big")
                observed.append((host, port))
                connection.sendall(
                    b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x00"
                )

        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        connection = HF_CACHE_PROXY.socks5_connect(
            ("127.0.0.1", listener.getsockname()[1]),
            "huggingface.co",
            443,
            1,
        )
        connection.close()
        worker.join(timeout=2)
        listener.close()
        self.assertEqual(observed, [("huggingface.co", 443)])

    def test_transient_upstream_failure_is_retried(self):
        attempts = []

        class Primary(QuietHandler):
            def do_GET(self):
                attempts.append(self.path)
                if len(attempts) == 1:
                    self.send_error(503)
                    return
                payload = b"primary payload"
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        primary = self.start_server(Primary)
        proxy = self.start_proxy(primary)
        path = "/datasets/example/repo/resolve/main/data.jsonl"
        with urllib.request.urlopen(proxy + path, timeout=3) as response:
            self.assertEqual(response.read(), b"primary payload")
        self.assertEqual(len(attempts), 2)

    def test_huggingface_file_falls_back_and_cache_identity_ignores_upstream(self):
        mirror_requests = []
        official_requests = []

        class Mirror(QuietHandler):
            def do_GET(self):
                mirror_requests.append(self.path)
                self.send_error(503)

        class Official(QuietHandler):
            def do_GET(self):
                official_requests.append(self.path)
                payload = b"official payload"
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        mirror = self.start_server(Mirror)
        official = self.start_server(Official)
        path = "/datasets/nvidia/OpenCodeReasoning/resolve/revision/data/train.parquet"

        proxy = self.start_proxy(mirror, hf_fallbacks=[official])
        with urllib.request.urlopen(proxy + path, timeout=3) as response:
            self.assertEqual(response.read(), b"official payload")
        self.assertEqual(len(mirror_requests), 2)
        self.assertEqual(official_requests, [path])
        events = [
            json.loads(line)
            for line in self.provenance_logs[-1].read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(
            any(
                item["status"] == "failed"
                and item["classification"] == "infra_unavailable"
                for item in events
            )
        )
        success = next(item for item in events if item["status"] == "success")
        self.assertEqual(
            success["sha256"], hashlib.sha256(b"official payload").hexdigest()
        )

        reversed_proxy = self.start_proxy(official, hf_fallbacks=[mirror])
        with urllib.request.urlopen(reversed_proxy + path, timeout=3) as response:
            self.assertEqual(response.read(), b"official payload")
        self.assertEqual(official_requests, [path])
        self.assertEqual(len(mirror_requests), 2)

    def test_interrupted_file_download_resumes_with_range(self):
        payload = b"0123456789" * 4096
        split = len(payload) // 2
        ranges = []
        case = self

        class Resumable(QuietHandler):
            def do_GET(self):
                ranges.append(self.headers.get("Range"))
                if len(ranges) == 1:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload[:split])
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                case.assertEqual(self.headers.get("Range"), f"bytes={split}-")
                self.send_response(206)
                self.send_header("Content-Length", str(len(payload) - split))
                self.send_header(
                    "Content-Range", f"bytes {split}-{len(payload) - 1}/{len(payload)}"
                )
                self.end_headers()
                self.wfile.write(payload[split:])

        upstream = self.start_server(Resumable)
        proxy = self.start_proxy(upstream)
        path = "/datasets/org/repo/resolve/rev/data/train.parquet"
        with urllib.request.urlopen(proxy + path, timeout=5) as response:
            self.assertEqual(response.read(), payload)
        self.assertEqual(ranges, [None, f"bytes={split}-"])

    def test_client_disconnect_does_not_turn_completed_headers_into_502(self):
        class Response:
            status = 200
            headers = {"Content-Length": "1000"}

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        handler = object.__new__(HF_CACHE_PROXY.ProxyHandler)
        handler.path = "/api/datasets/org/repo/tree/main?recursive=true"
        handler.command = "GET"
        handler.headers = {}
        handler.rfile = mock.Mock()
        handler.wfile = mock.Mock()
        handler.server = SimpleNamespace(
            upstreams=["https://hf-mirror.com"],
            socks5_proxy=None,
            download_attempts=2,
            retry_base_seconds=0,
            record_source_event=lambda **_kwargs: None,
        )
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()

        with mock.patch.object(HF_CACHE_PROXY, "trusted_urlopen", return_value=Response()), mock.patch.object(
            HF_CACHE_PROXY.shutil,
            "copyfileobj",
            side_effect=ConnectionResetError("client stopped after sampling"),
        ):
            handler.forward_request(send_body=True)

        self.assertEqual(handler.send_response.call_args_list, [mock.call(200)])

    def test_dataset_info_and_search_follow_trusted_308_redirect(self):
        fallback_requests = []

        class Official(QuietHandler):
            def do_GET(self):
                if self.path.startswith("/api/datasets/org/repo"):
                    payload = json.dumps(
                        {
                            "id": "org/repo",
                            "sha": "abc123",
                            "private": False,
                            "gated": False,
                            "siblings": [{"rfilename": "README.md"}],
                        }
                    ).encode()
                elif self.path.startswith("/api/datasets?search=repo"):
                    payload = json.dumps([{"id": "org/repo"}]).encode()
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        official = self.start_server(Official)

        class Mirror(QuietHandler):
            def do_GET(self):
                self.send_response(308)
                self.send_header("Location", official + self.path)
                self.end_headers()

        class Fallback(QuietHandler):
            def do_GET(self):
                fallback_requests.append(self.path)
                self.send_error(500)

        mirror = self.start_server(Mirror)
        fallback = self.start_server(Fallback) + "/api/v1/datasets"
        proxy = self.start_proxy(mirror, fallback)

        with urllib.request.urlopen(
            proxy + "/api/datasets/org/repo?blobs=true", timeout=3
        ) as response:
            payload = json.load(response)
            self.assertEqual(
                response.headers["X-Cache-Proxy"],
                "posttrain-environment-forward",
            )
        self.assertEqual(payload["id"], "org/repo")

        with urllib.request.urlopen(
            proxy + "/api/datasets?search=repo&limit=10", timeout=3
        ) as response:
            self.assertEqual(json.load(response), [{"id": "org/repo"}])
        self.assertEqual(fallback_requests, [])

    def test_untrusted_redirect_is_rejected_without_contacting_target(self):
        class Mirror(QuietHandler):
            def do_GET(self):
                self.send_response(308)
                self.send_header("Location", "http://example.invalid/steal")
                self.end_headers()

        proxy = self.start_proxy(self.start_server(Mirror))
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(
                proxy + "/api/datasets/org/repo?blobs=true", timeout=3
            )
        self.assertEqual(raised.exception.code, 502)
        self.assertIn(
            "RedirectRejected",
            raised.exception.read().decode("utf-8", errors="replace"),
        )

    def test_dataset_metadata_and_tree_fall_back_to_second_hf_upstream(self):
        mirror_requests = []
        official_requests = []

        class Mirror(QuietHandler):
            def do_GET(self):
                mirror_requests.append(self.path)
                self.send_error(503)

        class Official(QuietHandler):
            def do_GET(self):
                official_requests.append(self.path)
                if self.path.startswith("/api/datasets/org/repo/tree/main"):
                    value = [{"type": "file", "path": "data.jsonl", "size": 10}]
                elif self.path.startswith("/api/datasets/org/repo"):
                    value = {"id": "org/repo", "sha": "abc123"}
                else:
                    self.send_error(404)
                    return
                payload = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        mirror = self.start_server(Mirror)
        official = self.start_server(Official)
        proxy = self.start_proxy(mirror, hf_fallbacks=[official])

        with urllib.request.urlopen(
            proxy + "/api/datasets/org/repo?blobs=true", timeout=3
        ) as response:
            self.assertEqual(json.load(response)["sha"], "abc123")
            self.assertEqual(response.headers["X-HF-Upstream"], official)

        with urllib.request.urlopen(
            proxy + "/api/datasets/org/repo/tree/main?recursive=true", timeout=3
        ) as response:
            self.assertEqual(json.load(response)[0]["path"], "data.jsonl")
            self.assertEqual(response.headers["X-HF-Upstream"], official)

        self.assertEqual(len(mirror_requests), 4)
        self.assertEqual(len(official_requests), 2)

    def test_missing_file_in_existing_modelscope_dataset_returns_404_without_primary_retry(self):
        primary_requests = []

        class Primary(QuietHandler):
            def do_GET(self):
                primary_requests.append(self.path)
                self.send_error(503)

        class Fallback(QuietHandler):
            def do_GET(self):
                if self.path == "/api/v1/datasets/org/repo":
                    payload = json.dumps(
                        {"Code": 200, "Message": "success", "Data": {"Namespace": "org", "Name": "repo"}}
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_error(404)

        primary = self.start_server(Primary)
        fallback_server = ThreadingHTTPServer(("127.0.0.1", 0), Fallback)
        threading.Thread(target=fallback_server.serve_forever, daemon=True).start()
        self.servers.append(fallback_server)
        fallback = f"http://127.0.0.1:{fallback_server.server_port}/api/v1/datasets"
        proxy = self.start_proxy(primary, fallback)

        request = urllib.request.Request(
            proxy + "/datasets/org/repo/resolve/main/missing.py",
            method="HEAD",
        )
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=3)
        self.assertEqual(raised.exception.code, 404)
        self.assertEqual(primary_requests, [])


if __name__ == "__main__":
    unittest.main()
