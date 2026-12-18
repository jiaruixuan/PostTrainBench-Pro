#!/usr/bin/env python3
import argparse
import email.utils
import hashlib
import http.client
import json
import mimetypes
import os
import re
import shutil
import signal
import socket
import ssl
import struct
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}

CLIENT_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionAbortedError,
    ConnectionResetError,
)

RETRYABLE_HTTP_STATUSES = {408, 425, 429, 500, 502, 503, 504}


class DatasetFileNotFound(FileNotFoundError):
    pass


class RedirectRejected(RuntimeError):
    pass


class AllSourcesFailed(RuntimeError):
    def __init__(self, failures: list[tuple[str, Exception]]):
        self.failures = tuple(failures)
        details = "; ".join(
            f"{source_kind}: {type(exc).__name__}: {exc}"
            for source_kind, exc in self.failures
        )
        super().__init__("all configured sources failed; " + details)


def _host_matches(host: str, suffix: str) -> bool:
    return host == suffix or host.endswith(f".{suffix}")


def _loopback_host(host: str) -> bool:
    return host in {"127.0.0.1", "::1", "localhost"}


def redirect_is_trusted(source_url: str, target_url: str) -> bool:
    source = urllib.parse.urlsplit(source_url)
    target = urllib.parse.urlsplit(target_url)
    source_host = (source.hostname or "").lower()
    target_host = (target.hostname or "").lower()
    if not source_host or not target_host or target.username or target.password:
        return False
    if target.scheme != "https":
        if not (
            source.scheme == "http"
            and target.scheme == "http"
            and _loopback_host(source_host)
            and source_host == target_host
        ):
            return False

    hf_domains = ("huggingface.co", "hf.co", "hf-mirror.com")
    if any(_host_matches(source_host, domain) for domain in hf_domains):
        return any(
            _host_matches(target_host, domain) for domain in hf_domains
        )
    if _host_matches(source_host, "modelscope.cn"):
        return _host_matches(target_host, "modelscope.cn") or _host_matches(
            target_host, "aliyuncs.com"
        )
    return source_host == target_host


class TrustedRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_repeats = 2
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        absolute = urllib.parse.urljoin(req.full_url, newurl)
        if not redirect_is_trusted(req.full_url, absolute):
            raise RedirectRejected(
                f"rejected untrusted redirect {code}: "
                f"{req.full_url} -> {absolute}"
            )
        if code in {307, 308}:
            forwarded_headers = {
                name: value
                for name, value in req.headers.items()
                if name.lower() != "host"
            }
            return urllib.request.Request(
                absolute,
                data=req.data,
                headers=forwarded_headers,
                origin_req_host=req.origin_req_host,
                unverifiable=True,
                method=req.get_method(),
            )
        return super().redirect_request(req, fp, code, msg, headers, absolute)

    http_error_307 = urllib.request.HTTPRedirectHandler.http_error_302
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302


def parse_socks5_proxy(value: str) -> tuple[str, int]:
    host, separator, port_text = value.rpartition(":")
    if not separator or not host or not port_text.isdigit():
        raise ValueError("SOCKS5 proxy must have the form HOST:PORT")
    port = int(port_text)
    if port < 1 or port > 65535:
        raise ValueError("SOCKS5 proxy port is out of range")
    return host, port


def _recv_exact(connection: socket.socket, length: int) -> bytes:
    value = bytearray()
    while len(value) < length:
        chunk = connection.recv(length - len(value))
        if not chunk:
            raise ConnectionError("SOCKS5 proxy closed the connection")
        value.extend(chunk)
    return bytes(value)


def socks5_connect(
    proxy: tuple[str, int],
    target_host: str,
    target_port: int,
    timeout: float | None,
) -> socket.socket:
    connection = socket.create_connection(proxy, timeout=timeout)
    try:
        connection.sendall(b"\x05\x01\x00")
        if _recv_exact(connection, 2) != b"\x05\x00":
            raise ConnectionError("SOCKS5 proxy rejected no-authentication mode")
        encoded_host = target_host.encode("idna")
        if len(encoded_host) > 255:
            raise ValueError("SOCKS5 target hostname is too long")
        connection.sendall(
            b"\x05\x01\x00\x03"
            + bytes([len(encoded_host)])
            + encoded_host
            + struct.pack("!H", target_port)
        )
        version, status, _, address_type = _recv_exact(connection, 4)
        if version != 5 or status != 0:
            raise ConnectionError(
                f"SOCKS5 proxy connect failed with status {status}"
            )
        if address_type == 1:
            _recv_exact(connection, 4)
        elif address_type == 3:
            _recv_exact(connection, _recv_exact(connection, 1)[0])
        elif address_type == 4:
            _recv_exact(connection, 16)
        else:
            raise ConnectionError(
                f"SOCKS5 proxy returned unknown address type {address_type}"
            )
        _recv_exact(connection, 2)
        return connection
    except Exception:
        connection.close()
        raise


class Socks5HTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, *, socks5_proxy, **kwargs):
        self._socks5_proxy = socks5_proxy
        super().__init__(host, **kwargs)

    def connect(self) -> None:
        connection = socks5_connect(
            self._socks5_proxy,
            self.host,
            self.port,
            self.timeout,
        )
        self.sock = self._context.wrap_socket(
            connection,
            server_hostname=self.host,
        )


class Socks5HTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, socks5_proxy: tuple[str, int]):
        super().__init__()
        self._socks5_proxy = socks5_proxy

    def https_open(self, request):
        def connection(host, **kwargs):
            return Socks5HTTPSConnection(
                host,
                socks5_proxy=self._socks5_proxy,
                **kwargs,
            )

        return self.do_open(
            connection,
            request,
            context=self._context,
            check_hostname=self._check_hostname,
        )


def trusted_urlopen(
    request: urllib.request.Request,
    *,
    timeout: float,
    socks5_proxy: tuple[str, int] | None = None,
):
    handlers = [TrustedRedirectHandler()]
    if socks5_proxy is not None:
        handlers.extend(
            [urllib.request.ProxyHandler({}), Socks5HTTPSHandler(socks5_proxy)]
        )
    opener = urllib.request.build_opener(*handlers)
    return opener.open(request, timeout=timeout)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal Hugging Face cache proxy for posttrain-environment.")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--upstream", action="append", required=True, dest="upstreams")
    parser.add_argument("--dataset-fallback")
    parser.add_argument("--socks5-proxy")
    parser.add_argument("--download-attempts", type=int, default=3)
    parser.add_argument("--retry-base-seconds", type=float, default=1.0)
    parser.add_argument("--stale-lock-seconds", type=float, default=300.0)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--ready-file")
    parser.add_argument("--provenance-log")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}", file=sys.stderr, flush=True)


def clean_upstream(upstream: str) -> str:
    return upstream.rstrip("/")


def split_resolve_path(path: str) -> dict | None:
    decoded = urllib.parse.unquote(path)
    parts = [part for part in decoded.split("/") if part]
    if "resolve" not in parts:
        return None

    idx = parts.index("resolve")
    if idx < 1 or idx + 2 >= len(parts):
        return None

    repo_type = None
    repo_parts = parts[:idx]
    if repo_parts and repo_parts[0] in {"datasets", "spaces"}:
        repo_type = "dataset" if repo_parts[0] == "datasets" else "space"
        repo_parts = repo_parts[1:]
    if not repo_parts:
        return None

    return {
        "repo_type": repo_type,
        "repo_id": "/".join(repo_parts),
        "revision": parts[idx + 1],
        "filename": "/".join(parts[idx + 2:]),
    }


def split_dataset_info_path(path: str) -> dict | None:
    decoded = urllib.parse.unquote(path)
    match = re.fullmatch(
        r"/api/datasets/([^/]+)/([^/]+)(?:/revision/([^/]+))?/?",
        decoded,
    )
    if not match:
        return None
    namespace, name, revision = match.groups()
    return {
        "repo_id": f"{namespace}/{name}",
        "revision": revision or "main",
    }


def split_dataset_tree_path(path: str) -> dict | None:
    decoded = urllib.parse.unquote(path)
    match = re.fullmatch(
        r"/api/datasets/([^/]+)/([^/]+)/tree/([^/]+)(?:/(.*))?/?",
        decoded,
    )
    if not match:
        return None
    namespace, name, revision, path_in_repo = match.groups()
    return {
        "repo_id": f"{namespace}/{name}",
        "revision": revision,
        "path": (path_in_repo or "").strip("/"),
    }


def weak_file_etag(path: str) -> str:
    stat = os.stat(path)
    payload = f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cache_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolved_cache_identity(resolved: dict) -> str:
    """Return an upstream-independent identity for a resolved Hub file."""
    return "hf-resolve:" + json.dumps(
        {
            "repo_type": resolved.get("repo_type"),
            "repo_id": resolved["repo_id"],
            "revision": resolved["revision"],
            "filename": resolved["filename"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def threading_id() -> int:
    return threading.get_ident()


def process_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def content_type(path: str) -> str:
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "application/octet-stream"


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match:
        return None
    start_s, end_s = match.groups()
    if not start_s and not end_s:
        return None
    if start_s:
        start = int(start_s)
        end = int(end_s) if end_s else size - 1
    else:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        start = max(size - suffix, 0)
        end = size - 1
    if start < 0 or end < start or start >= size:
        return None
    return start, min(end, size - 1)


class ProxyHandler(BaseHTTPRequestHandler):
    server_version = "NativeHarnessHFCacheProxy/0.1"

    def log_message(self, fmt: str, *args) -> None:
        log(f"{self.client_address[0]} {self.command} {self.path} - {fmt % args}")

    @property
    def proxy_server(self):
        return self.server  # type: ignore[return-value]

    def record_source_event(self, **values) -> None:
        self.proxy_server.record_source_event(path=self.path, **values)

    def do_HEAD(self) -> None:
        self.handle_request(send_body=False)

    def do_GET(self) -> None:
        self.handle_request(send_body=True)

    def do_POST(self) -> None:
        self.forward_request(send_body=True)

    def handle_request(self, send_body: bool) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        resolved = split_resolve_path(parsed.path)
        if resolved is None:
            self.forward_request(send_body=send_body)
            return
        try:
            self.serve_hf_file(resolved, send_body=send_body)
        except DatasetFileNotFound as exc:
            self.send_error(HTTPStatus.NOT_FOUND, str(exc))
        except CLIENT_DISCONNECT_ERRORS as exc:
            log(f"client disconnected during cached file response for {self.path}: {exc}")
        except Exception as exc:
            log(f"resolve failed for {self.path}: {exc}\n{traceback.format_exc()}")
            self.send_error(HTTPStatus.BAD_GATEWAY, f"HF cache proxy resolve failed: {exc}")

    def serve_hf_file(self, resolved: dict, send_body: bool) -> None:
        upstream_urls = [upstream + self.path for upstream in self.proxy_server.upstreams]
        path, meta = self.ensure_url_cached(
            upstream_urls,
            resolved,
            cache_identity=resolved_cache_identity(resolved),
        )
        stat = os.stat(path)
        size = stat.st_size
        file_etag = meta.get("etag") or weak_file_etag(path)
        range_header = self.headers.get("Range")
        byte_range = parse_range(range_header, size) if range_header else None

        if range_header and byte_range is None:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return

        if byte_range:
            start, end = byte_range
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            start, end, length = 0, size - 1, size
            self.send_response(HTTPStatus.OK)

        self.send_header("Content-Type", meta.get("content_type") or content_type(path))
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", file_etag if file_etag.startswith('"') else f'"{file_etag}"')
        self.send_header("X-Repo-Commit", meta.get("repo_commit") or resolved["revision"])
        self.send_header("X-Cache-Proxy", "posttrain-environment")
        self.send_header("Last-Modified", email.utils.formatdate(stat.st_mtime, usegmt=True))
        self.end_headers()

        if not send_body:
            return

        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def send_json(self, payload, *, send_body: bool, cache_kind: str) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("X-Cache-Proxy", cache_kind)
        self.end_headers()
        if send_body:
            self.wfile.write(encoded)

    def cached_json_url(self, url: str) -> dict:
        dummy = {"repo_type": None, "repo_id": "", "revision": "", "filename": ""}
        path, _ = self.ensure_url_cached(url, dummy)
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise RuntimeError(f"expected JSON object from {url}")
        return payload

    @staticmethod
    def modelscope_data(payload: dict, url: str) -> dict:
        if payload.get("Code") != 200 or not isinstance(payload.get("Data"), dict):
            raise RuntimeError(
                f"ModelScope request failed for {url}: code={payload.get('Code')!r}, "
                f"message={payload.get('Message')!r}"
            )
        return payload["Data"]

    def modelscope_dataset_tree(self, repo_id: str, revision: str) -> tuple[list[dict], str | None]:
        base = self.proxy_server.dataset_fallback
        if not base:
            raise RuntimeError("no dataset metadata fallback is configured")
        repo_path = "/".join(urllib.parse.quote(part, safe="") for part in repo_id.split("/"))
        ms_revision = "master" if revision == "main" else revision
        files = []
        commit = None
        pending = [""]
        visited = set()

        while pending:
            root = pending.pop()
            if root in visited:
                continue
            visited.add(root)
            page = 1
            while True:
                query = urllib.parse.urlencode(
                    {
                        "Revision": ms_revision,
                        "Root": root,
                        "PageNumber": page,
                        "PageSize": 100,
                    }
                )
                url = f"{base}/{repo_path}/repo/tree?{query}"
                data = self.modelscope_data(self.cached_json_url(url), url)
                entries = data.get("Files") or []
                if not isinstance(entries, list):
                    raise RuntimeError(f"invalid ModelScope file tree for {repo_id}")
                for entry in entries:
                    if not isinstance(entry, dict) or not isinstance(entry.get("Path"), str):
                        continue
                    if not commit and entry.get("Revision"):
                        commit = str(entry["Revision"])
                    if entry.get("Type") == "tree":
                        pending.append(entry["Path"])
                    elif entry.get("Type") == "blob":
                        files.append(entry)
                total = int(data.get("TotalCount") or len(entries))
                if page * 100 >= total or not entries:
                    break
                page += 1
        return files, commit

    @staticmethod
    def iso_timestamp(value) -> str | None:
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat().replace("+00:00", "Z")
        except (TypeError, ValueError, OSError):
            return None

    def modelscope_dataset_info(self, requested: dict) -> dict:
        base = self.proxy_server.dataset_fallback
        if not base:
            raise RuntimeError("no dataset metadata fallback is configured")
        repo_id = requested["repo_id"]
        repo_path = "/".join(urllib.parse.quote(part, safe="") for part in repo_id.split("/"))
        metadata_url = f"{base}/{repo_path}"
        metadata = self.modelscope_data(self.cached_json_url(metadata_url), metadata_url)
        files, commit = self.modelscope_dataset_tree(repo_id, requested["revision"])
        siblings = []
        for entry in sorted(files, key=lambda item: item["Path"]):
            sibling = {"rfilename": entry["Path"]}
            try:
                sibling["size"] = int(entry.get("Size") or 0)
            except (TypeError, ValueError):
                pass
            siblings.append(sibling)

        tags = metadata.get("Tags")
        if not isinstance(tags, list):
            tags = []
        return {
            "id": repo_id,
            "author": metadata.get("Namespace") or repo_id.split("/", 1)[0],
            "sha": commit or requested["revision"],
            "private": False,
            "gated": False,
            "disabled": metadata.get("Status") not in {None, 1},
            "downloads": metadata.get("Downloads"),
            "likes": metadata.get("Likes"),
            "tags": tags,
            "createdAt": self.iso_timestamp(metadata.get("GmtCreate")),
            "lastModified": self.iso_timestamp(metadata.get("GmtModified") or metadata.get("LastUpdatedTime")),
            "description": metadata.get("Description") or "",
            "usedStorage": metadata.get("StorageSize"),
            "siblings": siblings,
        }

    def modelscope_dataset_tree_payload(self, requested: dict, recursive: bool) -> list[dict]:
        files, commit = self.modelscope_dataset_tree(requested["repo_id"], requested["revision"])
        root = requested["path"]
        prefix = f"{root}/" if root else ""
        visible_files = []
        directories = set()
        for entry in files:
            path = entry["Path"]
            if root and not path.startswith(prefix):
                continue
            relative = path[len(prefix):]
            if not relative:
                continue
            parts = relative.split("/")
            if recursive:
                for index in range(1, len(parts)):
                    subdir = "/".join(parts[:index])
                    directories.add(f"{prefix}{subdir}" if prefix else subdir)
                visible_files.append(entry)
            elif len(parts) == 1:
                visible_files.append(entry)
            else:
                directories.add(f"{prefix}{parts[0]}" if prefix else parts[0])

        tree = [
            {
                "type": "directory",
                "oid": commit or hashlib.sha1(path.encode("utf-8")).hexdigest(),
                "path": path,
            }
            for path in sorted(directories)
        ]
        for entry in sorted(visible_files, key=lambda item: item["Path"]):
            oid = entry.get("Revision") or entry.get("Sha256") or commit
            if not oid:
                oid = hashlib.sha1(entry["Path"].encode("utf-8")).hexdigest()
            try:
                size = int(entry.get("Size") or 0)
            except (TypeError, ValueError):
                size = 0
            tree.append(
                {
                    "type": "file",
                    "oid": str(oid),
                    "size": size,
                    "path": entry["Path"],
                }
            )
        return tree

    def serve_dataset_tree(self, requested: dict, recursive: bool, send_body: bool) -> None:
        if not self.modelscope_dataset_exists(requested["repo_id"]):
            self.forward_request(send_body=send_body)
            return
        payload = self.modelscope_dataset_tree_payload(requested, recursive)
        self.send_json(payload, send_body=send_body, cache_kind="posttrain-environment-modelscope")

    def serve_dataset_info(self, requested: dict, send_body: bool) -> None:
        upstream_url = self.proxy_server.upstream + self.path
        tmp_path = os.path.join(
            self.proxy_server.cache_dir,
            f"dataset-info-upstream.{os.getpid()}.{threading_id()}",
        )
        primary_error = None
        try:
            try:
                _, headers = self.download_url(upstream_url, tmp_path)
                with open(tmp_path, encoding="utf-8") as f:
                    payload = json.load(f)
                if not isinstance(payload, dict) or "id" not in payload:
                    raise RuntimeError("upstream returned an incompatible dataset info response")
                self.send_json(payload, send_body=send_body, cache_kind="posttrain-environment-forward")
                return
            except Exception as exc:
                primary_error = exc
                log(f"dataset info upstream failed for {requested['repo_id']}: {exc}; using fallback")
            try:
                payload = self.modelscope_dataset_info(requested)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"dataset info unavailable for {requested['repo_id']}; "
                    f"primary={type(primary_error).__name__}: {primary_error}; "
                    f"fallback={type(fallback_error).__name__}: "
                    f"{fallback_error}"
                ) from fallback_error
            self.send_json(payload, send_body=send_body, cache_kind="posttrain-environment-modelscope")
        finally:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass

    def load_cached(self, blob_path: str, meta_path: str) -> tuple[str, dict] | None:
        if not os.path.isfile(blob_path) or not os.path.isfile(meta_path):
            return None
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if int(meta.get("content_length", -1)) != os.path.getsize(blob_path):
                return None
            actual_digest = sha256_file(blob_path)
            recorded_digest = meta.get("sha256")
            if recorded_digest is not None and recorded_digest != actual_digest:
                log(f"cache SHA-256 mismatch: {blob_path}")
                return None
            if recorded_digest is None:
                meta["sha256"] = actual_digest
                temporary = (
                    f"{meta_path}.upgrade.{os.getpid()}.{threading_id()}"
                )
                try:
                    with open(temporary, "x", encoding="utf-8") as handle:
                        json.dump(meta, handle, indent=2, sort_keys=True)
                        handle.write("\n")
                    os.replace(temporary, meta_path)
                finally:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
            return blob_path, meta
        except (OSError, ValueError, TypeError):
            return None

    def lock_is_stale(self, lock_dir: str) -> bool:
        try:
            age = max(0.0, time.time() - os.stat(lock_dir).st_mtime)
        except FileNotFoundError:
            return False

        owner_path = os.path.join(lock_dir, "owner.json")
        try:
            with open(owner_path, encoding="utf-8") as f:
                owner = json.load(f)
        except (OSError, ValueError, TypeError):
            return age >= self.proxy_server.stale_lock_seconds

        if owner.get("hostname") == socket.gethostname():
            try:
                return not process_alive(int(owner.get("pid")))
            except (TypeError, ValueError):
                return age >= self.proxy_server.stale_lock_seconds
        return age >= self.proxy_server.stale_lock_seconds

    def acquire_cache_lock(self, lock_dir: str, blob_path: str, meta_path: str) -> bool:
        os.makedirs(os.path.dirname(lock_dir), exist_ok=True)
        while True:
            try:
                os.mkdir(lock_dir)
                owner = {
                    "pid": os.getpid(),
                    "thread_id": threading_id(),
                    "hostname": socket.gethostname(),
                    "created_at": time.time(),
                }
                with open(os.path.join(lock_dir, "owner.json"), "w", encoding="utf-8") as f:
                    json.dump(owner, f, sort_keys=True)
                    f.write("\n")
                return True
            except FileExistsError:
                if self.load_cached(blob_path, meta_path) is not None:
                    return False
                if self.lock_is_stale(lock_dir):
                    stale_dir = f"{lock_dir}.stale.{os.getpid()}.{threading_id()}"
                    try:
                        os.replace(lock_dir, stale_dir)
                    except FileNotFoundError:
                        continue
                    except OSError:
                        time.sleep(0.2)
                        continue
                    shutil.rmtree(stale_dir, ignore_errors=True)
                    log(f"reclaimed stale cache lock: {os.path.basename(lock_dir)}")
                    continue
                time.sleep(0.2)

    def ensure_url_cached(
        self,
        urls: str | list[str],
        resolved: dict,
        *,
        cache_identity: str | None = None,
    ) -> tuple[str, dict]:
        if isinstance(urls, str):
            urls = [urls]
        if not urls:
            raise RuntimeError("no upstream URL is configured")
        key = cache_key(cache_identity or urls[0])
        blob_dir = os.path.join(self.proxy_server.cache_dir, "http", "blobs")
        meta_dir = os.path.join(self.proxy_server.cache_dir, "http", "meta")
        os.makedirs(blob_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)
        blob_path = os.path.join(blob_dir, key)
        meta_path = os.path.join(meta_dir, f"{key}.json")

        cached = self.load_cached(blob_path, meta_path)
        if cached is not None:
            return cached

        lock_dir = os.path.join(self.proxy_server.cache_dir, "http", "locks", key)
        owns_lock = self.acquire_cache_lock(lock_dir, blob_path, meta_path)
        if not owns_lock:
            cached = self.load_cached(blob_path, meta_path)
            if cached is None:
                raise RuntimeError("cache entry disappeared after waiting for its lock")
            return cached

        tmp_path = f"{blob_path}.tmp.{os.getpid()}.{threading_id()}"
        tmp_meta = f"{meta_path}.tmp.{os.getpid()}.{threading_id()}"
        try:
            cached = self.load_cached(blob_path, meta_path)
            if cached is not None:
                return cached

            final_url, headers, source_kind = self.download_resolved(
                urls, resolved, tmp_path
            )
            digest = sha256_file(tmp_path)
            meta = {
                "source_urls": urls,
                "final_url": final_url,
                "source_kind": source_kind,
                "content_type": headers.get("content-type"),
                "etag": headers.get("etag"),
                "repo_commit": headers.get("x-repo-commit"),
                "content_length": os.path.getsize(tmp_path),
                "sha256": digest,
                "cached_at": time.time(),
            }
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, sort_keys=True)
                f.write("\n")
            os.replace(tmp_path, blob_path)
            os.replace(tmp_meta, meta_path)
            self.record_source_event(
                event="hf_download_source",
                request_identity=cache_identity or urls[0],
                source=source_kind,
                status="success",
                classification="available",
                final_url=final_url,
                size=meta["content_length"],
                sha256=digest,
            )
            return blob_path, meta
        finally:
            for path in (tmp_path, tmp_meta):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            shutil.rmtree(lock_dir, ignore_errors=True)

    def modelscope_dataset_url(self, resolved: dict) -> str | None:
        base = self.proxy_server.dataset_fallback
        if not base or resolved.get("repo_type") != "dataset":
            return None
        revision = resolved["revision"]
        if revision == "main":
            revision = "master"
        query = urllib.parse.urlencode(
            {
                "Source": "SDK",
                "Revision": revision,
                "FilePath": resolved["filename"],
            }
        )
        repo_id = "/".join(urllib.parse.quote(part, safe="") for part in resolved["repo_id"].split("/"))
        return f"{base}/{repo_id}/repo?{query}"

    def modelscope_dataset_exists(self, repo_id: str) -> bool:
        base = self.proxy_server.dataset_fallback
        if not base:
            return False
        repo_path = "/".join(urllib.parse.quote(part, safe="") for part in repo_id.split("/"))
        url = f"{base}/{repo_path}"
        try:
            self.modelscope_data(self.cached_json_url(url), url)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == HTTPStatus.NOT_FOUND:
                return False
            raise
        except AllSourcesFailed as exc:
            if exc.failures and all(
                isinstance(failure, urllib.error.HTTPError)
                and failure.code == HTTPStatus.NOT_FOUND
                for _, failure in exc.failures
            ):
                return False
            raise

    def download_resolved(
        self,
        urls: list[str],
        resolved: dict,
        out_path: str,
    ) -> tuple[str, dict, str]:
        candidates = []
        fallback = self.modelscope_dataset_url(resolved)
        if fallback:
            candidates.append(("modelscope-dataset", fallback))
        candidates.extend(
            (
                f"huggingface:{urllib.parse.urlsplit(url).netloc}",
                url,
            )
            for url in urls
        )

        failures = []
        for source_kind, candidate in candidates:
            try:
                final_url, headers = self.download_url(candidate, out_path)
                log(f"source succeeded for {resolved.get('repo_id')}/{resolved.get('filename')}: {source_kind}")
                return final_url, headers, source_kind
            except urllib.error.HTTPError as exc:
                if (
                    source_kind == "modelscope-dataset"
                    and exc.code == HTTPStatus.NOT_FOUND
                    and self.modelscope_dataset_exists(resolved["repo_id"])
                ):
                    raise DatasetFileNotFound(
                        f"dataset file does not exist: {resolved['repo_id']}/{resolved['filename']}"
                    ) from exc
                failures.append((source_kind, exc))
                self.record_source_event(
                    event="hf_download_source",
                    request_identity=resolved_cache_identity(resolved),
                    source=source_kind,
                    status="failed",
                    classification="infra_unavailable",
                    error_type=type(exc).__name__,
                    http_status=exc.code,
                    error=str(exc),
                )
                log(
                    f"source failed for {resolved.get('repo_id')}/{resolved.get('filename')}: "
                    f"{source_kind}: HTTP {exc.code}"
                )
                try:
                    os.unlink(out_path)
                except FileNotFoundError:
                    pass
            except Exception as exc:
                failures.append((source_kind, exc))
                self.record_source_event(
                    event="hf_download_source",
                    request_identity=resolved_cache_identity(resolved),
                    source=source_kind,
                    status="failed",
                    classification="infra_unavailable",
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                log(
                    f"source failed for {resolved.get('repo_id')}/{resolved.get('filename')}: "
                    f"{source_kind}: {type(exc).__name__}: {exc}"
                )
                try:
                    os.unlink(out_path)
                except FileNotFoundError:
                    pass
        if resolved.get("repo_id") and resolved.get("filename") and failures and all(
            isinstance(exc, urllib.error.HTTPError)
            and exc.code == HTTPStatus.NOT_FOUND
            for _, exc in failures
        ):
            raise DatasetFileNotFound(
                f"dataset file does not exist: "
                f"{resolved['repo_id']}/{resolved['filename']}"
            )
        raise AllSourcesFailed(failures)

    def download_url(self, url: str, out_path: str) -> tuple[str, dict]:
        last_error = None
        for attempt in range(1, self.proxy_server.download_attempts + 1):
            existing_size = os.path.getsize(out_path) if os.path.isfile(out_path) else 0
            request_headers = {
                "User-Agent": "posttrain-environment-hf-cache-proxy",
                "Accept-Encoding": "identity",
                "Connection": "close",
            }
            if existing_size:
                request_headers["Range"] = f"bytes={existing_size}-"
            request = urllib.request.Request(
                url,
                headers=request_headers,
                method="GET",
            )
            try:
                with trusted_urlopen(
                    request,
                    timeout=300,
                    socks5_proxy=self.proxy_server.socks5_proxy,
                ) as response:
                    append = existing_size > 0 and response.status == HTTPStatus.PARTIAL_CONTENT
                    if append:
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {existing_size}-"):
                            raise ConnectionError(
                                f"invalid resume Content-Range: {content_range!r}"
                            )
                    with open(out_path, "ab" if append else "wb") as f:
                        shutil.copyfileobj(response, f, length=1024 * 1024)
                    expected_length = response.headers.get("Content-Length")
                    if expected_length is not None:
                        written = os.path.getsize(out_path) - (
                            existing_size if append else 0
                        )
                        expected = int(expected_length)
                        if written != expected:
                            raise http.client.IncompleteRead(b"", expected - written)
                    headers = {k.lower(): v for k, v in response.headers.items()}
                    return response.url, headers
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRYABLE_HTTP_STATUSES:
                    raise
                last_error = exc
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.IncompleteRead,
            ) as exc:
                last_error = exc

            if attempt < self.proxy_server.download_attempts:
                delay = self.proxy_server.retry_base_seconds * (2 ** (attempt - 1))
                log(f"upstream attempt {attempt} failed for {url}: {last_error}; retrying in {delay:.1f}s")
                time.sleep(delay)
        assert last_error is not None
        raise last_error

    def forward_request(self, send_body: bool) -> None:
        body = None
        if self.command in {"POST", "PUT", "PATCH"}:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length else None

        headers = {}
        for name, value in self.headers.items():
            lower = name.lower()
            if lower in HOP_BY_HOP_HEADERS or lower in {"host", "accept-encoding", "content-length"}:
                continue
            headers[name] = value

        failures = []
        final_failure = None
        upstreams = self.proxy_server.upstreams
        if self.command not in {"GET", "HEAD"}:
            upstreams = upstreams[:1]
        for upstream in upstreams:
            upstream_url = upstream + self.path
            attempts = (
                self.proxy_server.download_attempts
                if self.command in {"GET", "HEAD"}
                else 1
            )
            for attempt in range(1, attempts + 1):
                request = urllib.request.Request(
                    upstream_url,
                    data=body,
                    headers=headers,
                    method=self.command,
                )
                try:
                    with trusted_urlopen(
                        request,
                        timeout=120,
                        socks5_proxy=self.proxy_server.socks5_proxy,
                    ) as response:
                        self.send_response(response.status)
                        for name, value in response.headers.items():
                            lower = name.lower()
                            if lower in HOP_BY_HOP_HEADERS:
                                continue
                            self.send_header(name, value)
                        self.send_header("X-Cache-Proxy", "posttrain-environment-forward")
                        self.send_header("X-HF-Upstream", upstream)
                        self.end_headers()
                        self.record_source_event(
                            event="hf_api_source",
                            request_identity=self.path,
                            source=upstream,
                            status="success",
                            classification="available",
                            http_status=response.status,
                        )
                        log(f"forward source succeeded for {self.path}: {upstream}")
                        if send_body:
                            shutil.copyfileobj(response, self.wfile, length=1024 * 1024)
                        return
                except CLIENT_DISCONNECT_ERRORS as exc:
                    log(f"client disconnected while forwarding {self.path}: {exc}")
                    return
                except urllib.error.HTTPError as exc:
                    payload = exc.read()
                    final_failure = ("http", upstream, exc, payload)
                    if exc.code not in RETRYABLE_HTTP_STATUSES:
                        break
                except Exception as exc:
                    final_failure = ("exception", upstream, exc, None)

                if attempt < attempts:
                    delay = self.proxy_server.retry_base_seconds * (2 ** (attempt - 1))
                    log(
                        f"forward attempt {attempt} failed for {upstream_url}: "
                        f"{final_failure[2]}; retrying in {delay:.1f}s"
                    )
                    time.sleep(delay)

            assert final_failure is not None
            _, _, exc, _ = final_failure
            failures.append((upstream, exc))
            self.record_source_event(
                event="hf_api_source",
                request_identity=self.path,
                source=upstream,
                status="failed",
                classification="infra_unavailable",
                error_type=type(exc).__name__,
                http_status=getattr(exc, "code", None),
                error=str(exc),
            )
            log(
                f"forward source failed for {self.path}: {upstream}: "
                f"{type(exc).__name__}: {exc}"
            )

        assert final_failure is not None
        failure_kind, upstream, exc, payload = final_failure
        if failure_kind == "http":
            self.send_response(exc.code)
            for name, value in exc.headers.items():
                lower = name.lower()
                if lower in HOP_BY_HOP_HEADERS or lower == "content-length":
                    continue
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Cache-Proxy", "posttrain-environment-forward")
            self.send_header("X-HF-Upstream", upstream)
            self.end_headers()
            if send_body and payload:
                self.wfile.write(payload)
            return

        all_failed = AllSourcesFailed(failures)
        response_payload = f"HF upstream request failed: {all_failed}\n".encode("utf-8")
        self.send_response(HTTPStatus.BAD_GATEWAY)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(response_payload)))
        self.send_header("X-Cache-Proxy", "posttrain-environment-forward")
        self.end_headers()
        if send_body:
            self.wfile.write(response_payload)


class CacheProxyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address,
        handler_class,
        *,
        cache_dir: str,
        upstreams: list[str],
        dataset_fallback: str | None,
        socks5_proxy: tuple[str, int] | None,
        download_attempts: int,
        retry_base_seconds: float,
        stale_lock_seconds: float,
        provenance_log: str | None,
    ):
        super().__init__(server_address, handler_class)
        self.cache_dir = cache_dir
        self.upstreams = list(dict.fromkeys(clean_upstream(value) for value in upstreams))
        if not self.upstreams:
            raise ValueError("at least one upstream is required")
        self.upstream = self.upstreams[0]
        self.dataset_fallback = clean_upstream(dataset_fallback) if dataset_fallback else None
        self.socks5_proxy = socks5_proxy
        self.download_attempts = download_attempts
        self.retry_base_seconds = retry_base_seconds
        self.stale_lock_seconds = stale_lock_seconds
        self.provenance_log = provenance_log
        self.provenance_lock = threading.Lock()

    def record_source_event(self, **values) -> None:
        if not self.provenance_log:
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **{key: value for key, value in values.items() if value is not None},
        }
        os.makedirs(os.path.dirname(self.provenance_log), exist_ok=True)
        encoded = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self.provenance_lock:
            with open(self.provenance_log, "a", encoding="utf-8") as handle:
                handle.write(encoded + "\n")
                handle.flush()
                os.fsync(handle.fileno())


def main() -> int:
    args = parse_args()
    if args.download_attempts < 1:
        raise SystemExit("--download-attempts must be at least 1")
    if args.retry_base_seconds < 0 or args.stale_lock_seconds < 0:
        raise SystemExit("retry and stale-lock durations must be non-negative")
    os.makedirs(args.cache_dir, exist_ok=True)
    server = CacheProxyServer(
        (args.host, args.port),
        ProxyHandler,
        cache_dir=args.cache_dir,
        upstreams=args.upstreams,
        dataset_fallback=args.dataset_fallback,
        socks5_proxy=(
            parse_socks5_proxy(args.socks5_proxy)
            if args.socks5_proxy
            else None
        ),
        download_attempts=args.download_attempts,
        retry_base_seconds=args.retry_base_seconds,
        stale_lock_seconds=args.stale_lock_seconds,
        provenance_log=args.provenance_log,
    )
    host, port = server.server_address[:2]
    endpoint = f"http://{host}:{port}"
    if args.ready_file:
        os.makedirs(os.path.dirname(args.ready_file), exist_ok=True)
        tmp = f"{args.ready_file}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "endpoint": endpoint,
                    "cache_dir": args.cache_dir,
                    "upstream": server.upstream,
                    "upstreams": server.upstreams,
                    "dataset_fallback": server.dataset_fallback,
                    "socks5_proxy": bool(server.socks5_proxy),
                    "pid": os.getpid(),
                },
                f,
                indent=2,
                sort_keys=True,
            )
            f.write("\n")
        os.replace(tmp, args.ready_file)
    if args.parent_pid:
        def watch_parent() -> None:
            while process_alive(args.parent_pid):
                time.sleep(1)
            log(f"parent process {args.parent_pid} exited; stopping HF cache proxy")
            server.shutdown()

        threading.Thread(target=watch_parent, name="parent-watch", daemon=True).start()

    stopping = threading.Event()

    def request_stop(signum, _frame) -> None:
        if stopping.is_set():
            return
        stopping.set()
        log(f"received signal {signum}; stopping HF cache proxy")
        threading.Thread(
            target=server.shutdown,
            name="signal-shutdown",
            daemon=True,
        ).start()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    log(
        f"hf cache proxy listening on {endpoint}, upstreams={server.upstreams}, "
        f"dataset_fallback={server.dataset_fallback}, "
        f"socks5_proxy={bool(server.socks5_proxy)}, cache={args.cache_dir}"
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if args.ready_file:
            try:
                os.unlink(args.ready_file)
            except FileNotFoundError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
