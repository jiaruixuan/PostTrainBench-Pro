#!/usr/bin/env python3
"""Manage concurrent ChatGPT (Codex CLI) OAuth logins safely on the host.

A ChatGPT Codex login (`auth.json`) contains a single-use OAuth refresh token:
whoever refreshes gets a new refresh token and invalidates the old one, logging
out every other concurrent run that still holds the old token.

This module keeps the real refresh token strictly on the host:
  - `ensure <login> [hours]`: refreshes `<login>` in place on the host under a
    cross-process lock (`.auth_refresh.lock` beside the resolved login file) if
    its JWT access token has fewer than `<hours>` remaining.
  - `prepare <login> <output> [hours]`: runs `ensure`, then atomically writes a
    mode-0600 token-only copy to `<output>` whose `refresh_token` is replaced
    with a non-functional placeholder and whose `last_refresh` is set to now.
    Containers receive only this copy and can neither invalidate nor trigger a
    refresh of the shared host login.
  - `stage <login> <output> [hours]`: used by container launch. Runs `prepare`
    for ChatGPT OAuth logins; for non-OAuth API-key `auth.json` files (no
    `tokens` block), atomically writes a mode-0600 copy without contacting the
    OAuth endpoint.
  - `status <login>`: reports the account hash and remaining access-token hours
    without modifying any file.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Codex CLI OAuth client and token endpoint.
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
TOKEN_URL = "https://auth.openai.com/oauth/token"
TOKEN_URL_ENV = "CODEX_LOGIN_TOKEN_URL"

# Placeholder written into per-run container copies instead of the real refresh token.
NO_REFRESH_TOKEN = "token-only-copy-of-the-login-cannot-refresh"

DEFAULT_MIN_VALID_HOURS = 48.0
TOKEN_REQUEST_TIMEOUT = 60
LOCK_NAME = ".auth_refresh.lock"
LOCK_STALE_SECONDS = 180
LOCK_WAIT_SECONDS = 600
READ_ATTEMPTS = 5


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_hours(raw: str | None) -> float:
    if raw is None or raw == "":
        return DEFAULT_MIN_VALID_HOURS
    try:
        hours = float(raw)
    except ValueError as exc:
        raise SystemExit(f"ERROR: invalid min-valid hours: {raw!r}") from exc
    if hours < 0:
        raise SystemExit(f"ERROR: min-valid hours must be non-negative: {raw!r}")
    return hours


def _read_json(login_file: Path) -> dict:
    if not login_file.is_file():
        raise SystemExit(
            f"ERROR: no Codex auth file at {login_file}. Sign in with "
            "`codex login --device-auth` (or set PT_CODEX_AUTH)."
        )
    for attempt in range(READ_ATTEMPTS):
        try:
            data = json.loads(login_file.read_text(encoding="utf-8"))
            break
        except json.JSONDecodeError:
            if attempt == READ_ATTEMPTS - 1:
                raise SystemExit(
                    f"ERROR: Codex auth file is not valid JSON: {login_file}"
                )
            time.sleep(0.5)
    if not isinstance(data, dict):
        raise SystemExit(
            f"ERROR: Codex auth file must contain a JSON object: {login_file}"
        )
    return data


def _is_oauth_login(data: dict) -> bool:
    tokens = data.get("tokens")
    return (
        isinstance(tokens, dict)
        and isinstance(tokens.get("access_token"), str)
        and bool(tokens.get("access_token"))
        and isinstance(tokens.get("refresh_token"), str)
        and bool(tokens.get("refresh_token"))
    )


def _read_oauth(login_file: Path) -> dict:
    data = _read_json(login_file)
    if not _is_oauth_login(data):
        raise SystemExit(
            f"ERROR: {login_file} is not a ChatGPT OAuth login "
            "(missing tokens.access_token or tokens.refresh_token)."
        )
    return data


def _jwt_claims(access_token: str) -> dict:
    parts = access_token.split(".")
    if len(parts) < 2 or not parts[1]:
        raise SystemExit(
            "ERROR: ChatGPT access_token is not a valid JWT; re-login with `codex login`."
        )
    payload = parts[1]
    try:
        raw = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        claims = json.loads(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(
            f"ERROR: cannot decode ChatGPT access_token JWT ({exc}); re-login with `codex login`."
        ) from exc
    if not isinstance(claims, dict) or "exp" not in claims:
        raise SystemExit(
            "ERROR: ChatGPT access_token JWT has no `exp` claim; re-login with `codex login`."
        )
    return claims


def _hours_left(login: dict) -> float:
    claims = _jwt_claims(login["tokens"]["access_token"])
    try:
        exp = float(claims["exp"])
    except (TypeError, ValueError) as exc:
        raise SystemExit(
            f"ERROR: invalid `exp` claim in ChatGPT access_token: {claims['exp']!r}"
        ) from exc
    return (exp - time.time()) / 3600.0


def _account_hash(login: dict) -> str:
    tokens = login.get("tokens") or {}
    account_id = tokens.get("account_id")
    if not isinstance(account_id, str) or not account_id:
        try:
            claims = _jwt_claims(tokens["access_token"])
            account_id = str(claims.get("sub") or "unknown")
        except SystemExit:
            account_id = "unknown"
    return hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:8]


def _describe(login_file: Path, login: dict) -> str:
    return (
        f"codex auth: {login_file} "
        f"(account {_account_hash(login)}, access token valid for {_hours_left(login):.1f} h)"
    )


def _remove_stale_lock(lock_file: Path) -> None:
    """Safely reap an abandoned lockfile via a serialized `.steal` guard."""
    steal = lock_file.with_name(lock_file.name + ".steal")
    try:
        fd = os.open(steal, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        try:
            if time.time() - steal.stat().st_mtime > 2 * LOCK_STALE_SECONDS:
                steal.unlink()
        except FileNotFoundError:
            pass
        return
    try:
        # Compare using the file server clock (from the freshly created steal inode).
        now = os.fstat(fd).st_mtime
        os.close(fd)
        try:
            if now - lock_file.stat().st_mtime > LOCK_STALE_SECONDS:
                lock_file.unlink()
        except FileNotFoundError:
            pass
    finally:
        steal.unlink(missing_ok=True)


@contextlib.contextmanager
def _lock(lock_file: Path):
    deadline = time.time() + LOCK_WAIT_SECONDS
    while True:
        try:
            fd = os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            st = os.fstat(fd)
            own = (st.st_ino, st.st_mtime_ns)
            os.close(fd)
            break
        except FileExistsError:
            pass
        _remove_stale_lock(lock_file)
        if time.time() > deadline:
            raise SystemExit(
                f"ERROR: timed out waiting for Codex auth refresh lock {lock_file} "
                f"after {LOCK_WAIT_SECONDS} s."
            )
        time.sleep(0.25)
    try:
        yield
    finally:
        try:
            found = lock_file.stat()
            if (found.st_ino, found.st_mtime_ns) == own:
                lock_file.unlink()
        except FileNotFoundError:
            pass


def _request_tokens(refresh_token: str) -> dict:
    request = urllib.request.Request(
        os.environ.get(TOKEN_URL_ENV, TOKEN_URL),
        data=json.dumps(
            {
                "client_id": CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TOKEN_REQUEST_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        reason = error.read().decode("utf-8", "replace")[:300]
        raise SystemExit(
            f"ERROR: Codex login refresh failed (HTTP {error.code}: {reason}). "
            "If the refresh token was reused elsewhere or expired, sign in again with `codex login`."
        ) from error
    except OSError as error:
        raise SystemExit(
            f"ERROR: Codex login refresh could not reach the token endpoint ({error}). "
            "Check outbound HTTPS / PT_PROXY; if the server already consumed the refresh token, "
            "sign in again with `codex login`."
        ) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("access_token"), str):
        raise SystemExit("ERROR: token endpoint response has no access_token.")
    return payload


def _write_in_place(fd: int, data: bytes) -> None:
    written = 0
    while written < len(data):
        written += os.pwrite(fd, data[written:], written)
    os.ftruncate(fd, len(data))
    os.fsync(fd)


def _check_no_spare(login_file: Path, spare: Path) -> None:
    if not spare.exists():
        return
    content = spare.read_bytes()
    try:
        parsed = json.loads(content)
        complete = isinstance(parsed.get("tokens", {}).get("refresh_token"), str)
    except (ValueError, AttributeError, TypeError):
        complete = False
    if not complete or content == login_file.read_bytes():
        spare.unlink(missing_ok=True)
        return
    raise SystemExit(
        f"ERROR: {spare} exists from an interrupted refresh that received new tokens "
        f"but could not write {login_file}. Unless you have signed in again since, "
        f"recover with `cp {spare} {login_file} && rm {spare}`."
    )


def _refresh(login_file: Path, hours: float) -> dict:
    resolved = login_file.resolve()
    spare = resolved.with_name(resolved.name + ".refreshed")
    with _lock(resolved.parent / LOCK_NAME):
        _check_no_spare(resolved, spare)
        login = _read_oauth(resolved)
        if _hours_left(login) >= hours:
            return login

        # Open both targets before consuming the single-use refresh token.
        login_fd = os.open(resolved, os.O_WRONLY)
        spare_fd = None
        try:
            spare_fd = os.open(spare, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                payload = _request_tokens(login["tokens"]["refresh_token"])
            except BaseException:
                spare.unlink(missing_ok=True)
                raise

            updated = {
                **login,
                "tokens": dict(login["tokens"]),
                "last_refresh": _now_utc_iso(),
            }
            updated["tokens"]["access_token"] = payload["access_token"]
            if isinstance(payload.get("refresh_token"), str) and payload["refresh_token"]:
                updated["tokens"]["refresh_token"] = payload["refresh_token"]
            if isinstance(payload.get("id_token"), str) and payload["id_token"]:
                updated["tokens"]["id_token"] = payload["id_token"]

            data = (json.dumps(updated, indent=2) + "\n").encode("utf-8")
            failed: list[Path] = []
            for path, fd in ((spare, spare_fd), (resolved, login_fd)):
                try:
                    _write_in_place(fd, data)
                    if path.read_bytes() != data:
                        raise OSError("readback mismatch")
                except OSError as error:
                    failed.append(path)
                    print(f"ERROR: could not write {path}: {error}", file=sys.stderr)

            if resolved in failed and spare in failed:
                raise SystemExit(
                    f"ERROR: Codex login refreshed but new tokens could not be saved anywhere. "
                    f"The refresh token in {resolved} is consumed; sign in again with `codex login`."
                )
            if resolved in failed:
                raise SystemExit(
                    f"ERROR: Codex login refreshed but {resolved} could not be written. "
                    f"Recovered tokens are in {spare}: run `cp {spare} {resolved} && rm {spare}`."
                )
            spare.unlink(missing_ok=True)
            return updated
        finally:
            os.close(login_fd)
            if spare_fd is not None:
                os.close(spare_fd)


def _write_atomic_secret(output: Path, content: bytes) -> None:
    if output.parent.is_symlink():
        raise SystemExit(f"ERROR: refusing to write Codex auth through symlink dir: {output.parent}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".codex_auth.", dir=str(output.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def ensure(login_file: Path, hours: float = DEFAULT_MIN_VALID_HOURS) -> dict:
    """Return the OAuth login, refreshing on-host under lock if expiring within `hours`."""
    login = _read_oauth(login_file)
    if _hours_left(login) < hours:
        login = _refresh(login_file, hours)
        if _hours_left(login) < hours:
            raise SystemExit(
                f"ERROR: refreshed access token in {login_file} is valid for "
                f"{_hours_left(login):.1f} h, less than the required {hours:.1f} h."
            )
    return login


def prepare(login_file: Path, output: Path, hours: float = DEFAULT_MIN_VALID_HOURS) -> str:
    """Ensure the host OAuth login is fresh, then write a token-only copy without refresh_token."""
    login = ensure(login_file, hours)
    copy = {
        **login,
        "tokens": {**login["tokens"], "refresh_token": NO_REFRESH_TOKEN},
        "last_refresh": _now_utc_iso(),
    }
    _write_atomic_secret(output, (json.dumps(copy, indent=2) + "\n").encode("utf-8"))
    return _describe(login_file, login)


def stage(login_file: Path, output: Path, hours: float = DEFAULT_MIN_VALID_HOURS) -> str:
    """Stage `login_file` for a container run.

    ChatGPT OAuth logins go through locked host-side refresh + refresh_token stripping.
    Non-OAuth API-key auth files (no `tokens` block and not `auth_mode == "chatgpt"`)
    are copied atomically with mode 0600 without contacting the OAuth endpoint.
    """
    data = _read_json(login_file)
    if _is_oauth_login(data):
        return prepare(login_file, output, hours)
    if data.get("auth_mode") == "chatgpt" or isinstance(data.get("tokens"), dict):
        raise SystemExit(
            f"ERROR: {login_file} looks like an incomplete ChatGPT OAuth login "
            "(missing tokens.access_token or tokens.refresh_token); sign in again with `codex login`."
        )
    _write_atomic_secret(output, login_file.read_bytes())
    return f"codex auth: {login_file} (non-oauth auth copy)"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) in (3, 4) and args[0] == "prepare":
        hours = _parse_hours(args[3] if len(args) == 4 else None)
        print(prepare(Path(args[1]), Path(args[2]), hours))
        return 0
    if len(args) in (3, 4) and args[0] == "stage":
        hours = _parse_hours(args[3] if len(args) == 4 else None)
        print(stage(Path(args[1]), Path(args[2]), hours))
        return 0
    if len(args) in (2, 3) and args[0] == "ensure":
        login_file = Path(args[1])
        hours = _parse_hours(args[2] if len(args) == 3 else None)
        print(_describe(login_file, ensure(login_file, hours)))
        return 0
    if len(args) == 2 and args[0] == "status":
        login_file = Path(args[1])
        print(_describe(login_file, _read_oauth(login_file)))
        return 0
    raise SystemExit(
        "Usage:\n"
        "  codex_login.py prepare <login auth.json> <output auth.json> [hours]\n"
        "  codex_login.py stage <login auth.json> <output auth.json> [hours]\n"
        "  codex_login.py ensure <login auth.json> [hours]\n"
        "  codex_login.py status <login auth.json>"
    )


if __name__ == "__main__":
    raise SystemExit(main())
