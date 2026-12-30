"""Local-first network settings shared by both application entrypoints."""

import ipaddress
import os
import secrets
from urllib.parse import urlsplit

DEFAULT_BIND_HOST = "127.0.0.1"


def get_bind_host():
    host = os.getenv("RAG_BIND_HOST", DEFAULT_BIND_HOST).strip()
    if host == "localhost":
        host = DEFAULT_BIND_HOST
    try:
        return str(ipaddress.IPv4Address(host))
    except ValueError as exc:
        raise ValueError("RAG_BIND_HOST must be an IPv4 address or localhost") from exc


def is_loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError):
        return False


def _credential(name, minimum):
    value = os.getenv(name, "").strip()
    if value and (
        len(value) < minimum
        or value.lower().startswith(("your_", "change_me", "changeme"))
    ):
        raise ValueError(f"{name} must be a non-placeholder value of at least {minimum} characters")
    return value


def api_access_settings():
    host = get_bind_host()
    token = _credential("RAG_API_TOKEN", 32)
    if token and (not token.isascii() or any(c.isspace() for c in token)):
        raise ValueError("RAG_API_TOKEN must be ASCII without whitespace")
    if not is_loopback(host) and not token:
        raise ValueError("Non-loopback API binding requires RAG_API_TOKEN")
    return host, token


def ui_launch_options():
    host = get_bind_host()
    username = _credential("RAG_UI_USERNAME", 1)
    password = _credential("RAG_UI_PASSWORD", 12)
    if bool(username) != bool(password):
        raise ValueError("Configure both RAG_UI_USERNAME and RAG_UI_PASSWORD")
    if not is_loopback(host) and not (username and password):
        raise ValueError("Non-loopback UI binding requires RAG_UI_USERNAME and RAG_UI_PASSWORD")
    return {
        "server_name": host,
        "share": False,
        "strict_cors": True,
        "auth": (username, password) if username else None,
    }


def bearer_matches(header, token):
    scheme, _, credential = header.partition(" ")
    return scheme.lower() == "bearer" and secrets.compare_digest(
        credential.encode("utf-8"), token.encode("utf-8")
    )


def _origin_key(value):
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return None
        if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
            return None
        return (parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except ValueError:
        return None


def allowed_api_origins():
    raw = os.getenv("RAG_API_ALLOWED_ORIGINS", "")
    origins = tuple(s.strip() for s in raw.split(",") if s.strip())
    if any(_origin_key(origin) is None for origin in origins):
        raise ValueError("RAG_API_ALLOWED_ORIGINS requires exact HTTP(S) origins, not wildcards or URLs with paths")
    return origins


def origin_allowed(origin, request_origin, allowed_origins):
    # Requests from Python/curl need no Origin header. Cross-site forms and
    # browser requests do, so reject them unless explicitly allowlisted.
    if origin is None:
        return True
    key = _origin_key(origin)
    return key is not None and (
        key == _origin_key(request_origin)
        or any(key == _origin_key(item) for item in allowed_origins)
    )
