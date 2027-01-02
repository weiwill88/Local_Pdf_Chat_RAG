"""Regression tests for localhost defaults and explicit authenticated LAN use."""

import asyncio
import importlib.util
from pathlib import Path

import httpx
import pytest

from utils.access import api_access_settings, ui_launch_options
from core.ingestion import IngestionResult

TOKEN = "synthetic-regression-token-" + "a" * 32
PASSWORD = "synthetic-test-password"
ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("RAG_BIND_HOST", "RAG_API_TOKEN", "RAG_UI_USERNAME",
            "RAG_UI_PASSWORD", "RAG_API_ALLOWED_ORIGINS")


@pytest.fixture(autouse=True)
def clean_network_settings(monkeypatch):
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


def load_api():
    spec = importlib.util.spec_from_file_location("network_test_api", ROOT / "api_router.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request(app, method, path, *, peer="127.0.0.1", base_url="http://127.0.0.1:17995", **kwargs):
    async def call():
        transport = httpx.ASGITransport(app=app, client=(peer, 12345))
        async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(call())


def test_local_defaults():
    assert api_access_settings() == ("127.0.0.1", "")
    assert ui_launch_options() == {"server_name": "127.0.0.1", "share": False, "strict_cors": True, "auth": None}


def test_non_loopback_requires_credentials(monkeypatch):
    monkeypatch.setenv("RAG_BIND_HOST", "0.0.0.0")
    with pytest.raises(ValueError, match="RAG_API_TOKEN"):
        api_access_settings()
    with pytest.raises(ValueError, match="RAG_UI_USERNAME"):
        ui_launch_options()
    monkeypatch.setenv("RAG_API_TOKEN", TOKEN)
    assert api_access_settings() == ("0.0.0.0", TOKEN)
    monkeypatch.setenv("RAG_UI_USERNAME", "test-user")
    with pytest.raises(ValueError, match="both"):
        ui_launch_options()
    monkeypatch.setenv("RAG_UI_PASSWORD", PASSWORD)
    opts = ui_launch_options()
    assert opts["server_name"] == "0.0.0.0"
    assert opts["auth"] == ("test-user", PASSWORD)
    assert opts["share"] is False
    assert opts["strict_cors"] is True


@pytest.mark.parametrize("name,value", [
    ("RAG_BIND_HOST", "invalid-host"),
    ("RAG_BIND_HOST", ""),
    ("RAG_API_TOKEN", "short"),
    ("RAG_API_TOKEN", "Your_" + "x" * 32),
    ("RAG_API_TOKEN", "x" * 32 + " x"),
])
def test_invalid_api_configuration_fails_closed(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        api_access_settings()


def test_local_api_rejects_other_peers_and_cross_origin(monkeypatch):
    mod = load_api()
    calls = []
    monkeypatch.setattr(mod, "query_answer", lambda *a: calls.append(a) or "ok")
    monkeypatch.setattr(mod, "ingest_documents", lambda *a: calls.append(a) or
                        IngestionResult(True, "成功", 1, ("a.txt",), 1))
    assert request(mod.app, "GET", "/api/status").status_code == 200
    for method, path, kwargs in [
        ("GET", "/api/status", {}),
        ("POST", "/api/ask", {"json": {"question": "synthetic"}}),
        ("POST", "/api/upload", {"files": {"file": ("a.txt", b"synthetic")}}),
    ]:
        assert request(mod.app, method, path, peer="192.0.2.2", **kwargs).status_code == 403
        if method == "POST":
            assert request(mod.app, method, path, headers={"Origin": "https://example.invalid"}, **kwargs).status_code == 403
    assert request(mod.app, "GET", "/api/status", headers={"Host": "example.invalid"}).status_code == 400
    assert not calls
    assert request(mod.app, "POST", "/api/ask", headers={"Origin": "http://127.0.0.1:17995"},
                   json={"question": "synthetic"}).status_code == 200
    assert request(mod.app, "POST", "/api/upload", files={"file": ("a.txt", b"synthetic")}).status_code == 200
    assert len(calls) == 2


def test_lan_api_requires_token_for_all_handlers(monkeypatch):
    monkeypatch.setenv("RAG_BIND_HOST", "0.0.0.0")
    monkeypatch.setenv("RAG_API_TOKEN", TOKEN)
    mod = load_api()
    calls = []
    monkeypatch.setattr(mod, "query_answer", lambda *a: calls.append(a) or "ok")
    monkeypatch.setattr(mod, "ingest_documents", lambda *a: calls.append(a) or
                        IngestionResult(True, "成功", 1, ("a.txt",), 1))
    remote = {"peer": "192.0.2.2", "base_url": "http://192.0.2.1:17995"}
    for method, path, kwargs in [
        ("GET", "/api/status", {}),
        ("POST", "/api/ask", {"json": {"question": "synthetic"}}),
        ("POST", "/api/upload", {"files": {"file": ("a.txt", b"synthetic")}}),
        ("GET", "/docs", {}),
    ]:
        assert request(mod.app, method, path, **remote, **kwargs).status_code == 401
        assert request(mod.app, method, path, headers={"Authorization": "Bearer incorrect"},
                       **remote, **kwargs).status_code == 401
    assert not calls
    for method, path, kwargs in [
        ("GET", "/api/status", {}),
        ("POST", "/api/ask", {"json": {"question": "synthetic"}}),
        ("POST", "/api/upload", {"files": {"file": ("a.txt", b"synthetic")}}),
    ]:
        assert request(mod.app, method, path, headers={"Authorization": f"Bearer {TOKEN}"},
                       **remote, **kwargs).status_code == 200
    assert len(calls) == 2


def test_cors_default_and_explicit_allowlist(monkeypatch):
    mod = load_api()
    assert "access-control-allow-origin" not in request(mod.app, "GET", "/api/status").headers
    monkeypatch.setenv("RAG_API_ALLOWED_ORIGINS", "https://example.invalid")
    mod = load_api()
    reply = request(mod.app, "GET", "/api/status", headers={"Origin": "https://example.invalid"})
    assert reply.status_code == 200
    assert reply.headers["access-control-allow-origin"] == "https://example.invalid"
    monkeypatch.setenv("RAG_API_ALLOWED_ORIGINS", "*")
    with pytest.raises(ValueError, match="exact HTTP"):
        load_api()
