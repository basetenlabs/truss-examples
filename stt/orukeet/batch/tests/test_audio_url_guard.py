"""Caller audio URLs: public addresses only, and the fetch connects to the address it checked, so a
DNS answer that changes between the check and the connect (rebinding) is never used, and no
cookie from one audio host is ever sent to another."""

from __future__ import annotations

import http.server
import importlib.util
import socket
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("prometheus_client")
httpx = pytest.importorskip("httpx")
_PATH = Path(__file__).resolve().parents[1] / "model" / "model.py"
_spec = importlib.util.spec_from_file_location("model_url_guard_under_test", _PATH)
MOD = importlib.util.module_from_spec(_spec)


def _load_without_leaving_metrics():
    """Import model.py, then drop the metrics it registered so other test modules can import it."""
    from prometheus_client import REGISTRY

    before = set(REGISTRY._collector_to_names)
    for collector in list(before):  # metrics an earlier import left behind
        if any(n.startswith("parakeet_") for n in REGISTRY._collector_to_names.get(collector, ())):
            REGISTRY.unregister(collector)
    before = set(REGISTRY._collector_to_names)
    _spec.loader.exec_module(MOD)
    for collector in set(REGISTRY._collector_to_names) - before:
        REGISTRY.unregister(collector)


_load_without_leaving_metrics()


class _Self:  # as Model.load() builds self._http
    _http = MOD._refuse_cookies(
        httpx.Client(timeout=10, follow_redirects=False, trust_env=False, transport=MOD._public_only_transport())
    )


def FETCH(url):
    return bytes(MOD.Model._decode_audio_input(_Self(), {"audio_url": url}))


class _Audio(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/redirect"):
            self.send_response(302)
            self.send_header("Location", self.path.split("to=", 1)[1])
            self.end_headers()
            return
        body = b"RIFF" + self.headers.get("Host", "").encode()
        if not self.path.startswith("/set-cookie"):
            body += b" cookie=" + self.headers.get("Cookie", "").encode()
        self.send_response(200)
        if self.path.startswith("/set-cookie"):
            self.send_header("Set-Cookie", "session=secret; Path=/")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Audio)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


@pytest.fixture
def rebinding(monkeypatch, server):
    """``rebind.test`` resolves to the local server (treated as public) on the first lookup and to
    169.254.169.254 on every later one, as a DNS-rebinding attacker's zone would."""
    real = socket.getaddrinfo
    calls = []

    def fake(host, *args, **kwargs):
        if host != "rebind.test":
            return real(host, *args, **kwargs)
        calls.append(host)
        ip = "127.0.0.1" if len(calls) == 1 else "169.254.169.254"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, server))]

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.setattr(MOD, "_is_public_ip", lambda addr: addr == "127.0.0.1")
    return calls


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/a.wav", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/a.wav",
    "http://[::ffff:127.0.0.1]/a.wav", "file:///etc/passwd", "ftp://example.com/a.wav",
])
def test_private_or_non_http_audio_url_is_refused(url):
    with pytest.raises(ValueError):
        MOD._check_public_audio_url(url)


def test_fetch_connects_to_the_checked_address(rebinding, server):
    # One lookup, and the request reaches the checked address with the original Host header:
    # the later 169.254.169.254 answer is never used.
    assert FETCH(f"http://rebind.test:{server}/a.wav?sig=1").startswith(f"RIFFrebind.test:{server} ".encode())
    assert rebinding == ["rebind.test"]


def test_fetch_does_not_follow_redirects(monkeypatch, server):
    monkeypatch.setattr(MOD, "_is_public_ip", lambda addr: addr == "127.0.0.1")
    for to in ("http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/a.wav", "file:///etc/passwd"):
        with pytest.raises(Exception):
            FETCH(f"http://127.0.0.1:{server}/redirect?to={to}")


def test_cookies_from_one_audio_host_are_never_sent(monkeypatch, server):
    # Two hostnames on one address: the first answers with a host-only Set-Cookie; neither a
    # request to the second host nor a repeat to the first may carry it.
    real = socket.getaddrinfo

    def fake(host, *args, **kwargs):
        if host in ("cookie-a.test", "cookie-b.test"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", server))]
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.setattr(MOD, "_is_public_ip", lambda addr: addr == "127.0.0.1")
    FETCH(f"http://cookie-a.test:{server}/set-cookie")
    assert FETCH(f"http://cookie-b.test:{server}/a.wav").endswith(b"cookie=")
    assert FETCH(f"http://cookie-a.test:{server}/a.wav").endswith(b"cookie=")
