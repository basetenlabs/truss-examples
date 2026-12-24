"""SharedSidecar: one engine sidecar for several baseten-stt server processes.

The sidecar script is a stand-in that serves /health on a free port, so these run without vLLM.
"""

from __future__ import annotations

import socket
import sys
import textwrap
import time

import pytest
from nemotron_stt import engine


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_sidecar(tmp_path, monkeypatch):
    """Point the module (and the spawned sidecar process, through the environment) at a script
    that serves /health, after ``delay`` seconds, or exits with ``code``. ``ignore_sigterm``:
    the server ignores SIGTERM. ``as_child``: it does, under a script that stops on SIGTERM and
    leaves it behind, as a ``vllm serve`` whose engine process outlives it would."""

    def make(
        *, delay: float = 0.0, code: int | None = None, ignore_sigterm: bool = False, as_child: bool = False
    ) -> str:
        port = _free_port()
        server = textwrap.dedent(
            f"""
            import http.server, signal, time
            if {ignore_sigterm or as_child}:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep({delay})
            class H(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200); self.end_headers()
                def log_message(self, *a):
                    pass
            http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
            """
        )
        (tmp_path / "server.py").write_text(server)
        body = f"exit {code}\n" if code is not None else f'exec "{sys.executable}" "{tmp_path / "server.py"}"\n'
        if as_child:
            body = f'"{sys.executable}" "{tmp_path / "server.py"}" &\ntrap "exit 0" TERM\nwait\n'
        script = tmp_path / "start_vllm.sh"
        script.write_text(body)
        url = f"http://127.0.0.1:{port}"
        monkeypatch.setenv("NEMOTRON_SIDECAR_SCRIPT", str(script))
        monkeypatch.setenv("NEMOTRON_SIDECAR_PORT", str(port))
        monkeypatch.setattr(engine, "SIDECAR_SCRIPT", str(script))
        monkeypatch.setattr(engine, "SIDECAR_URL", url)
        monkeypatch.setattr(engine, "WARMUP", False)
        return url

    return make


def test_one_sidecar_for_every_server(fake_sidecar):
    url = fake_sidecar(delay=0.5)
    shared = engine.shared_sidecar(3, None)
    try:
        assert shared.clients == [url] * 3
        assert len(shared.sentinels()) == 1
        shared.wait_ready(30)
        assert shared._proc.is_alive()
    finally:
        shared.shutdown(10)
    assert not shared._proc.is_alive()


def test_sidecar_that_exits_fails_wait_ready(fake_sidecar):
    fake_sidecar(code=3)
    shared = engine.shared_sidecar(2, None)
    try:
        with pytest.raises(RuntimeError, match="exited with code"):
            shared.wait_ready(30)
    finally:
        shared.shutdown(5)


def _assert_stops_listening(url: str) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])), timeout=1).close()
        except OSError:
            return
        time.sleep(0.2)
    pytest.fail("the sidecar still listens after shutdown")


def test_shutdown_stops_the_engine_process(fake_sidecar):
    url = fake_sidecar()
    shared = engine.shared_sidecar(2, None)
    shared.wait_ready(30)
    shared.shutdown(10)
    _assert_stops_listening(url)


@pytest.mark.parametrize("how", ["ignore_sigterm", "as_child"])
def test_shutdown_kills_a_sidecar_that_outlives_sigterm(fake_sidecar, how):
    """No engine process may survive shutdown: it would keep the GPU memory and the port."""
    url = fake_sidecar(**{how: True})
    shared = engine.shared_sidecar(2, None)
    shared.wait_ready(30)
    shared.shutdown(1)
    assert not shared._proc.is_alive()
    _assert_stops_listening(url)


def test_shutdown_kills_the_sidecar_after_its_wrapper_died(fake_sidecar):
    url = fake_sidecar()
    shared = engine.shared_sidecar(2, None)
    shared.wait_ready(30)
    shared._proc.kill()
    shared._proc.join(10)
    shared.shutdown(1)
    _assert_stops_listening(url)


def test_server_process_attaches_without_starting_a_sidecar(monkeypatch):
    from baseten_stt.server import multiproc

    context = multiproc.ProcessContext(index=1, count=3, engine_client=engine.SIDECAR_URL)
    monkeypatch.setattr(multiproc, "process_context", lambda: context)

    def no_popen(*_a, **_k):
        raise AssertionError("a server process sharing the sidecar must not start one")

    monkeypatch.setattr(engine.subprocess, "Popen", no_popen)
    backend = engine.build()
    assert backend is not None


def test_idle_connections_expire_before_the_sidecar_closes_them():
    client = engine._client()
    try:
        assert client._transport._pool._keepalive_expiry == 2.0
    finally:
        import asyncio

        asyncio.run(client.aclose())
