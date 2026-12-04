"""Caller audio for this preset: playlists never reach a decoder that could open their URLs, and
audio URLs reach public addresses only.

HLS (also behind ID3v2 tags), ffconcat and an MPEG/SDP polyglot are refused by the magic-byte
check and by the restricted ffmpeg/ffprobe input options on their own (no sniff in
front); a local listener sees no request. Private, link-local and file:// audio URLs are refused, redirects to them too, and a DNS answer that changes after the check is never used. No GPU or network; ffmpeg checks skip without
ffmpeg.
"""

from __future__ import annotations

import http.server
import importlib.util
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("nemotron3_diarized_tx_model_caller_audio", ROOT / "model/model.py")
MOD = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = MOD
_spec.loader.exec_module(MOD)
MAGIC = MOD._check_audio_magic
FFMPEG_ARGS, PROTOCOL = MOD._ffmpeg_input_args, "file"
URL_CHECK = MOD._check_public_audio_url
GUARD_MOD = MOD


def FETCH(url):
    return MOD._fetch_public_audio_url(url, timeout=10)

HITS: list[str] = []


class _Listener(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/redirect"):
            self.send_response(302)
            self.send_header("Location", self.path.split("to=", 1)[1])
            self.end_headers()
            return
        if self.path.startswith("/ok.wav"):
            body = b"RIFF\x24\x00\x00\x00WAVE"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        HITS.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"\x00" * 64)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def port():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Listener)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


@pytest.fixture(autouse=True)
def _clear_hits():
    HITS.clear()


def _hls(target: str) -> bytes:
    return f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{target}\n#EXT-X-ENDLIST\n".encode()


_ID3 = b"ID3\x04\x00\x00\x00\x00\x00\x00"


def _bad(port: int) -> dict[str, bytes]:
    base = f"http://127.0.0.1:{port}"
    return {
        "hls-http": _hls(f"{base}/seg.aac"),
        "hls-file": _hls("file:///etc/passwd"),
        "id3-hls": _ID3 + _hls(f"{base}/id3-seg.aac"),
        "stacked-id3-hls": _ID3 * 2 + b"\x00" * 32 + _hls(f"{base}/stacked-seg.aac"),
        "ffconcat": f"ffconcat version 1.0\nfile '{base}/concat.wav'\nfile 'file:///etc/passwd'\n".encode(),
        # MPEG frame sync, then an SDP body: an unrestricted open probes it as sdp and binds UDP
        "sdp-polyglot": b"\xff\xfb\nv=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\nm=audio 9 RTP/AVP 0\n",
    }


BAD_NAMES = list(_bad(0))
_needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                   reason="ffmpeg/ffprobe not installed")


@pytest.mark.parametrize("name", BAD_NAMES)
def test_magic_check_refuses_playlists(port, name):
    # the polyglot passes the sniff by design (MPEG sync); the restricted open refuses it
    if name == "sdp-polyglot":
        pytest.skip("refused by the restricted decode, not the sniff")
    with pytest.raises(ValueError):
        MAGIC(_bad(port)[name])


@_needs_ffmpeg
@pytest.mark.parametrize("name", BAD_NAMES)
def test_restricted_ffmpeg_and_ffprobe_refuse_without_the_sniff(tmp_path, port, name):
    path = tmp_path / "in.m3u8"
    data = _bad(port)[name]
    path.write_bytes(data)
    if PROTOCOL == "pipe":
        dec = subprocess.run(["ffmpeg", "-v", "error", *FFMPEG_ARGS("pipe"), "-i", "pipe:0", "-f", "s16le", "-"],
                             input=data, capture_output=True, timeout=30, check=False)
    else:
        dec = subprocess.run(["ffmpeg", "-v", "error", *FFMPEG_ARGS("file"), "-i", str(path), "-f", "s16le", "-"],
                             capture_output=True, timeout=30, check=False)
    probe = subprocess.run(["ffprobe", "-v", "error", *FFMPEG_ARGS("file"), str(path)], capture_output=True,
                           timeout=30, check=False)
    assert dec.returncode != 0 and not dec.stdout
    assert probe.returncode != 0
    assert HITS == []


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/a.wav", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/a.wav",
    "file:///etc/passwd", "http://localhost/a.wav", "http://[::ffff:127.0.0.1]/a.wav",
])
def test_private_audio_url_is_refused(url):
    with pytest.raises(ValueError):
        URL_CHECK(url)


@pytest.fixture
def loopback_public(monkeypatch):
    """The local listener stands in for a public host; every other private address stays refused."""
    real = GUARD_MOD._is_public_ip
    monkeypatch.setattr(GUARD_MOD, "_is_public_ip", lambda addr: addr == "127.0.0.1" or real(addr))


@pytest.mark.parametrize("to", ["http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/a.wav", "file:///etc/passwd"])
def test_redirect_to_a_private_address_is_refused(port, loopback_public, to):
    with pytest.raises(Exception):  # noqa: B017 - ValueError or the fetch's HTTP error
        FETCH(f"http://127.0.0.1:{port}/redirect?to={to}")
    assert HITS == []


def test_dns_rebinding_connects_to_the_checked_address(port, loopback_public, monkeypatch):
    """``rebind.test`` answers 127.0.0.1 first and 169.254.169.254 afterwards: one lookup, and the
    connection goes to the address that was checked."""
    real = socket.getaddrinfo
    calls = []

    def rebinding(host, *args, **kwargs):
        if host != "rebind.test":
            return real(host, *args, **kwargs)
        calls.append(host)
        ip = "127.0.0.1" if len(calls) == 1 else "169.254.169.254"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    monkeypatch.setattr(socket, "getaddrinfo", rebinding)
    assert bytes(FETCH(f"http://rebind.test:{port}/ok.wav")).startswith(b"RIFF")
    assert len(calls) == 1
