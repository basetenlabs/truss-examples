"""Caller audio that is really a playlist, and audio URLs to internal addresses, are refused.

An HLS or ffconcat upload makes ffmpeg open the URLs inside it unless the decode pins its demuxers
and protocols; a remote audio_url must resolve to public addresses on every redirect hop.
"""

from __future__ import annotations

import asyncio
import base64
import shutil
import subprocess
from dataclasses import replace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vv_longform import audio, server
from vv_longform.config import Settings
from vv_longform.server import Proxy

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")

OFF = {"chunk_s": 0.0, "canonical_prompt": False, "max_tokens_per_s": None, "prep_parallel": False}


def _playlists(target: str) -> dict[str, bytes]:
    hls = f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{target}/seg.aac\n#EXT-X-ENDLIST\n".encode()
    return {
        "hls": hls,
        "id3-hls": b"ID3\x04\x00\x00\x00\x00\x00\x00" + hls,  # ffmpeg skips the ID3 tag before probing
        "ffconcat": f"ffconcat version 1.0\nfile '{target}/a.wav'\nfile 'file:///etc/passwd'\n".encode(),
    }


class Listener:
    """A local HTTP server standing in for an internal service: counts every request it gets."""

    def __init__(self):
        self.hits: list[str] = []

    async def handle(self, request: web.Request) -> web.Response:
        self.hits.append(request.path)
        return web.Response(body=b"\x00" * 64)

    async def start(self) -> TestServer:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self.handle)
        srv = TestServer(app)
        await srv.start_server()
        return srv


def test_magic_bytes_accept_audio_and_refuse_playlists():
    audio.check_audio_magic(audio.to_wav(__import__("numpy").zeros(160, dtype="int16"), 16000))
    audio.check_audio_magic(b"fLaC" + b"\x00" * 60)
    audio.check_audio_magic(b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 60)
    audio.check_audio_magic(b"ID3\x04\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00")
    for name, data in _playlists("http://127.0.0.1:9").items():
        with pytest.raises(ValueError):
            audio.check_audio_magic(data)
    with pytest.raises(ValueError):
        audio.check_audio_magic(b"just some text")


@needs_ffmpeg
def test_playlist_upload_is_refused_and_fetches_nothing(tmp_path):
    async def go():
        listener = Listener()
        srv = await listener.start()
        try:
            for name, data in _playlists(str(srv.make_url("")).rstrip("/")).items():
                with pytest.raises(audio.AudioError):
                    await audio.decode(data)
                # The decode itself is restricted, not only the magic-byte check in front of it.
                path = tmp_path / f"{name}.m3u8"
                path.write_bytes(data)
                with pytest.raises(audio.AudioError):
                    await asyncio.get_running_loop().run_in_executor(None, audio._decode_file, str(path), 16000)
                assert audio.probe_duration_s(str(path)) is None
            assert listener.hits == []
        finally:
            await srv.close()

    asyncio.run(go())


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:9/a.wav", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/a.wav",
    "http://[::ffff:127.0.0.1]/a.wav",
])
def test_private_audio_url_is_refused(url):
    async def go():
        proxy = Proxy(replace(Settings(), upstream="http://127.0.0.1:9", **OFF))
        await proxy.start(web.Application())
        try:
            with pytest.raises(audio.AudioError, match="not a public address"):
                await proxy._fetch(url)
        finally:
            await proxy.stop(web.Application())

    asyncio.run(go())


def test_non_http_audio_url_is_refused():
    async def go():
        proxy = Proxy(replace(Settings(), upstream="http://127.0.0.1:9", **OFF))
        for url in ("file:///etc/passwd", "file:///app/data/start.sh", "ftp://example.com/a.wav"):
            with pytest.raises(audio.AudioError):
                await proxy._load(url, need_pcm=False)
        hls = "data:audio/wav;base64," + base64.b64encode(_playlists("http://127.0.0.1:9")["id3-hls"]).decode()
        with pytest.raises(audio.AudioError):
            await proxy._load(hls, need_pcm=False)

    asyncio.run(go())


def test_redirects_are_checked_hop_by_hop(monkeypatch):
    # Treat the test server's 127.0.0.1 as public so the first hop is fetched.
    monkeypatch.setattr(server, "_is_public", lambda addr: addr == "127.0.0.1")

    async def redirect(request):
        raise web.HTTPFound(request.query.get("to", "/redirect"))  # no target: a redirect loop

    async def ok(request):
        return web.Response(body=b"RIFF")

    async def go():
        app = web.Application()
        app.router.add_get("/redirect", redirect)
        app.router.add_get("/ok", ok)
        srv = TestServer(app)
        await srv.start_server()
        proxy = Proxy(replace(Settings(), upstream="http://127.0.0.1:9", **OFF))
        await proxy.start(web.Application())
        base = str(srv.make_url("")).rstrip("/")
        try:
            assert await proxy._fetch(f"{base}/redirect?to={base}/ok") == b"RIFF"
            for to in ("http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/a.wav", "file:///etc/passwd"):
                with pytest.raises(audio.AudioError):
                    await proxy._fetch(f"{base}/redirect?to={to}")
            with pytest.raises(audio.AudioError, match="redirected more than"):
                await proxy._fetch(f"{base}/redirect")
        finally:
            await proxy.stop(web.Application())
            await srv.close()

    asyncio.run(go())


def test_vllm_never_fetches_or_reads_audio_itself():
    from pathlib import Path

    start = (Path(__file__).resolve().parents[3] / "data" / "start.sh").read_text()
    assert "--allowed-local-media-path" not in start
    assert "--allowed-media-domains audio-urls-disabled.invalid" in start
    assert subprocess.run(["bash", "-n", "-c", start]).returncode == 0


@needs_ffmpeg
def test_inline_flac_is_decoded_here_not_passed_to_vllm(tmp_path):
    # Only WAV goes to vLLM undecoded: the FLAC magic bytes alone do not pin what the plugin's
    # unrestricted ffmpeg would probe.
    import numpy as np

    wav = tmp_path / "a.wav"
    wav.write_bytes(audio.to_wav(np.zeros(16000, dtype="int16"), 16000))
    flac = tmp_path / "a.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), str(flac)], check=True)
    uri = "data:audio/flac;base64," + base64.b64encode(flac.read_bytes()).decode()

    async def go():
        proxy = Proxy(replace(Settings(), upstream="http://127.0.0.1:9", **OFF))
        new_url, _, _ = await proxy._load(uri, need_pcm=False)
        assert new_url is not None and new_url.startswith("data:audio/wav;base64,")

    asyncio.run(go())


def test_sdp_polyglot_is_refused():
    poly = b"\xff\xfb\nv=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\nm=audio 9 RTP/AVP 0\n"
    with pytest.raises(audio.AudioError):
        asyncio.run(audio.decode(poly))
