"""check_caller_audio (data/b10_decode.py), the gate in front of torchcodec on every upload.

Playlists (HLS, HLS behind ID3v2 tags, ffconcat) and an MPEG/SDP polyglot are refused, both by
the full gate and by the restricted open alone (no magic-byte sniff in front), and a local
listener sees no request. Supported containers pass. The ctypes open and the PyAV fallback give
the same verdicts. No GPU, torch or network: needs PyAV, and ffmpeg for the encoded samples.
"""

from __future__ import annotations

import http.server
import importlib.util
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

pytest.importorskip("av")
_PATH = Path(__file__).resolve().parents[1] / "data" / "b10_decode.py"
_spec = importlib.util.spec_from_file_location(f"b10_decode_gate_{abs(hash(str(_PATH)))}", _PATH)
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)


HITS: list[str] = []


class _Listener(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        HITS.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"\x00" * 64)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def base():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Listener)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def _clear_hits():
    HITS.clear()


def _hls(target: str) -> bytes:
    return f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{target}\n#EXT-X-ENDLIST\n".encode()


_ID3 = b"ID3\x04\x00\x00\x00\x00\x00\x00"


def _bad(base: str) -> dict[str, bytes]:
    return {
        "hls-http": _hls(f"{base}/seg.aac"),
        "hls-file": _hls("file:///etc/passwd"),
        "id3-hls": _ID3 + _hls(f"{base}/id3-seg.aac"),
        "stacked-id3-hls": _ID3 * 2 + b"\x00" * 32 + _hls(f"{base}/stacked-seg.aac"),
        "ffconcat": f"ffconcat version 1.0\nfile '{base}/concat.wav'\nfile 'file:///etc/passwd'\n".encode(),
        # MPEG frame sync, then an SDP body: a bare av.open() probes it as sdp and binds UDP
        "sdp-polyglot": b"\xff\xfb\nv=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\nm=audio 9 RTP/AVP 0\n",
        "text": b"hello world\n" * 10,
        "empty": b"",
    }


BAD_NAMES = list(_bad("http://x").keys())


@pytest.mark.parametrize("name", BAD_NAMES)
def test_gate_refuses(base, name):
    with pytest.raises(ValueError):
        bd.check_caller_audio(_bad(base)[name])
    assert HITS == []


@pytest.mark.parametrize("name", BAD_NAMES)
@pytest.mark.parametrize("open_", ["ctypes", "pyav"])
def test_restricted_open_alone_refuses(base, name, open_):
    """The restricted open is a gate on its own: no magic-byte sniff in front of it."""
    if open_ == "ctypes":
        probe = bd._avformat_probe()
        if probe is None:
            pytest.skip("PyAV without bundled libavformat: the gate uses the PyAV open")
        reason = probe.refusal(_bad(base)[name])
    else:
        reason = bd._refusal_pyav(_bad(base)[name])
    assert reason is not None
    assert HITS == []


#: sample name -> (file extension, ffmpeg output args)
_ENC = {
    "wav": ("wav", []), "wav16k": ("wav", ["-ac", "1", "-ar", "16000"]), "mp3": ("mp3", []),
    "flac": ("flac", []), "vorbis": ("ogg", ["-c:a", "libvorbis"]), "opus": ("ogg", ["-c:a", "libopus"]),
    "m4a": ("m4a", ["-c:a", "aac"]), "webm": ("webm", ["-c:a", "libopus"]), "aac": ("aac", ["-c:a", "aac", "-f", "adts"]),
    "aiff": ("aiff", []), "caf": ("caf", []), "mkv": ("mkv", ["-c:a", "pcm_s16le"]),
}


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    d = tmp_path_factory.mktemp("samples")
    src = d / "src.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=2:r=44100", str(src)], check=True)
    out = {}
    for name, (ext, args) in _ENC.items():
        path = d / f"{name}.{ext}"
        if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *args, str(path)], check=False).returncode == 0:
            out[name] = path.read_bytes()
    # an MP3 behind two stacked ID3v2 tags and zero padding
    bare = d / "bare.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-id3v2_version", "0", str(bare)], check=True)
    tag = b"ID3\x04\x00\x00\x00\x00\x01\x00" + b"\x00" * 128
    out["mp3-stacked-id3"] = tag + tag + b"\x00" * 300 + bare.read_bytes()
    return out


@pytest.mark.parametrize("name", [*_ENC, "mp3-stacked-id3"])
def test_supported_audio_passes(samples, name):
    if name not in samples:
        pytest.skip(f"this ffmpeg cannot encode {name}")
    bd.check_caller_audio(samples[name])


@pytest.mark.parametrize("name", list(_ENC))
def test_ctypes_and_pyav_opens_agree(samples, name):
    probe = bd._avformat_probe()
    if probe is None or name not in samples:
        pytest.skip("no ctypes probe here, or no sample")
    assert probe.refusal(samples[name]) == bd._refusal_pyav(samples[name]) is None


def test_audio_free_container_is_refused(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    path = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=1:s=32x32", "-c:v", "mpeg4", str(path)],
                   check=True)
    with pytest.raises(ValueError, match="No audio stream"):
        bd.check_caller_audio(path.read_bytes())


def test_large_upload_takes_the_releasing_write(samples):
    """Over _PROBE_INLINE_WRITE_MAX the memfd copy releases the GIL; the verdict is the same."""
    if "wav16k" not in samples:
        pytest.skip("no sample")
    wav = samples["wav16k"]
    big = wav + b"\x00" * (bd._PROBE_INLINE_WRITE_MAX + 1)  # trailing bytes past the data chunk
    bd.check_caller_audio(big)
