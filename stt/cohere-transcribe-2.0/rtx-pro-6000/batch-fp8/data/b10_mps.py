"""Start CUDA MPS, then the preset's vLLM engines (``data/ct2_engines.py``), and watch both.

Cohere Transcribe 2.0 batch copy: taken from the Nano batch preset (model-registry #1815 @
cea0184f, stt/cohere-transcribe-2.0-nano/rtx-pro-6000/batch-bf16/data/b10_mps.py), with one
change, a fail-fast startup report. Before starting MPS, ``main()`` reads the GPU compute mode
and refuses anything but ``Default`` (MPS needs it; #1816's code only logged it). Any startup
failure (compute mode, MPS daemon, an engine not loading, no MPS server) logs one line
``[mps] compute_mode=<mode> engines_requested=<N> FAILED: <reason>`` and exits 1; there is no
one-engine fallback, so an arm that asked for N engines never silently measures one. A clean
start logs ``[mps] compute_mode=Default engines=<N> started``.

The Nano batch copy's own provenance follows. Batch preset copy (CT2_NUM_ENGINES above 1,
data/start.sh). Vendored from the Cohere Transcribe 2
realtime preset (model-registry #1816 @ 5a956e8,
stt/cohere-transcribe-2.0/rtx-pro-6000/realtime-bf16/packages/b10_mps.py), not from the Nano
realtime preset (#1817 @ 249d93c), whose copy lacks the control-daemon check below. What differs
from #1816's file, and only this: the server command comes from argv (data/start.sh passes
``python3 /app/data/ct2_engines.py -- <vllm serve flags>``) instead of ``python3 -m
baseten_stt.server``; readiness is vLLM's ``GET /health`` on port 8000 (``CT2_PORT``) instead
of baseten-stt's ``/health/ready`` on 9000; log lines name "the engines" instead of
baseten_stt.server; and ``B10_CUDA_MPS=0`` is refused here, since data/start.sh only runs this
file to put several engines under MPS. Everything else (MPS start, process group, readiness
gate, server-list check, ``Watch``) is #1816's code unchanged.

#1816's own provenance: vendored from the Qwen3-ASR unified preset on main
(stt/qwen3-asr-1.7b-streaming/unified/packages/b10_mps.py, model-registry #1460, with the #1263
re-review fixes: process-group stop, 30 s timeout on every MPS call, replica stop when an MPS
server dies).

What differs from main's copy, and only this: main's serving loop watches the child and the MPS
server pids but never the MPS control daemon, so a dead daemon leaves /health/ready green while
no new CUDA context can join MPS. Here ``DAEMON_CHECK_S``/``DAEMON_FAILS``, ``daemon_alive()``
and ``Watch`` add that check (step 4), and the serving loop in ``main()`` calls ``Watch.check``
in place of its inline checks, unchanged otherwise. main's copy is left as is; the Qwen3-ASR
preset gets the same fix separately.

baseten-stt 0.4.1 runs several server processes itself (``BASETEN_STT_PROCS``), each with its
own vLLM engine here; what it does not know about is CUDA MPS, which lets those engines'
kernels overlap instead of time-slicing the GPU:

1. ``B10_CUDA_MPS=1`` starts the MPS control daemon before any engine (idempotent across
   in-place restarts: a daemon already answering on the pipe directory is reused; every control
   call has a 30 s timeout). The GPU's compute mode is logged first; MPS needs ``Default``.
2. The engines' supervisor (argv) runs as a child in its own process group, with a
   parent-death signal, so the supervisor, its server processes and their vLLM EngineCores go
   down together.
3. Once ``/health`` answers (every engine listening: data/ct2_engines.py holds each engine's
   socket closed until all have loaded), the MPS daemon must report a server (engines that cannot reach
   the daemon silently fall back to time-slicing); otherwise the replica fails to start.
4. While serving, the child exiting, an MPS server pid disappearing, or the MPS control daemon
   failing ``DAEMON_FAILS`` checks in a row (one every ``DAEMON_CHECK_S``) stops the replica with a
   non-zero exit, so the platform restarts it. Without the daemon no new CUDA context can join MPS,
   so an engine that restarts its context, or a replica restarted in place, would fall back to
   time-slicing or fail while /health/ready stays green. The engines' processes and
   ``/health/ready`` outlive a dead MPS server while every session fails (model-registry #1311,
   fault runs on #1318), so this watch stays even though 0.4.0 fails a replica whose CUDA context
   broke after a session error (baseten-stt #66): an idle replica sees no session error.

An engine dying on its own exits its ``vllm serve`` process, and data/ct2_engines.py then stops
the rest and exits 3, which step 4 turns into a replica stop.

``B10_CUDA_MPS=0`` is refused (exit 1): one engine runs without this file.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

PORT = int(os.environ.get("CT2_PORT", "8000"))
READY_PATH = "/health"
#: Above data/ct2_engines.py's CT2_ENGINES_READY_TIMEOUT_S (1500 s), so the supervisor gives up
#: first and says why.
READY_TIMEOUT_S = 1800.0
MPS_CMD_TIMEOUT_S = 30.0
STOP_TIMEOUT_S = 45.0
#: How often the serving loop asks the MPS control daemon for its server list, and how many
#: failed answers in a row stop the replica (one slow answer is not a dead daemon).
DAEMON_CHECK_S = 10.0
DAEMON_FAILS = 2
MPS_PIPE_DIR = "/tmp/nvidia-mps"
MPS_LOG_DIR = "/tmp/nvidia-mps-log"


def log(msg: str) -> None:
    print(f"[b10_mps] {msg}", file=sys.stderr, flush=True)


def _flag_env(name: str) -> bool:
    raw = os.environ.get(name, "0")
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


try:
    _PRCTL = ctypes.CDLL("libc.so.6", use_errno=True).prctl
except OSError:  # not glibc Linux: no parent-death signal
    _PRCTL = None


def _die_with_parent() -> None:
    """``preexec_fn``: SIGKILL the child when this process dies (PR_SET_PDEATHSIG)."""
    if _PRCTL is not None:
        _PRCTL(1, signal.SIGKILL)


def _ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{READY_PATH}", timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _mps_query() -> tuple[bool, list[str]]:
    """(daemon reachable, MPS server pids) via ``get_server_list`` on the control pipe."""
    try:
        proc = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="get_server_list\n",
            capture_output=True,
            check=False,
            text=True,
            timeout=MPS_CMD_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"MPS control daemon did not answer within {MPS_CMD_TIMEOUT_S:.0f}s"
        ) from e
    except FileNotFoundError:
        return False, []
    return proc.returncode == 0, proc.stdout.split()


def gpu_compute_mode() -> str:
    """``nvidia-smi --query-gpu=compute_mode``, one value per GPU joined by commas."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_mode", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
            timeout=MPS_CMD_TIMEOUT_S,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return f"unknown ({type(e).__name__})"
    modes = [m.strip() for m in out.stdout.splitlines() if m.strip()]
    return ",".join(modes) if modes else f"unknown (nvidia-smi exit {out.returncode})"


def start_mps() -> None:
    """Start the CUDA MPS control daemon, or raise. Idempotent across container retries."""
    os.environ.setdefault("CUDA_MPS_PIPE_DIRECTORY", MPS_PIPE_DIR)
    os.environ.setdefault("CUDA_MPS_LOG_DIRECTORY", MPS_LOG_DIR)
    os.makedirs(os.environ["CUDA_MPS_PIPE_DIRECTORY"], exist_ok=True)
    os.makedirs(os.environ["CUDA_MPS_LOG_DIRECTORY"], exist_ok=True)
    binary = shutil.which("nvidia-cuda-mps-control")
    if binary is None:
        raise RuntimeError("B10_CUDA_MPS=1 but nvidia-cuda-mps-control is not on PATH")
    t0 = time.monotonic()
    if _mps_query()[0]:
        log(f"CUDA MPS control daemon already running (pipe {os.environ['CUDA_MPS_PIPE_DIRECTORY']})")
        return
    try:
        proc = subprocess.run(
            [binary, "-d"], check=False, capture_output=True, text=True, timeout=MPS_CMD_TIMEOUT_S
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"nvidia-cuda-mps-control -d timed out after {MPS_CMD_TIMEOUT_S:.0f}s") from e
    if proc.returncode != 0 and not _mps_query()[0]:
        raise RuntimeError(
            f"nvidia-cuda-mps-control -d failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    log(f"CUDA MPS control daemon started in {time.monotonic() - t0:.2f}s ({binary})")


def check_mps_clients() -> list[int]:
    """The MPS server pids; raises unless there is one, i.e. the engines really run under MPS."""
    servers = [int(p) for p in _mps_query()[1]]
    if not servers:
        raise RuntimeError(
            "B10_CUDA_MPS=1 but the MPS daemon reports no server: engines are not under MPS"
        )
    log(f"MPS server pids {servers}")
    return servers


def dead_pid(pids: list[int]) -> int | None:
    """The first of ``pids`` that has exited (gone, or a zombie nobody reaped yet), or None."""
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat") as f:
                state = f.read().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            return pid
        if state in ("Z", "X"):
            return pid
    return None


def stop_child(child: subprocess.Popen, sig: int = signal.SIGTERM, timeout_s: float = STOP_TIMEOUT_S) -> None:
    """Signal the child's process group (supervisor, servers, EngineCores), then SIGKILL it.

    baseten-stt's supervisor drains its servers on SIGTERM within
    BASETEN_STT_PROCS_SHUTDOWN_TIMEOUT_S (30 s); the group SIGKILL after ``timeout_s`` catches
    anything left, so no engine keeps holding GPU memory.
    """
    try:
        os.killpg(child.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        child.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        log(f"server {child.pid} still running after SIGKILL")


def daemon_alive() -> bool:
    """Whether the MPS control daemon answers ``get_server_list`` on its pipe."""
    try:
        return _mps_query()[0]
    except RuntimeError:  # no answer within MPS_CMD_TIMEOUT_S
        return False


class Watch:
    """The serving loop's checks. ``check`` returns why the replica must stop, or None."""

    def __init__(self, child: subprocess.Popen, mps_pids: list[int]) -> None:
        self.child = child
        self.mps_pids = mps_pids
        self.daemon_failures = 0
        self.next_daemon_check = 0.0

    def check(self, now: float) -> str | None:
        if self.child.poll() is not None:
            return f"the engines exited with {self.child.returncode}; stopping"
        # Engine processes and /health/ready outlive the MPS server; their CUDA contexts do not.
        pid = dead_pid(self.mps_pids)
        if pid is not None:
            return f"MPS server {pid} exited, taking every engine with it; stopping"
        # A dead control daemon leaves the running MPS server and /health/ready up, but no new
        # CUDA context can join MPS.
        if now >= self.next_daemon_check:
            self.next_daemon_check = now + DAEMON_CHECK_S
            if daemon_alive():
                self.daemon_failures = 0
            else:
                self.daemon_failures += 1
                if self.daemon_failures >= DAEMON_FAILS:
                    return (
                        f"MPS control daemon did not answer {self.daemon_failures} checks in a "
                        "row; stopping"
                    )
        return None


def engines_requested() -> str:
    """``CT2_NUM_ENGINES`` as set (validated by data/start.sh and data/ct2_engines.py)."""
    return os.environ.get("CT2_NUM_ENGINES", "1").strip() or "1"


def compute_mode_ok(mode: str) -> bool:
    """Whether every GPU reports ``Default`` compute mode (MPS refuses the others)."""
    modes = [m.strip() for m in mode.split(",")]
    return bool(modes) and all(m == "Default" for m in modes)


def report_failed(mode: str, reason: str) -> None:
    print(
        f"[mps] compute_mode={mode} engines_requested={engines_requested()} FAILED: {reason}",
        file=sys.stderr,
        flush=True,
    )


def main() -> None:
    server = sys.argv[1:]
    if not server:
        log("usage: b10_mps.py <server command...>")
        sys.exit(1)
    if not _flag_env("B10_CUDA_MPS"):
        log("B10_CUDA_MPS=0, but this launcher exists to run several engines under MPS; refusing")
        sys.exit(1)
    mode = gpu_compute_mode()
    log(f"GPU compute mode: {mode}")
    if not compute_mode_ok(mode):
        report_failed(mode, "GPU compute mode is not Default, so CUDA MPS cannot start")
        sys.exit(1)
    try:
        start_mps()
    except RuntimeError as e:
        log(str(e))
        report_failed(mode, f"MPS control daemon did not start: {e}")
        sys.exit(1)

    child = subprocess.Popen(
        server,
        start_new_session=True,
        preexec_fn=_die_with_parent,  # noqa: PLW1509 - single-threaded here; one libc call
    )
    stopping = False

    def stop(code: int, sig: int = signal.SIGTERM) -> None:
        nonlocal stopping
        if not stopping:  # a second SIGTERM during the stop's own wait must not restart it
            stopping = True
            stop_child(child, sig)
        sys.exit(code)

    signal.signal(signal.SIGTERM, lambda *_: stop(0))
    signal.signal(signal.SIGINT, lambda *_: stop(0))

    t0 = time.monotonic()
    while not _ready(PORT):
        if child.poll() is not None:
            log(f"the engines exited with {child.returncode} while loading")
            report_failed(mode, f"an engine did not start (engines exited with {child.returncode} while loading)")
            stop(1)
        if time.monotonic() - t0 > READY_TIMEOUT_S:
            log(f"the engines were not ready after {READY_TIMEOUT_S:.0f}s")
            report_failed(mode, f"the engines were not ready after {READY_TIMEOUT_S:.0f}s")
            stop(1)
        time.sleep(2)
    log(f"the engines were ready after {time.monotonic() - t0:.1f}s")
    try:
        mps_pids = check_mps_clients()
    except RuntimeError as e:
        log(str(e))
        report_failed(mode, str(e))
        stop(1)
    print(f"[mps] compute_mode={mode} engines={engines_requested()} started", file=sys.stderr, flush=True)

    watch = Watch(child, mps_pids)
    while True:
        reason = watch.check(time.monotonic())
        if reason is not None:
            log(reason)
            stop(1)
        time.sleep(2)


if __name__ == "__main__":
    main()
