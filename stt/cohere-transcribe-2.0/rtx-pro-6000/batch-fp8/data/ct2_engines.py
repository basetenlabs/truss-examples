"""Several ``vllm serve`` engines on one GPU behind port 8000 (``CT2_NUM_ENGINES`` above 1).

Cohere Transcribe 2.0 batch copy, unchanged from the Nano batch preset (model-registry #1815 @
cea0184f, stt/cohere-transcribe-2.0-nano/rtx-pro-6000/batch-bf16/data/ct2_engines.py) apart from
this paragraph.

Opt-in lever (CT2_NUM_ENGINES > 1, default off; Model Scout exec 8-11). data/start.sh runs this
under data/b10_mps.py, which starts CUDA MPS first, so the engines' kernels overlap instead of
time-slicing the GPU. One engine (the default) never runs this file.

The mechanism is the Cohere Transcribe 2 Nano realtime preset's (model-registry #1817 @ 249d93c,
stt/cohere-transcribe-2.0-nano/rtx-pro-6000/realtime-bf16), ported from baseten-stt's
multiprocess server (packages/baseten_stt/server/multiproc.py) and its Cohere engine factory
(packages/cohere_stt/engine.py) to vLLM's own OpenAI server, which this batch preset serves:

1. Supervisor (no ``--engine``): starts ``CT2_NUM_ENGINES`` engine processes, each its own
   ``vllm serve`` with its own API process, EngineCore and audio decode pool
   (``VLLM_MAX_AUDIO_PREPROCESS_WORKERS`` per engine). Any engine exiting stops the others and
   the supervisor exits 3 (multiproc.py ``EXIT_SERVER_DIED``), so data/b10_mps.py stops the
   replica and the platform restarts it; an engine is never restarted alone. SIGTERM/SIGINT pass
   to the engines, which drain as ``vllm serve`` does, and anything left after
   ``CT2_ENGINES_SHUTDOWN_TIMEOUT_S`` (30 s, multiproc.py's default) is killed.
2. Each engine's ``--gpu-memory-utilization`` is the replica-wide ``CT2_GPU_MEMORY_UTILIZATION``
   divided by the engine count (``engine_share``; #1817's ``STREAM_GPU_MEMORY_UTILIZATION`` 0.8
   and ``engine_share``, cohere_stt/engine.py:285-287): 0.4 each for two engines.
3. Engines start one after another: each holds ``ENGINE_INIT_LOCK`` from before vLLM loads the
   model until its server is about to listen (model load, memory profiling, CUDA graph
   capture), after NVML shows its share free (``await_free_memory``, cohere_stt/engine.py:59-66
   and 433-470, copied), so no engine's memory profiling counts another engine's load.
4. Every engine binds port 8000 with ``SO_REUSEPORT`` (multiproc.py step 3), so the kernel
   spreads new connections across them; a keep-alive connection stays on the engine that
   accepted it. vLLM's single-server path binds without it (launchers/api_server/entry.py:175,
   ``reuse_port=False``), so ``_patch_vllm`` passes ``reuse_port=True`` instead.
5. The engines wait for each other after loading and listen only then (multiproc.py step 3):
   each writes a marker in ``READY_DIR`` before uvicorn starts and waits until every engine has
   one, at most ``CT2_ENGINES_READY_TIMEOUT_S`` (1500 s, multiproc.py's default), so the first
   ``/health`` that answers comes from a loaded engine with every other about to listen. Past
   the timeout the engine exits and step 1 stops the replica.

What #1817 does and this does not: its engine lock is also held through a startup decode check
of the checkpoint's bundled clip; vLLM's server here has no such check, so the lock is released
when the server is built (after vLLM's own warm-up and CUDA graph capture).

Logs carry counts, sizes and engine indexes only.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time

ENGINES_ENV = "CT2_NUM_ENGINES"
MAX_ENGINES = 8
ENGINE_INIT_LOCK = "/tmp/ct2_engine_init.lock"
READY_DIR = "/tmp/ct2_engines_ready"
#: Under the lock, wait (up to this many seconds) until NVML reports this engine's share of the
#: device free, plus ENGINE_FREE_MARGIN_GIB, before vLLM profiles (#1817 cohere_stt/engine.py).
ENGINE_FREE_WAIT_S = float(os.environ.get("CT2_ENGINE_FREE_WAIT_S", "120"))
ENGINE_FREE_MARGIN_GIB = 1.0
READY_TIMEOUT_S = float(os.environ.get("CT2_ENGINES_READY_TIMEOUT_S", "1500"))
SHUTDOWN_TIMEOUT_S = float(os.environ.get("CT2_ENGINES_SHUTDOWN_TIMEOUT_S", "30"))
EXIT_ENGINE_DIED = 3


def log(msg: str) -> None:
    print(f"[ct2_engines] {msg}", file=sys.stderr, flush=True)


def engine_count(env: dict[str, str] | os._Environ[str] | None = None) -> int:
    env = os.environ if env is None else env
    raw = env.get(ENGINES_ENV, "1").strip() or "1"
    if not raw.isdigit() or not 1 <= int(raw) <= MAX_ENGINES:
        raise ValueError(f"{ENGINES_ENV} must be an integer from 1 to {MAX_ENGINES}, got {raw!r}")
    return int(raw)


def engine_share(total: float, engines: int) -> float:
    """One engine's gpu_memory_utilization when ``engines`` split ``total`` of the GPU."""
    if not 0 < total <= 1:
        raise ValueError(f"CT2_GPU_MEMORY_UTILIZATION must be in (0, 1], got {total}")
    return total if engines <= 1 else round(total / engines, 4)


def engine_args(vllm_args: list[str], share: float) -> list[str]:
    """``vllm_args`` with ``--gpu-memory-utilization`` set to ``share`` (added when absent)."""
    out = list(vllm_args)
    for i, arg in enumerate(out):
        if arg == "--gpu-memory-utilization":
            if i + 1 >= len(out):
                raise ValueError("--gpu-memory-utilization has no value")
            out[i + 1] = str(share)
            return out
        if arg.startswith("--gpu-memory-utilization="):
            out[i] = f"--gpu-memory-utilization={share}"
            return out
    return [*out, "--gpu-memory-utilization", str(share)]


def engine_command(index: int, vllm_args: list[str], numa_pin_args: str = "") -> list[str]:
    """One engine's argv; prefixed with ``numactl <args>`` when data/start.sh's opt-in NUMA pin
    (CT2_NUMA_PIN=1, data/ct2_numa.py) applied and exported ``CT2_NUMA_PIN_ARGS``."""
    cmd = [sys.executable, os.path.abspath(__file__), "--engine", str(index), "--", *vllm_args]
    pin = numa_pin_args.split()
    return ["numactl", *pin, *cmd] if pin else cmd


# --- supervisor -----------------------------------------------------------------------------

try:
    _PRCTL = ctypes.CDLL("libc.so.6", use_errno=True).prctl
except OSError:  # not glibc Linux: no parent-death signal
    _PRCTL = None


def _die_with_parent() -> None:
    """``preexec_fn``: SIGKILL the engine when the supervisor dies (PR_SET_PDEATHSIG)."""
    if _PRCTL is not None:
        _PRCTL(1, signal.SIGKILL)


def first_exited(procs: list[subprocess.Popen]) -> tuple[int, int] | None:
    """(index, return code) of the first engine that has exited, or None."""
    for i, proc in enumerate(procs):
        code = proc.poll()
        if code is not None:
            return i, code
    return None


def stop_all(procs: list[subprocess.Popen], timeout_s: float = SHUTDOWN_TIMEOUT_S) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
    deadline = time.monotonic() + timeout_s
    for proc in procs:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                log(f"engine pid {proc.pid} still running after SIGKILL")


def supervise(vllm_args: list[str]) -> None:
    engines = engine_count()
    total = float(os.environ.get("CT2_GPU_MEMORY_UTILIZATION", "0.8"))
    share = engine_share(total, engines)
    args = engine_args(vllm_args, share)
    shutil.rmtree(READY_DIR, ignore_errors=True)
    os.makedirs(READY_DIR)
    log(f"{engines} engines, gpu_memory_utilization {share} each ({total} replica-wide)")
    numa_pin = os.environ.get("CT2_NUMA_PIN_ARGS", "")
    if numa_pin:
        log(f"each engine runs under numactl {numa_pin}")
    procs = [
        subprocess.Popen(
            engine_command(i, args, numa_pin),
            preexec_fn=_die_with_parent,  # noqa: PLW1509 - one libc call before exec
        )
        for i in range(engines)
    ]
    stopping = False

    def stop(code: int) -> None:
        nonlocal stopping
        if not stopping:  # a second signal during the stop's own wait must not restart it
            stopping = True
            stop_all(procs)
        sys.exit(code)

    signal.signal(signal.SIGTERM, lambda *_: stop(0))
    signal.signal(signal.SIGINT, lambda *_: stop(0))
    while True:
        exited = first_exited(procs)
        if exited is not None:
            log(f"engine {exited[0]} exited with {exited[1]}; stopping every engine")
            stop(EXIT_ENGINE_DIED)
        time.sleep(1)


# --- one engine -----------------------------------------------------------------------------


def _device_memory() -> tuple[int, int] | None:
    """(free, total) bytes of GPU 0 from NVML, or None where NVML is unavailable. NVML, not
    torch: a torch CUDA call would open a CUDA context in this server process as well."""
    try:
        try:
            from vllm.third_party import pynvml
        except ImportError:
            import pynvml  # type: ignore[no-redef]
        pynvml.nvmlInit()
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
            return int(info.free), int(info.total)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 -- the gate is best effort; vLLM checks free memory itself
        return None


def await_free_memory(share, index, *, wait_s=None, poll_s=2.0, read=None, sleep=None) -> bool:
    """Block until ``share`` of the device plus ENGINE_FREE_MARGIN_GIB is free, at most
    ``wait_s`` seconds; True when it was. Logs sizes only."""
    read = read or _device_memory
    sleep = sleep or time.sleep
    wait_s = ENGINE_FREE_WAIT_S if wait_s is None else wait_s
    deadline = time.monotonic() + wait_s
    while True:
        mem = read()
        if mem is None:
            log(f"engine {index}: NVML unavailable, starting without the free-memory check")
            return False
        free, total = mem
        need = int(share * total + ENGINE_FREE_MARGIN_GIB * 2**30)
        if free >= need:
            log(f"engine {index}: {free / 2**30:.2f} GiB free of {total / 2**30:.2f} GiB (needs {need / 2**30:.2f} GiB)")
            return True
        if time.monotonic() >= deadline:
            log(f"engine {index}: only {free / 2**30:.2f} GiB free after {wait_s:.0f}s (needs {need / 2**30:.2f} GiB); starting anyway")
            return False
        sleep(poll_s)


def share_from_args(args: list[str]) -> float:
    for i, arg in enumerate(args):
        if arg == "--gpu-memory-utilization":
            return float(args[i + 1])
        if arg.startswith("--gpu-memory-utilization="):
            return float(arg.split("=", 1)[1])
    raise ValueError("no --gpu-memory-utilization in the engine's flags")


async def wait_for_peers(index: int, engines: int, timeout_s: float = READY_TIMEOUT_S, poll_s: float = 0.5) -> None:
    """Mark this engine loaded, then wait until every engine is (multiproc.py step 3)."""
    with open(os.path.join(READY_DIR, f"engine-{index}"), "w"):
        pass
    deadline = time.monotonic() + timeout_s
    while True:
        ready = len([n for n in os.listdir(READY_DIR) if n.startswith("engine-")])
        if ready >= engines:
            log(f"engine {index}: all {engines} engines loaded; listening")
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"engine {index}: {ready} of {engines} engines loaded after {timeout_s:.0f}s")
        await asyncio.sleep(poll_s)


def _patch_vllm(index: int, engines: int, release_lock) -> None:
    """SO_REUSEPORT on the server socket, and the lock release + peer barrier before listening.

    Both replace globals of vllm/entrypoints/launchers/api_server/entry.py (pinned image, vLLM
    5d531f7): ``run_server`` calls ``setup_server(args, reuse_port=False)`` (line 175) and
    ``build_and_serve`` calls ``serve_http`` (line 141), after the engine client is built.
    """
    from vllm.entrypoints.launchers.api_server import entry

    setup_server = entry.setup_server
    serve_http = entry.serve_http

    def setup_server_reuseport(args, *, reuse_port):
        return setup_server(args, reuse_port=True)

    async def serve_http_after_peers(*a, **kw):
        release_lock()
        await wait_for_peers(index, engines)
        return await serve_http(*a, **kw)

    entry.setup_server = setup_server_reuseport
    entry.serve_http = serve_http_after_peers


def run_engine(index: int, vllm_args: list[str]) -> None:
    import fcntl

    engines = engine_count()
    share = share_from_args(vllm_args)
    t_lock = time.monotonic()
    lock = open(ENGINE_INIT_LOCK, "w")  # noqa: SIM115 - released before serving, not at exit
    fcntl.flock(lock, fcntl.LOCK_EX)
    log(f"engine {index} of {engines} starting (waited {time.monotonic() - t_lock:.1f}s for the init lock), gpu_memory_utilization {share}")
    await_free_memory(share, index)

    def release_lock() -> None:
        if not lock.closed:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
            log(f"engine {index}: loaded after {time.monotonic() - t_lock:.1f}s; init lock released")

    _patch_vllm(index, engines, release_lock)
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = ["vllm", "serve", *vllm_args]
    vllm_main()


def main(argv: list[str]) -> None:
    if "--" not in argv:
        log("usage: ct2_engines.py [--engine N] -- <vllm serve args>")
        sys.exit(2)
    split = argv.index("--")
    own, vllm_args = argv[:split], argv[split + 1 :]
    if own[:1] == ["--engine"] and len(own) == 2:
        run_engine(int(own[1]), vllm_args)
    elif not own:
        try:
            supervise(vllm_args)
        except ValueError as e:
            log(str(e))
            sys.exit(1)
    else:
        log(f"unknown arguments {own}")
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
