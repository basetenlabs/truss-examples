"""Copied unchanged from the Nano batch preset (model-registry #1815 @ cea0184f).

data/ct2_engines.py: engine count, memory share, flag rewrite, supervision and the barrier.

Run by hand from the preset directory: ``PYTHONPATH=data python3 -m pytest tests``. No GPU or vLLM.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys

import ct2_engines
import pytest


def test_engine_count_default_and_bounds() -> None:
    assert ct2_engines.engine_count({}) == 1
    assert ct2_engines.engine_count({"CT2_NUM_ENGINES": "2"}) == 2
    for bad in ("0", "9", "two", "-1", "1.5"):
        with pytest.raises(ValueError):
            ct2_engines.engine_count({"CT2_NUM_ENGINES": bad})


def test_engine_share_follows_1817() -> None:
    assert ct2_engines.engine_share(0.8, 2) == 0.4
    assert ct2_engines.engine_share(0.8, 4) == 0.2  # #1817's four engines at 0.2 each
    assert ct2_engines.engine_share(0.9, 1) == 0.9
    with pytest.raises(ValueError):
        ct2_engines.engine_share(1.2, 2)


def test_engine_args_replace_or_add_the_share() -> None:
    base = ["/m", "--max-num-seqs", "1024", "--gpu-memory-utilization", "0.9", "--prefill-schedule-interval", "4"]
    out = ct2_engines.engine_args(base, 0.4)
    assert out == ["/m", "--max-num-seqs", "1024", "--gpu-memory-utilization", "0.4", "--prefill-schedule-interval", "4"]
    assert ct2_engines.engine_args(["/m", "--gpu-memory-utilization=0.9"], 0.4) == ["/m", "--gpu-memory-utilization=0.4"]
    assert ct2_engines.engine_args(["/m"], 0.4) == ["/m", "--gpu-memory-utilization", "0.4"]
    assert ct2_engines.share_from_args(out) == 0.4


def test_first_exited_names_the_dead_engine() -> None:
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    dead = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"])
    dead.wait()
    try:
        assert ct2_engines.first_exited([alive, dead]) == (1, 7)
    finally:
        ct2_engines.stop_all([alive], timeout_s=5)
    assert alive.poll() is not None


def test_barrier_waits_for_every_engine(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ct2_engines, "READY_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="1 of 2 engines loaded"):
        asyncio.run(ct2_engines.wait_for_peers(0, 2, timeout_s=0.2, poll_s=0.05))
    asyncio.run(ct2_engines.wait_for_peers(1, 2, timeout_s=1, poll_s=0.05))


def test_free_memory_gate() -> None:
    gib = 2**30
    reads = iter([(10 * gib, 100 * gib), (50 * gib, 100 * gib)])
    assert ct2_engines.await_free_memory(0.4, 1, wait_s=5, read=lambda: next(reads), sleep=lambda s: None)
    assert not ct2_engines.await_free_memory(0.4, 1, wait_s=0, read=lambda: (1 * gib, 100 * gib), sleep=lambda s: None)
    assert not ct2_engines.await_free_memory(0.4, 1, read=lambda: None)


def test_supervisor_rejects_a_bad_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CT2_NUM_ENGINES", "12")
    with pytest.raises(SystemExit) as e:
        ct2_engines.main(["--", "/m"])
    assert e.value.code == 1
