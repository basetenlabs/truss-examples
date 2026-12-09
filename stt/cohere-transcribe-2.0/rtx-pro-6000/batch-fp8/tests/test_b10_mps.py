"""The MPS supervisor's serving-loop checks (data/b10_mps.py ``Watch``).

Taken from the Nano batch preset (model-registry #1815 @ cea0184f), itself vendored from #1816
(tests/test_b10_mps.py @ 5a956e8); the compute-mode tests at the end are new here, and the MPS
start failure test stubs a Default compute mode. Run by hand from the preset directory:
``PYTHONPATH=data python3 -m pytest tests``. No MPS or GPU: the control-pipe query, the pid
check and the child process are stubs.
"""

from __future__ import annotations

import b10_mps
import pytest


class Child:
    def __init__(self, returncode: int | None = None) -> None:
        self.returncode = returncode

    def poll(self) -> int | None:
        return self.returncode


@pytest.fixture
def daemon(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Answers the next control-pipe queries in order: True (up), False (down) or an exception."""
    answers: list[object] = []

    def query() -> tuple[bool, list[str]]:
        answer = answers.pop(0) if answers else True
        if isinstance(answer, Exception):
            raise answer
        return bool(answer), ["101"] if answer else []

    monkeypatch.setattr(b10_mps, "_mps_query", query)
    monkeypatch.setattr(b10_mps, "dead_pid", lambda pids: None)
    return answers


def test_healthy_daemon_keeps_serving(daemon: list[object]) -> None:
    watch = b10_mps.Watch(Child(), [101])
    assert all(watch.check(t * b10_mps.DAEMON_CHECK_S) is None for t in range(5))


def test_dead_daemon_stops_the_replica(daemon: list[object]) -> None:
    daemon.extend([False, False])
    watch = b10_mps.Watch(Child(), [101])
    assert watch.check(0.0) is None  # one failed answer is tolerated
    reason = watch.check(b10_mps.DAEMON_CHECK_S)
    assert reason is not None and "control daemon" in reason


def test_daemon_timeout_counts_as_a_failure(daemon: list[object]) -> None:
    daemon.extend([RuntimeError("no answer"), RuntimeError("no answer")])
    watch = b10_mps.Watch(Child(), [101])
    assert watch.check(0.0) is None
    assert watch.check(b10_mps.DAEMON_CHECK_S) is not None


def test_one_recovered_answer_resets_the_count(daemon: list[object]) -> None:
    daemon.extend([False, True, False])
    watch = b10_mps.Watch(Child(), [101])
    for i in range(3):
        assert watch.check(i * b10_mps.DAEMON_CHECK_S) is None


def test_daemon_is_queried_once_per_interval(daemon: list[object]) -> None:
    daemon.extend([False, False])
    watch = b10_mps.Watch(Child(), [101])
    assert watch.check(0.0) is None
    # Loop ticks inside the interval do not query again, so they cannot reach DAEMON_FAILS.
    assert watch.check(2.0) is None
    assert watch.check(4.0) is None
    assert len(daemon) == 1


def test_dead_mps_server_stops_the_replica(daemon: list[object], monkeypatch) -> None:
    monkeypatch.setattr(b10_mps, "dead_pid", lambda pids: pids[0])
    reason = b10_mps.Watch(Child(), [101]).check(0.0)
    assert reason is not None and "MPS server 101 exited" in reason


def test_exited_server_stops_the_replica(daemon: list[object]) -> None:
    reason = b10_mps.Watch(Child(returncode=3), [101]).check(0.0)
    assert reason is not None and "exited with 3" in reason



def test_refuses_to_run_without_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("B10_CUDA_MPS", "0")
    monkeypatch.setattr(b10_mps.sys, "argv", ["b10_mps.py", "true"])
    with pytest.raises(SystemExit) as e:
        b10_mps.main()
    assert e.value.code == 1


def test_mps_start_failure_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> None:
        raise RuntimeError("nvidia-cuda-mps-control -d failed (1): no GPU")

    monkeypatch.setenv("B10_CUDA_MPS", "1")
    monkeypatch.setattr(b10_mps.sys, "argv", ["b10_mps.py", "true"])
    monkeypatch.setattr(b10_mps, "gpu_compute_mode", lambda: "Default")
    monkeypatch.setattr(b10_mps, "start_mps", fail)
    with pytest.raises(SystemExit) as e:
        b10_mps.main()
    assert e.value.code == 1


def test_compute_mode_ok() -> None:
    assert b10_mps.compute_mode_ok("Default")
    assert b10_mps.compute_mode_ok("Default,Default")
    for bad in ("Exclusive_Process", "Default,Prohibited", "unknown (FileNotFoundError)", ""):
        assert not b10_mps.compute_mode_ok(bad)


def test_non_default_compute_mode_fails_fast(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    started: list[bool] = []
    monkeypatch.setenv("B10_CUDA_MPS", "1")
    monkeypatch.setenv("CT2_NUM_ENGINES", "2")
    monkeypatch.setattr(b10_mps.sys, "argv", ["b10_mps.py", "true"])
    monkeypatch.setattr(b10_mps, "gpu_compute_mode", lambda: "Exclusive_Process")
    monkeypatch.setattr(b10_mps, "start_mps", lambda: started.append(True))
    with pytest.raises(SystemExit) as e:
        b10_mps.main()
    assert e.value.code == 1
    assert not started  # no MPS daemon and no engine, and no one-engine fallback
    err = capsys.readouterr().err
    assert "[mps] compute_mode=Exclusive_Process engines_requested=2 FAILED: " in err


def test_mps_start_failure_reports_failed(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def fail() -> None:
        raise RuntimeError("nvidia-cuda-mps-control -d failed (1): no GPU")

    monkeypatch.setenv("B10_CUDA_MPS", "1")
    monkeypatch.setenv("CT2_NUM_ENGINES", "2")
    monkeypatch.setattr(b10_mps.sys, "argv", ["b10_mps.py", "true"])
    monkeypatch.setattr(b10_mps, "gpu_compute_mode", lambda: "Default")
    monkeypatch.setattr(b10_mps, "start_mps", fail)
    with pytest.raises(SystemExit):
        b10_mps.main()
    assert "[mps] compute_mode=Default engines_requested=2 FAILED: MPS control daemon" in capsys.readouterr().err
