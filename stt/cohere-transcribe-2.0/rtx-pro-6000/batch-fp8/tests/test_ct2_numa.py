"""data/ct2_numa.py: the opt-in NUMA pin's decision logic, and data/ct2_engines.py's engine wrap.

Run by hand from the preset directory: ``PYTHONPATH=data python3 -m pytest tests``. No GPU, NVML,
numactl or vLLM: the host probes are replaced by plain values.
"""

from __future__ import annotations

import sys

import ct2_engines
import ct2_numa
import pytest
from ct2_numa import GpuNode

TWO_NODES = {0: set(range(16)), 1: set(range(16, 32))}


def decide(**kw):
    args = {
        "enabled": True,
        "numactl_found": True,
        "vllm_auto_binds": False,
        "gpu": GpuNode(gpu_count=1, sysfs=1, nvml=1, nvml_mem_affinity=[1]),
        "node_cpus": TWO_NODES,
        "affinity": set(range(32)),
        "probe": lambda args: True,
    }
    args.update(kw)
    return ct2_numa.decide(**args)


def test_flag_default_off_and_values() -> None:
    assert ct2_numa.flag_enabled({}) is False
    assert ct2_numa.flag_enabled({"CT2_NUMA_PIN": "0"}) is False
    assert ct2_numa.flag_enabled({"CT2_NUMA_PIN": "1"}) is True
    with pytest.raises(ValueError):
        ct2_numa.flag_enabled({"CT2_NUMA_PIN": "2"})


def test_parse_cpulist() -> None:
    assert ct2_numa.parse_cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    assert ct2_numa.parse_cpulist("") == set()


def test_applies_on_unbound_host_with_preferred_never_membind() -> None:
    probed = []
    d = decide(probe=lambda a: probed.append(a) or True)
    assert d.applied and d.node == 1
    assert ct2_numa.numactl_args(1) == ["--cpunodebind=1", "--preferred=1"]
    assert probed == [["--cpunodebind=1", "--preferred=1"]]
    assert not any("membind" in a or "numa-bind" in a for a in probed[0])
    assert d.line().startswith("numa_pin node=1 applied")


def test_disabled_does_nothing() -> None:
    d = decide(enabled=False, probe=lambda a: pytest.fail("probed while disabled"))
    assert not d.applied and d.reason == "disabled"


def test_leaves_vllm_auto_bind_alone() -> None:
    d = decide(
        vllm_auto_binds=True, probe=lambda a: pytest.fail("probed although vLLM binds")
    )
    assert not d.applied and d.reason == "vllm_auto_binds"


def test_unknown_vllm_decision_still_pins() -> None:
    d = decide(vllm_auto_binds=None)
    assert d.applied and d.detail["vllm_auto_bind"] == "unknown"


@pytest.mark.parametrize(
    "gpu",
    [
        GpuNode(gpu_count=1, sysfs=-1),  # sysfs does not know the node
        GpuNode(gpu_count=1, sysfs=-1, nvml=1),  # -1 wins over a single NVML answer
        GpuNode(gpu_count=1, nvml_mem_affinity=[0, 1]),  # NVML: several / all nodes
        GpuNode(gpu_count=1, sysfs=1, nvml_mem_affinity=[0, 1]),
        GpuNode(gpu_count=1, sysfs=0, nvml=1),  # sources disagree
        GpuNode(gpu_count=1, sysfs=1, nvml_mem_affinity=[0]),
        GpuNode(gpu_count=1, nvml=-1),
        GpuNode(gpu_count=2, sysfs=1),  # not the one-GPU replica this preset serves
    ],
)
def test_ambiguous_gpu_node_skips(gpu: GpuNode) -> None:
    d = decide(gpu=gpu, probe=lambda a: pytest.fail("probed with an ambiguous node"))
    assert not d.applied and d.reason == "ambiguous_gpu_node"
    assert d.line().startswith("numa_pin skipped reason=ambiguous_gpu_node")


def test_single_source_is_enough() -> None:
    assert decide(gpu=GpuNode(gpu_count=1, sysfs=0)).node == 0
    assert decide(gpu=GpuNode(gpu_count=1, nvml_mem_affinity=[1])).node == 1


def test_no_source_skips() -> None:
    d = decide(gpu=GpuNode(gpu_count=1))
    assert not d.applied and d.reason == "gpu_node_unknown"


def test_single_numa_node_skips() -> None:
    d = decide(node_cpus={0: set(range(32))}, gpu=GpuNode(gpu_count=1, sysfs=0))
    assert d.reason == "single_numa_node"


def test_node_must_share_a_cpu_with_affinity() -> None:
    d = decide(affinity=set(range(14)))  # cpuset entirely on node 0, GPU on node 1
    assert not d.applied and d.reason == "no_allowed_cpus_on_node"
    d = decide(
        affinity=set(range(10, 24))
    )  # straddles: pinned to the 8 node-1 CPUs it has
    assert d.applied and d.detail["cpus"] == 8 and d.detail["affinity_cpus"] == 14


def test_node_without_cpus_skips() -> None:
    d = decide(
        node_cpus={0: set(range(16)), 1: set(range(16, 32))},
        gpu=GpuNode(gpu_count=1, sysfs=2),
    )
    assert d.reason == "no_allowed_cpus_on_node"


def test_failed_probe_skips() -> None:
    d = decide(probe=lambda a: False)
    assert not d.applied and d.reason == "numactl_probe_failed"


def test_missing_numactl_skips() -> None:
    assert decide(numactl_found=False).reason == "no_numactl"


def test_bus_id_to_sysfs() -> None:
    assert ct2_numa.bus_id_to_sysfs("00000000:41:00.0") == "0000:41:00.0"


def test_main_off_prints_nothing(capsys, monkeypatch) -> None:
    monkeypatch.delenv("CT2_NUMA_PIN", raising=False)
    assert ct2_numa.main() == 0
    assert capsys.readouterr().out == ""


def test_main_error_is_a_skip_not_a_failure(monkeypatch, capfd) -> None:
    monkeypatch.setenv("CT2_NUMA_PIN", "1")

    def boom():
        raise RuntimeError("no sysfs")

    monkeypatch.setattr(ct2_numa, "host_node_cpus", boom)
    assert ct2_numa.main() == 0
    out, err = capfd.readouterr()
    assert out == "" and "numa_pin skipped reason=error" in err


def test_main_prints_args_when_applied(monkeypatch, capfd) -> None:
    monkeypatch.setenv("CT2_NUMA_PIN", "1")
    monkeypatch.setattr(ct2_numa, "host_node_cpus", lambda: TWO_NODES)
    monkeypatch.setattr(ct2_numa, "vllm_would_auto_bind", lambda: False)
    monkeypatch.setattr(
        ct2_numa, "gpu_node_from_host", lambda max_node: GpuNode(gpu_count=1, sysfs=1)
    )
    monkeypatch.setattr(ct2_numa.shutil, "which", lambda name: "/usr/bin/numactl")
    monkeypatch.setattr(ct2_numa.os, "sched_getaffinity", lambda pid: set(range(32)))
    monkeypatch.setattr(ct2_numa, "probe_numactl", lambda args: True)
    assert ct2_numa.main() == 0
    out, err = capfd.readouterr()
    assert out.strip() == "--cpunodebind=1 --preferred=1"
    assert "[ct2] numa_pin node=1 applied" in err


def test_engine_command_wraps_only_when_pinned() -> None:
    plain = ct2_engines.engine_command(1, ["/m", "--x"])
    assert plain[0] == sys.executable and plain[-3:] == ["--", "/m", "--x"]
    pinned = ct2_engines.engine_command(1, ["/m"], "--cpunodebind=1 --preferred=1")
    assert pinned[:3] == ["numactl", "--cpunodebind=1", "--preferred=1"]
    assert pinned[3:] == ct2_engines.engine_command(1, ["/m"])
