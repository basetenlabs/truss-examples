"""Opt-in NUMA pin for replicas where vLLM would start unbound (``CT2_NUMA_PIN=1``, default off).

Opt-in lever (default off; a no-op in Model Scout exec 15, where vLLM bound every replica).
data/start.sh runs this once before vLLM starts. It prints the numactl arguments to stdout
(``--cpunodebind=N --preferred=N``) when the pin applies and nothing otherwise; data/start.sh then wraps ``vllm serve`` (or, with
``CT2_NUM_ENGINES`` > 1, data/ct2_engines.py wraps each engine) in ``numactl <args>`` and passes
``--no-numa-bind``. Every outcome logs one line to stderr:

    [ct2] numa_pin node=N applied cpus=K affinity_cpus=M
    [ct2] numa_pin skipped reason=<reason> ...

It never fails startup: any error is a skip.

Why. vLLM's automatic binding (vllm/utils/numa_utils.py in the pinned image) wraps the EngineCore
in ``numactl --cpunodebind=N --preferred=N`` only when every gate in ``_can_auto_bind``
(:144-211) passes, including ``_is_auto_numa_available(require_unbound_process=True)`` (:60-128):
the process's CPU affinity must be every host CPU (:85-95) and its memory policy the default
(:104-119). Otherwise it logs "Automatic NUMA binding unavailable on this host; starting unbound"
(:570-578). Unbound replicas ran 15-40% slower in executions 10 and 11, even with 14 CPUs.

Same policy as vLLM's auto mode. Automatic binding uses ``--cpunodebind=N`` plus ``--preferred=N``
(:428, :479-481, ``_numa_bind_auto``); strict ``--membind`` is only for an explicit
``--numa-bind``. This pin uses the same two flags and never ``--membind`` or ``--numa-bind-nodes``:
a preferred node lets allocations spill to other nodes when node N fills, where a hard bind
OOM-kills (INC-11669, SGLang's automatic NUMA bind, 2026-12-02).

No double binding. When vLLM would bind by itself (``vllm_would_auto_bind``, the same gates), this
skips with reason=vllm_auto_binds and changes nothing. When it pins, the child inherits a
restricted affinity and MPOL_PREFERRED, so vLLM's own gate already fails (:89-95, :112-119);
data/start.sh also passes ``--no-numa-bind`` (``ParallelConfig.numa_bind=False``,
engine/arg_utils.py:385 and :1202), so ``configure_subprocess`` (:565-581) never wraps the
EngineCore a second time and does not log the misleading "starting unbound" line.

GPU node. Read from sysfs (the GPU's PCI ``numa_node``) and NVML (``nvmlDeviceGetNumaNodeId``
and the node-scope memory affinity). Pinned only when exactly one GPU is visible and every
available source names the same single node: sysfs -1, NVML naming several or all nodes, or
sources disagreeing skip with reason=ambiguous_gpu_node (a guessed node is how a hard bind went to
the wrong socket on SGLang/B200). The node must also share a CPU with sched_getaffinity, and
``numactl <args> true`` must succeed, before anything is wrapped.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

FLAG_ENV = "CT2_NUMA_PIN"
NODE_ROOT = "/sys/devices/system/node"


def log(msg: str) -> None:
    print(f"[ct2] {msg}", file=sys.stderr, flush=True)


def flag_enabled(env: dict[str, str] | os._Environ[str] | None = None) -> bool:
    env = os.environ if env is None else env
    raw = env.get(FLAG_ENV, "0").strip().lower() or "0"
    if raw in ("1", "true", "on"):
        return True
    if raw in ("0", "false", "off"):
        return False
    raise ValueError(f"{FLAG_ENV} must be 0 or 1, got {raw!r}")


def parse_cpulist(text: str) -> set[int]:
    """``0-3,8,10-11`` -> {0, 1, 2, 3, 8, 10, 11}."""
    out: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def numactl_args(node: int) -> list[str]:
    return [f"--cpunodebind={node}", f"--preferred={node}"]


@dataclass
class GpuNode:
    """The GPU's NUMA node as each source reports it; None where a source is unavailable."""

    gpu_count: int | None = None
    sysfs: int | None = None
    nvml: int | None = None
    nvml_mem_affinity: list[int] | None = None


@dataclass
class Decision:
    node: int | None
    reason: str
    detail: dict[str, object] = field(default_factory=dict)

    @property
    def applied(self) -> bool:
        return self.node is not None

    def line(self) -> str:
        extra = "".join(f" {k}={v}" for k, v in self.detail.items())
        if self.applied:
            return f"numa_pin node={self.node} applied{extra}"
        return f"numa_pin skipped reason={self.reason}{extra}"


def resolve_gpu_node(gpu: GpuNode) -> tuple[int | None, str]:
    """(node, "") for one unambiguous node, else (None, reason). Never guesses."""
    if gpu.gpu_count is not None and gpu.gpu_count != 1:
        return None, "ambiguous_gpu_node"
    values: set[int] = set()
    for value in (gpu.sysfs, gpu.nvml):
        if value is None:
            continue
        if value < 0:  # sysfs -1: the platform does not know the GPU's node
            return None, "ambiguous_gpu_node"
        values.add(value)
    if gpu.nvml_mem_affinity is not None:
        if (
            len(gpu.nvml_mem_affinity) != 1
        ):  # several or all nodes: not NUMA-local to one
            return None, "ambiguous_gpu_node"
        values.add(gpu.nvml_mem_affinity[0])
    if not values:
        return None, "gpu_node_unknown"
    if len(values) > 1:
        return None, "ambiguous_gpu_node"
    return values.pop(), ""


def decide(
    *,
    enabled: bool,
    numactl_found: bool,
    vllm_auto_binds: bool | None,
    gpu: GpuNode,
    node_cpus: dict[int, set[int]],
    affinity: set[int],
    probe,
) -> Decision:
    """The pin decision. ``probe(args)`` runs ``numactl <args> true`` and returns success."""
    if not enabled:
        return Decision(None, "disabled")
    if vllm_auto_binds:
        return Decision(None, "vllm_auto_binds")
    if not numactl_found:
        return Decision(None, "no_numactl")
    if len(node_cpus) < 2:
        return Decision(None, "single_numa_node", {"numa_nodes": len(node_cpus)})
    node, reason = resolve_gpu_node(gpu)
    detail: dict[str, object] = {
        "sysfs": gpu.sysfs,
        "nvml": gpu.nvml,
        "nvml_mem_affinity": gpu.nvml_mem_affinity,
    }
    if node is None:
        return Decision(None, reason, detail)
    usable = node_cpus.get(node, set()) & affinity
    if not usable:
        return Decision(
            None,
            "no_allowed_cpus_on_node",
            {"node": node, "affinity_cpus": len(affinity)},
        )
    if not probe(numactl_args(node)):
        return Decision(None, "numactl_probe_failed", {"node": node})
    return Decision(
        node,
        "",
        {
            "cpus": len(usable),
            "affinity_cpus": len(affinity),
            "vllm_auto_bind": "unknown" if vllm_auto_binds is None else "no",
        },
    )


# --- host probes (not unit tested; each returns None or empty on any failure) ---------------


def host_node_cpus(root: str = NODE_ROOT) -> dict[int, set[int]]:
    """NUMA nodes that have CPUs -> their CPUs."""
    out: dict[int, set[int]] = {}
    for path in glob.glob(os.path.join(root, "node[0-9]*")):
        match = re.search(r"node(\d+)$", path)
        try:
            with open(os.path.join(path, "cpulist")) as fh:
                cpus = parse_cpulist(fh.read())
        except (OSError, ValueError):
            continue
        if match and cpus:
            out[int(match.group(1))] = cpus
    return out


def _pynvml():
    try:
        from vllm.third_party import pynvml
    except ImportError:
        import pynvml  # type: ignore[no-redef]
    return pynvml


def bus_id_to_sysfs(bus_id: str) -> str:
    """NVML/nvidia-smi ``00000000:41:00.0`` -> sysfs ``0000:41:00.0``."""
    dom, rest = bus_id.strip().lower().split(":", 1)
    return f"{int(dom, 16):04x}:{rest}"


def gpu_node_from_host(max_node: int) -> GpuNode:
    gpu = GpuNode()
    try:
        nv = _pynvml()
        nv.nvmlInit()
    except Exception:  # noqa: BLE001
        return gpu
    try:
        gpu.gpu_count = int(nv.nvmlDeviceGetCount())
        if gpu.gpu_count != 1:
            return gpu
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        try:
            bus = nv.nvmlDeviceGetPciInfo(handle).busId
            bus = bus.decode() if isinstance(bus, bytes) else bus
            with open(
                f"/sys/bus/pci/devices/{bus_id_to_sysfs(bus.rstrip(chr(0)))}/numa_node"
            ) as fh:
                gpu.sysfs = int(fh.read().strip())
        except Exception:  # noqa: BLE001, S110 -- a missing source stays None
            pass
        try:
            gpu.nvml = int(nv.nvmlDeviceGetNumaNodeId(handle))
        except Exception:  # noqa: BLE001, S110 -- a missing source stays None
            pass
        try:
            words = nv.nvmlDeviceGetMemoryAffinity(
                handle, max_node // 64 + 1, nv.NVML_AFFINITY_SCOPE_NODE
            )
            gpu.nvml_mem_affinity = [
                i * 64 + bit
                for i, word in enumerate(words)
                for bit in range(64)
                if int(word) >> bit & 1
            ]
        except Exception:  # noqa: BLE001, S110 -- a missing source stays None
            pass
    finally:
        try:
            nv.nvmlShutdown()
        except Exception:  # noqa: BLE001, S110 -- a missing source stays None
            pass
    return gpu


def vllm_would_auto_bind() -> bool | None:
    """Whether vLLM's automatic binding would wrap the EngineCore here; None if unknown.

    The host-dependent gates of ``_can_auto_bind`` (numa_utils.py:154-206); the config gates
    (mp/uni executor, no --device-ids) always hold for this single-GPU ``vllm serve``, and
    ``vllm serve`` sets the spawn start method unless the env overrides it
    (entrypoints/common/startup.py:147-149).
    """
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "spawn") != "spawn":
        return False
    if shutil.which("numactl") is None:
        return False
    try:
        from vllm.platforms import current_platform
        from vllm.utils import numa_utils

        if not numa_utils._is_auto_numa_available(
            verbose=False, require_unbound_process=True
        ):
            return False
        nodes = current_platform.get_all_device_numa_nodes()
        if not nodes or len(nodes) != current_platform.device_count():
            return False
        if any(not isinstance(n, int) or n < 0 for n in nodes):
            return False
        cpus = host_node_cpus()
        return all(cpus.get(n) for n in set(nodes))
    except Exception:  # noqa: BLE001 -- a private vLLM helper may move; treat as unknown
        return None


def probe_numactl(args: list[str]) -> bool:
    try:
        return (
            subprocess.run(
                ["numactl", *args, "true"], capture_output=True, timeout=10, check=False
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def main() -> int:
    try:
        enabled = flag_enabled()
    except ValueError as e:
        log(f"numa_pin skipped reason=bad_flag ({e})")
        return 0
    if not enabled:
        return 0
    # stdout carries only the numactl args: anything vLLM's import or NVML prints goes to stderr.
    sys.stdout.flush()
    saved_stdout = os.dup(1)
    os.dup2(2, 1)
    try:
        decision = _decide_on_host()
    finally:
        sys.stdout.flush()
        os.dup2(saved_stdout, 1)
        os.close(saved_stdout)
    if decision is None:
        return 0
    if decision.applied:
        print(" ".join(numactl_args(decision.node)), flush=True)
    return 0


def _decide_on_host() -> Decision | None:
    try:
        node_cpus = host_node_cpus()
        vllm_binds = vllm_would_auto_bind()
        gpu = (
            gpu_node_from_host(max(node_cpus, default=0))
            if len(node_cpus) >= 2
            else GpuNode()
        )
        decision = decide(
            enabled=True,
            numactl_found=shutil.which("numactl") is not None,
            vllm_auto_binds=vllm_binds,
            gpu=gpu,
            node_cpus=node_cpus,
            affinity=set(os.sched_getaffinity(0)),
            probe=probe_numactl,
        )
    except Exception as e:  # noqa: BLE001 -- never fail startup over the pin
        log(f"numa_pin skipped reason=error ({type(e).__name__})")
        return None
    if decision.reason == "vllm_auto_binds":
        log(
            "numa_pin skipped reason=vllm_auto_binds (vLLM binds the EngineCore itself; left alone)"
        )
    else:
        log(decision.line())
    return decision


if __name__ == "__main__":
    sys.exit(main())
