"""Static-FP8 encoder linears for Cohere Transcribe 2 (CT2_FP8_ENCODER=1, on in this preset).

Adopted as the preset default in Model Scout exec 15 (batch-e15-fp8-numa); config.yaml and
data/start.sh set CT2_FP8_ENCODER=1, this module's own unset default is off.

What: the vLLM CohereAsrV2 encoder in this image gets no quant_config, so all of its linears run
BF16 (cohere_asr.py: ``gate_up_proj`` :1929 and ``qkv_proj`` :2087 without quant_config,
``down_proj`` :1938 and ``linear_out`` :2095 plain nn.Linear, ``pointwise_conv1``/``2`` as
``F.linear`` at :1524/:1540). With CT2_FP8_ENCODER=1 this module, once the weights are loaded,
replaces every encoder linear that Cohere's ``fp8_scales.safetensors`` (base repo
CohereLabs/cohere-transcribe-2.0 @ 48365bd7) has a scale for with an FP8 linear:

* weight: FP8 E4M3 with one per-tensor scale (amax / 448), quantized here at load;
* activation: static per-tensor scale ``amax / 448`` (Cohere's calibrated amax as shipped, margin
  fixed at 1.0), quantized with vLLM's ``scaled_fp8_quant``;
* GEMM: vLLM's ``cutlass_scaled_mm`` (CUTLASS FP8 path; on sm_120 when the build supports it).

Per encoder layer (48 in this checkpoint) 7 GEMMs are quantized: ``self_attn.qkv_proj``,
``self_attn.linear_out`` (Cohere's ``o_proj``), ``feed_forward{1,2}.gate_up_proj`` (Cohere's
``gate_proj`` + ``up_proj``, which share their input; the larger amax is used, and they are
equal in the shipped file), ``feed_forward{1,2}.down_proj`` and ``conv.pointwise_conv1``.
``conv.pointwise_conv2`` (Cohere's ``keep_layers``), the encoder-decoder projector, the CTC head
and the whole decoder stay BF16. Dynamic per-token FP8 is deliberately not offered (flat on
Whisper).

How it loads: config.yaml mounts the scales file from BDN (a second ``weights:`` entry at
/app/ct2_fp8, no download at startup); data/start.sh checks it (``--verify``, sha256-pinned), then
writes a .pth file that imports this module into every Python process and calls
``install_from_pth()``. The hook does nothing unless CT2_FP8_SCALES_PATH is set, and start.sh
exports that only for the final exec, so only vLLM and its engine subprocesses (and the
CT2_NUM_ENGINES > 1 launchers) install it; any other Python in the container is untouched. Where
it is set, it adds an import hook which wraps, when vLLM imports ``vllm.model_executor.models.cohere_asr``,
``CohereAsrForConditionalGeneration.load_weights`` (quantize after loading) and
``ConformerConvolution.forward_packed`` (route ``pointwise_conv1`` through the FP8 linear). Every
engine process of CT2_NUM_ENGINES > 1 imports the hook and quantizes its own copy.

Fail fast, never silent BF16: an unreadable or unexpected scales file, an upstream source
fingerprint mismatch, a layer count or scale-key mismatch, a non-BF16 weight, a GEMM shape the
CUTLASS path cannot take, or a GPU without CUTLASS FP8 support raises inside vLLM's model load
(the engine and the replica exit non-zero) after a ``ct2-fp8 FAILED: <reason>`` line. A failing
hook install exits the process (status 78). The first FP8 GEMM of each process logs a one-shot
check against a BF16 GEMM on the dequantized weight and stops the engine if its output is not
finite or its relative L2 error exceeds 0.5 (CHECK_MAX_REL; a layout or scale
bug gives ~1 or more, activation clipping a few percent).

Startup lines (stderr): ``ct2-fp8 encoder linears quantized=N skipped=M kernel=<name>`` and
``ct2-fp8 first fp8 gemm ran ...``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import struct
import sys
import textwrap
import threading

FLAG_ENV = "CT2_FP8_ENCODER"
PATH_ENV = "CT2_FP8_SCALES_PATH"
# install() is gated on PATH_ENV: data/start.sh exports it only right before the final exec, so a
# later `python3` in the container (kubectl exec, platform helpers) and start.sh's own bootstrap
# calls on a re-run (a .pth left by an earlier run) never run the hook. Set but missing or invalid
# still exits EXIT_INSTALL.
FP8_MAX = 448.0
# Fixed: the activation scale multiplier on Cohere's shipped amax, and the first-GEMM check limit.
ACT_MARGIN = 1.0
CHECK_MAX_REL = 0.5

SCALES_REPO = "CohereLabs/cohere-transcribe-2.0"
SCALES_REVISION = "48365bd792a8542f8a833ee468c261106a9dc80d"
SCALES_FILE = "fp8_scales.safetensors"
SCALES_SHA256 = "26f02a1ba8e685b6323d0baeaa712b15e2ae6630ed3c3ede747b74d77f10aa26"
SCALES_FORMAT = "fast-gpu-asr.cohere-fp8-scales.v2"
# config.yaml's second weights entry (hf://CohereLabs/cohere-transcribe-2.0@48365bd7, allow_patterns
# [fp8_scales.safetensors]) mounts the file here.
SCALES_MOUNT = "/app/ct2_fp8"
DEFAULT_SCALES_PATH = f"{SCALES_MOUNT}/{SCALES_FILE}"

TARGET_MODULE = "vllm.model_executor.models.cohere_asr"
EXPECTED_VLLM = "0.1.dev24841+g5d531f7f1"
# sha256[:16] of the dedented source of the upstream methods this patch relies on (image
# vllm/vllm-openai:cohere-asr-v2@sha256:e9017cae..., vLLM 0.1.dev24841+g5d531f7f1). The
# replacement modules only work while these call the linears as modules (and forward_packed is
# re-implemented below), so a change fails the load instead of silently skipping layers.
FINGERPRINTS = {
    ("ConformerConvolution", "forward_packed"): "9294665d759f92f0",
    ("SwiGLUFeedForward", "forward"): "8207d444f0435cae",
    ("RoPEMultiHeadAttention", "forward"): "2df835f8ef71e734",
    ("MacaronConformerLayer", "forward"): "f7f9b036b36d0583",
}

# Cohere scale-key suffix -> (vLLM module path inside a MacaronConformerLayer, merge group).
# gate_proj and up_proj feed one fused GEMM, so they map to one module.
KEY_MAP = {
    "self_attn.qkv_proj": "self_attn.qkv_proj",
    "self_attn.o_proj": "self_attn.linear_out",
    "feed_forward1.gate_proj": "feed_forward1.gate_up_proj",
    "feed_forward1.up_proj": "feed_forward1.gate_up_proj",
    "feed_forward1.down_proj": "feed_forward1.down_proj",
    "feed_forward2.gate_proj": "feed_forward2.gate_up_proj",
    "feed_forward2.up_proj": "feed_forward2.gate_up_proj",
    "feed_forward2.down_proj": "feed_forward2.down_proj",
    "conv.pointwise_conv1": "conv.pointwise_conv1",
}
QUANT_MODULES = tuple(dict.fromkeys(KEY_MAP.values()))  # 7 per layer, stable order
KEEP_MODULES = ("conv.pointwise_conv2",)  # BF16 by Cohere's keep_layers
KERNEL = "cutlass_scaled_mm"
PATCHED_MARK = "_ct2_fp8_patched"
EXIT_INSTALL = 78

INSTALLED = False
_state = {"first_gemm_done": False}
_lock = threading.Lock()


def log(msg: str) -> None:
    print(f"ct2-fp8 {msg} pid={os.getpid()}", file=sys.stderr, flush=True)


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    raw = (env.get(FLAG_ENV, "0") or "0").strip().lower()
    if raw in ("0", "false", "off", ""):
        return False
    if raw in ("1", "true", "on"):
        return True
    raise ValueError(f"{FLAG_ENV} must be 0 or 1, got {raw!r}")


# ---------------------------------------------------------------------------------------------
# Scales file: a tiny safetensors reader (F32 scalars only), so this runs without torch.


def read_scales(path: str) -> tuple[dict[str, float], dict[str, str]]:
    """``{key: amax}`` and the metadata of a safetensors file of F32 scalars."""
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < 8:
        raise ValueError(f"{path}: not a safetensors file")
    (n,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8 : 8 + n])
    meta = header.pop("__metadata__", {}) or {}
    base = 8 + n
    out: dict[str, float] = {}
    for key, info in header.items():
        if info.get("dtype") != "F32" or info.get("shape") not in ([], [1]):
            raise ValueError(f"{path}: {key} is {info.get('dtype')} {info.get('shape')}, "
                             "expected an F32 scalar")
        start, end = info["data_offsets"]
        (out[key],) = struct.unpack("<f", blob[base + start : base + end])
    return out, meta


def map_scales(amax: dict[str, float], meta: dict[str, str]) -> tuple[int, dict[tuple[int, str], float]]:
    """Map Cohere's per-linear activation amax onto vLLM encoder module names.

    Returns ``(n_layers, {(layer, vllm_module_path): amax})`` with exactly ``len(QUANT_MODULES)``
    entries per layer. Raises on an unknown key, a missing key, a non-positive or non-finite
    amax, or keep_layers metadata other than every layer's pointwise_conv2.
    """
    if meta.get("format") != SCALES_FORMAT:
        raise ValueError(f"scales format {meta.get('format')!r}, expected {SCALES_FORMAT!r}")
    pat = re.compile(r"^(\d+)\.(.+)$")
    seen: dict[int, set[str]] = {}
    out: dict[tuple[int, str], float] = {}
    for key, value in amax.items():
        m = pat.match(key)
        if m is None or m.group(2) not in KEY_MAP:
            raise ValueError(f"unexpected scale key {key!r}")
        if not (value > 0.0 and value < float("inf")):
            raise ValueError(f"scale {key!r} = {value!r} is not a positive finite amax")
        layer, suffix = int(m.group(1)), m.group(2)
        seen.setdefault(layer, set()).add(suffix)
        target = (layer, KEY_MAP[suffix])
        out[target] = max(out.get(target, 0.0), value)
    if not seen:
        raise ValueError("scales file has no keys")
    n_layers = max(seen) + 1
    for layer in range(n_layers):
        missing = sorted(set(KEY_MAP) - seen.get(layer, set()))
        if missing:
            raise ValueError(f"layer {layer}: missing scale keys {missing}")
    keep = {k for k in (meta.get("keep_layers") or "").split(",") if k}
    want_keep = {f"{i}.{m}" for i in range(n_layers) for m in KEEP_MODULES}
    if keep != want_keep:
        raise ValueError(f"keep_layers metadata {sorted(keep - want_keep)[:4]} / "
                         f"{sorted(want_keep - keep)[:4]} differs from every layer's "
                         f"{KEEP_MODULES}")
    assert len(out) == n_layers * len(QUANT_MODULES)
    return n_layers, out


def load_mapped(path: str | None = None):
    path = path or os.environ.get(PATH_ENV, "").strip()
    if not path:
        raise ValueError(f"{FLAG_ENV}=1 but {PATH_ENV} is not set (data/start.sh sets it)")
    amax, meta = read_scales(path)
    return (path, *map_scales(amax, meta))


def verify(path: str = DEFAULT_SCALES_PATH) -> str:
    """Check the mounted scales file before vLLM starts and return its path.

    The pinned file at DEFAULT_SCALES_PATH must match SCALES_SHA256; a CT2_FP8_SCALES_PATH
    override (another calibration) is only checked for format and keys, as before.
    """
    if path == DEFAULT_SCALES_PATH:
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != SCALES_SHA256:
            raise RuntimeError(f"{path}: sha256 {digest} != pinned {SCALES_SHA256}")
    load_mapped(path)  # fail here, before vLLM starts, on a bad file
    return path


# ---------------------------------------------------------------------------------------------
# GPU side (imported lazily: torch and vLLM are only touched inside the engine process).


def _source_fingerprint(fn) -> str:
    src = textwrap.dedent(inspect.getsource(fn)).strip()
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def check_fingerprints(module) -> None:
    bad = []
    for (cls_name, meth), want in FINGERPRINTS.items():
        fn = getattr(getattr(module, cls_name), meth)
        fn = getattr(fn, "__wrapped__", fn)
        got = _source_fingerprint(fn)
        if got != want:
            bad.append(f"{cls_name}.{meth} {got} != {want}")
    if bad:
        raise RuntimeError("upstream cohere_asr.py changed: " + "; ".join(bad))


def _make_fp8_linear_class():
    import torch
    from torch import nn

    class Fp8StaticLinear(nn.Module):
        """``y = x @ W.T + b`` with FP8 W (per-tensor scale) and static per-tensor FP8 x."""

        def __init__(self, name, weight, bias, act_amax, act_margin):
            super().__init__()
            if weight.dtype != torch.bfloat16:
                raise RuntimeError(f"{name}: weight dtype {weight.dtype}, expected bfloat16")
            w = weight.detach()
            if w.dim() == 3:  # Conv1d kernel_size 1: (out, in, 1)
                if w.shape[-1] != 1:
                    raise RuntimeError(f"{name}: conv weight {tuple(w.shape)} is not pointwise")
                w = w.squeeze(-1)
            n, k = w.shape
            if n % 16 or k % 16:
                raise RuntimeError(f"{name}: GEMM {n}x{k} not a multiple of 16; "
                                   f"{KERNEL} would fall back to Triton")
            self.ct2_name = name
            self.in_features, self.out_features = k, n
            w_amax = w.abs().max().float().clamp_min(1e-12)
            w_scale = w_amax / FP8_MAX  # 0-dim, as vLLM's per-tensor FP8 linear keeps it
            w_fp8 = (w.float() / w_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            # Column-major (K, N) view of the row-major (N, K) FP8 weight, as vLLM's
            # per-tensor FP8 linear hands it to cutlass_scaled_mm.
            self.register_buffer("weight", w_fp8.t(), persistent=False)
            self.register_buffer("weight_scale", w_scale.to(torch.float32), persistent=False)
            self.register_buffer(
                "input_scale",
                torch.tensor(act_amax * act_margin / FP8_MAX, dtype=torch.float32,
                             device=w.device),
                persistent=False,
            )
            self.register_buffer(
                "bias", None if bias is None else bias.detach().to(torch.bfloat16),
                persistent=False,
            )

        def extra_repr(self) -> str:
            return f"in={self.in_features}, out={self.out_features}, fp8 static per-tensor"

        def forward(self, x):
            from vllm import _custom_ops as ops

            shape = x.shape
            x2 = x.reshape(-1, shape[-1])
            if x2.shape[0] == 0:
                return x.new_empty(*shape[:-1], self.out_features)
            if not x2.is_contiguous():
                x2 = x2.contiguous()
            # Static per-tensor, called as vLLM's QuantFP8(static=True, PER_TENSOR) calls it.
            q, _ = ops.scaled_fp8_quant(x2, self.input_scale, group_shape=(-1, -1))
            out = ops.cutlass_scaled_mm(q, self.weight, scale_a=self.input_scale,
                                        scale_b=self.weight_scale, out_dtype=x.dtype,
                                        bias=self.bias)
            if not _state["first_gemm_done"]:
                self._first_gemm_check(x2, out)
            return out.view(*shape[:-1], self.out_features)

        def _first_gemm_check(self, x2, out) -> None:
            with _lock:
                if _state["first_gemm_done"]:
                    return
                _state["first_gemm_done"] = True
            w = (self.weight.t().float() * self.weight_scale).to(x2.dtype)
            ref = torch.nn.functional.linear(x2, w, self.bias).float()
            got = out.float()
            finite = bool(torch.isfinite(got).all())
            rel = float(torch.linalg.vector_norm(got - ref)
                        / torch.linalg.vector_norm(ref).clamp_min(1e-30))
            limit = CHECK_MAX_REL
            log(f"first fp8 gemm ran module={self.ct2_name} m={x2.shape[0]} "
                f"n={self.out_features} k={self.in_features} kernel={KERNEL} "
                f"finite={finite} rel_l2_vs_bf16_dequant={rel:.3e} limit={limit:g}")
            if not finite or not rel <= limit:
                log(f"FAILED: first fp8 gemm check (finite={finite} rel_l2={rel:.3e} > {limit:g})")
                raise RuntimeError(f"ct2-fp8 first fp8 gemm check failed: finite={finite} "
                                   f"rel_l2={rel:.3e} limit={limit:g}")

    return Fp8StaticLinear


def _kernel_name() -> str:
    import torch
    from vllm import _custom_ops as ops

    major, minor = torch.cuda.get_device_capability()
    cap = major * 10 + minor
    if not ops.cutlass_scaled_mm_supports_fp8(cap):
        raise RuntimeError(f"{KERNEL} does not support FP8 on sm_{cap} in this vLLM build")
    return f"{KERNEL}(cutlass,sm_{cap})"


def _get(root, path: str):
    for part in path.split("."):
        root = getattr(root, part)
    return root


def _set(root, path: str, value) -> None:
    parent, _, leaf = path.rpartition(".")
    setattr(_get(root, parent) if parent else root, leaf, value)


def quantize_encoder(model, scales: dict[tuple[int, str], float], n_layers: int,
                     act_margin: float, linear_cls, macaron_cls) -> tuple[int, int]:
    """Replace the mapped encoder linears of ``model`` (CohereAsrForConditionalGeneration) with
    ``linear_cls``. Returns ``(quantized, skipped)``; raises unless every expected one applied."""
    encoder = model.model.encoder
    if getattr(encoder, "arch_version", None) != 2:
        raise RuntimeError(f"encoder arch_version {getattr(encoder, 'arch_version', None)}, "
                           "expected 2 (MacaronConformerLayer)")
    layers = list(encoder.layers)
    if len(layers) != n_layers:
        raise RuntimeError(f"model has {len(layers)} encoder layers, scales cover {n_layers}")
    quantized = skipped = 0
    for i, layer in enumerate(layers):
        if not isinstance(layer, macaron_cls):
            raise TypeError(f"encoder layer {i} is {type(layer).__name__}")
        for path in QUANT_MODULES:
            old = _get(layer, path)
            if isinstance(old, linear_cls):
                raise TypeError(f"layer {i} {path} already quantized")
            new = linear_cls(f"encoder.layers.{i}.{path}", old.weight, old.bias,
                             scales[(i, path)], act_margin)
            _set(layer, path, new)
            quantized += 1
        for path in KEEP_MODULES:
            _get(layer, path)  # must exist; left BF16
            skipped += 1
    expected = n_layers * len(QUANT_MODULES)
    if quantized != expected or len(scales) != expected:
        raise RuntimeError(f"quantized {quantized} of {expected} expected encoder linears "
                           f"({len(scales)} mapped scales)")
    return quantized, skipped


def patch_module(module) -> None:
    """Wrap load_weights and forward_packed of the cohere_asr module. Idempotent."""
    if getattr(module, PATCHED_MARK, False):
        return
    import torch.nn.functional as F
    from torch import nn

    check_fingerprints(module)
    path, n_layers, scales = load_mapped()
    act_margin = ACT_MARGIN
    linear_cls = _make_fp8_linear_class()
    model_cls = module.CohereAsrForConditionalGeneration
    conv_cls = module.ConformerConvolution
    orig_load = model_cls.load_weights
    orig_packed = conv_cls.forward_packed

    def load_weights(self, weights):
        loaded = orig_load(self, weights)
        try:
            kernel = _kernel_name()
            quantized, skipped = quantize_encoder(self, scales, n_layers, act_margin,
                                                  linear_cls, module.MacaronConformerLayer)
            import torch

            torch.cuda.empty_cache()
        except Exception as exc:
            log(f"FAILED: {CT2_FLAG_LINE} but the encoder could not be quantized "
                f"({type(exc).__name__}: {exc}); refusing to serve BF16")
            raise
        log(f"encoder linears quantized={quantized} skipped={skipped} kernel={kernel} "
            f"scales={path} act_margin={act_margin:g} vllm={_vllm_version()}")
        return loaded

    def forward_packed(self, x, frames):
        pw1 = self.pointwise_conv1
        if not isinstance(pw1, linear_cls):
            return orig_packed(self, x, frames)
        # Upstream ConformerConvolution.forward_packed (fingerprint 9294665d759f92f0) with the
        # first F.linear replaced by the FP8 linear; the rest is copied unchanged.
        x = pw1(x)
        x = nn.functional.glu(x, dim=-1)
        conv = self.depthwise_conv
        x = frames.unpack_padded(x, conv._left_padding, conv._right_padding)
        x = F.conv2d(
            x.transpose(1, 2).unsqueeze(2),
            conv.weight.unsqueeze(2),
            conv.bias,
            groups=conv.groups,
        )
        x = frames.pack(x.squeeze(2).transpose(1, 2))
        x = self.activation(self.batch_norm(x))
        return F.linear(
            x, self.pointwise_conv2.weight.squeeze(-1), self.pointwise_conv2.bias
        )

    load_weights.__wrapped__ = orig_load  # type: ignore[attr-defined]
    forward_packed.__wrapped__ = orig_packed  # type: ignore[attr-defined]
    model_cls.load_weights = load_weights
    conv_cls.forward_packed = forward_packed
    setattr(module, PATCHED_MARK, True)
    log(f"hook patched {TARGET_MODULE} (scales {path}, {n_layers} layers)")


CT2_FLAG_LINE = f"{FLAG_ENV}=1"


def _vllm_version() -> str:
    try:
        import vllm

        return getattr(vllm, "__version__", "?")
    except Exception:  # noqa: BLE001
        return "?"


class _Loader:
    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        patch_module(module)

    def __getattr__(self, item):
        return getattr(self._inner, item)


class _Finder:
    _busy = threading.local()

    def find_spec(self, name, path=None, target=None):
        if name != TARGET_MODULE or getattr(self._busy, "on", False):
            return None
        self._busy.on = True
        try:
            spec = None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None:
                    break
        finally:
            self._busy.on = False
        if spec is None or spec.loader is None:
            raise ImportError(f"ct2-fp8: cannot locate {TARGET_MODULE}")
        spec.loader = _Loader(spec.loader)
        return spec


def install() -> None:
    global INSTALLED
    if not os.environ.get(PATH_ENV, "").strip() or not enabled():
        return  # outside start.sh's final exec (see PATH_ENV above)
    load_mapped()  # fail fast on a missing or bad file in every process
    if TARGET_MODULE in sys.modules:
        patch_module(sys.modules[TARGET_MODULE])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    INSTALLED = True


def install_from_pth() -> None:
    """Called from the .pth line. site.py ignores exceptions raised there, so exit instead."""
    try:
        install()
    except BaseException as exc:  # noqa: BLE001 - fail fast, no BF16 fallback
        import traceback

        traceback.print_exc()
        log(f"FAILED: {CT2_FLAG_LINE} but the hook did not install ({type(exc).__name__}: "
            f"{exc}); exiting")
        os._exit(EXIT_INSTALL)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--verify"] and len(sys.argv) <= 3:
        try:
            print(verify(*sys.argv[2:]))
        except Exception as exc:  # noqa: BLE001
            log(f"FAILED: bad scales file {(sys.argv[2:] or [DEFAULT_SCALES_PATH])[0]} "
                f"(expected {SCALES_REPO}@{SCALES_REVISION[:8]}/{SCALES_FILE}; "
                f"{type(exc).__name__}: {exc})")
            sys.exit(1)
    elif sys.argv[1:] == ["--check-installed"]:
        mod = sys.modules.get("ct2_fp8")
        sys.exit(0 if getattr(mod, "INSTALLED", False) else 1)
    else:
        print("usage: ct2_fp8.py --verify [PATH] | --check-installed", file=sys.stderr)
        sys.exit(2)
