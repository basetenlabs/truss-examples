"""data/ct2_fp8.py: Cohere fp8_scales key mapping, scales reader, flag parsing and the
layer-replacement bookkeeping (CT2_FP8_ENCODER, on by default in this preset).

Run by hand from the preset directory: ``PYTHONPATH=data python3 -m pytest tests``. No GPU, torch
or vLLM. The fixture holds the real key list, metadata and amax values of
CohereLabs/cohere-transcribe-2.0@48365bd7 fp8_scales.safetensors. Set CT2_FP8_SCALES_PATH to a
downloaded copy of that file to also check the reader against the file itself.

Not covered here (needs the GPU image): FP8 weight quantization, scaled_fp8_quant,
cutlass_scaled_mm on sm_120, the load_weights / forward_packed patches and the fingerprints.
"""

from __future__ import annotations

import json
import os
import struct
import types

import ct2_fp8
import pytest

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "fp8_scales_48365bd7.json")


def fixture() -> tuple[dict[str, float], dict[str, str]]:
    with open(FIXTURE) as f:
        d = json.load(f)
    return d["amax"], d["metadata"]


def write_safetensors(path: str, amax: dict[str, float], meta: dict[str, str]) -> None:
    header: dict = {"__metadata__": meta}
    blob = b""
    for key, value in amax.items():
        header[key] = {"dtype": "F32", "shape": [], "data_offsets": [len(blob), len(blob) + 4]}
        blob += struct.pack("<f", value)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + blob)


def test_real_key_list_maps_to_vllm_modules() -> None:
    amax, meta = fixture()
    assert len(amax) == 432
    n_layers, scales = ct2_fp8.map_scales(amax, meta)
    assert n_layers == 48
    assert len(scales) == 48 * 7 == 336
    assert set(ct2_fp8.QUANT_MODULES) == {
        "self_attn.qkv_proj",
        "self_attn.linear_out",
        "feed_forward1.gate_up_proj",
        "feed_forward1.down_proj",
        "feed_forward2.gate_up_proj",
        "feed_forward2.down_proj",
        "conv.pointwise_conv1",
    }
    assert {path for _, path in scales} == set(ct2_fp8.QUANT_MODULES)
    # o_proj -> linear_out, gate/up -> gate_up_proj (max of the two; equal in this file)
    assert scales[(0, "self_attn.linear_out")] == amax["0.self_attn.o_proj"]
    for i in range(48):
        for j in (1, 2):
            g, u = amax[f"{i}.feed_forward{j}.gate_proj"], amax[f"{i}.feed_forward{j}.up_proj"]
            assert g == u
            assert scales[(i, f"feed_forward{j}.gate_up_proj")] == max(g, u)
        assert scales[(i, "conv.pointwise_conv1")] == amax[f"{i}.conv.pointwise_conv1"]
    # pointwise_conv2 has no scale and is never a quantized module
    assert not any("pointwise_conv2" in k for k in amax)
    assert all("pointwise_conv2" not in p for _, p in scales)


def test_reader_round_trips_the_real_values(tmp_path) -> None:
    amax, meta = fixture()
    p = str(tmp_path / "fp8_scales.safetensors")
    write_safetensors(p, amax, meta)
    got, got_meta = ct2_fp8.read_scales(p)
    assert got == amax and got_meta == meta
    path, n_layers, scales = ct2_fp8.load_mapped(p)
    assert (path, n_layers, len(scales)) == (p, 48, 336)


@pytest.mark.skipif(not os.environ.get("CT2_FP8_SCALES_PATH"), reason="no real scales file")
def test_real_file_matches_fixture() -> None:
    p = os.environ["CT2_FP8_SCALES_PATH"]
    import hashlib

    with open(p, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == ct2_fp8.SCALES_SHA256
    assert ct2_fp8.read_scales(p) == fixture()


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a, m: a.pop("7.self_attn.o_proj"), "missing scale keys"),
        (lambda a, m: a.__setitem__("3.conv.pointwise_conv2", 1.0), "unexpected scale key"),
        (lambda a, m: a.__setitem__("3.self_attn.linear_q", 1.0), "unexpected scale key"),
        (lambda a, m: a.__setitem__("0.self_attn.qkv_proj", 0.0), "positive finite"),
        (lambda a, m: a.__setitem__("0.self_attn.qkv_proj", float("inf")), "positive finite"),
        (lambda a, m: m.__setitem__("format", "other"), "scales format"),
        (lambda a, m: m.__setitem__("keep_layers", "0.conv.pointwise_conv2"), "keep_layers"),
    ],
)
def test_map_scales_rejects_unexpected_files(mutate, match) -> None:
    amax, meta = fixture()
    mutate(amax, meta)
    with pytest.raises(ValueError, match=match):
        ct2_fp8.map_scales(amax, meta)


def test_flag_default_off_and_strict() -> None:
    assert ct2_fp8.enabled({}) is False
    assert ct2_fp8.enabled({"CT2_FP8_ENCODER": "0"}) is False
    assert ct2_fp8.enabled({"CT2_FP8_ENCODER": "1"}) is True
    with pytest.raises(ValueError):
        ct2_fp8.enabled({"CT2_FP8_ENCODER": "dynamic"})
    assert ct2_fp8.ACT_MARGIN == 1.0
    assert ct2_fp8.CHECK_MAX_REL == 0.5


def test_install_is_a_no_op_when_off(monkeypatch) -> None:
    monkeypatch.delenv("CT2_FP8_ENCODER", raising=False)
    before = list(__import__("sys").meta_path)
    ct2_fp8.install()
    assert list(__import__("sys").meta_path) == before


def test_install_is_a_no_op_without_scales_path(monkeypatch) -> None:
    """Reviewer case: CT2_FP8_ENCODER=1 is container-wide, CT2_FP8_SCALES_PATH only reaches the
    final exec. Any other Python (kubectl exec, platform helpers, start.sh's bootstrap calls on a
    re-run with a stale .pth) must neither install nor exit."""
    monkeypatch.setenv("CT2_FP8_ENCODER", "1")
    monkeypatch.delenv("CT2_FP8_SCALES_PATH", raising=False)
    monkeypatch.setattr(ct2_fp8, "INSTALLED", False)
    before = list(__import__("sys").meta_path)
    ct2_fp8.install()
    ct2_fp8.install_from_pth()  # would os._exit(78) if the hook tried to load
    assert list(__import__("sys").meta_path) == before
    assert ct2_fp8.INSTALLED is False
    monkeypatch.setenv("CT2_FP8_SCALES_PATH", "  ")
    ct2_fp8.install()
    assert ct2_fp8.INSTALLED is False


def test_install_fails_fast_on_missing_scales_file(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CT2_FP8_ENCODER", "1")
    monkeypatch.setenv("CT2_FP8_SCALES_PATH", str(tmp_path / "missing.safetensors"))
    with pytest.raises(FileNotFoundError):
        ct2_fp8.install()


@pytest.mark.parametrize("content", [None, b"not a safetensors file"])
def test_hook_exits_78_when_scales_path_set_but_bad(tmp_path, content) -> None:
    """The .pth line in a fresh interpreter: set but missing or invalid still exits 78."""
    import subprocess
    import sys

    p = tmp_path / "fp8_scales.safetensors"
    if content is not None:
        p.write_bytes(content)
    code = "import ct2_fp8; ct2_fp8.install_from_pth(); print('survived')"
    env = {**os.environ, "CT2_FP8_ENCODER": "1", "CT2_FP8_SCALES_PATH": str(p),
           "PYTHONPATH": os.path.dirname(ct2_fp8.__file__)}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == ct2_fp8.EXIT_INSTALL == 78
    assert "survived" not in r.stdout
    assert "ct2-fp8 FAILED" in r.stderr
    env.pop("CT2_FP8_SCALES_PATH")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert (r.returncode, r.stdout.strip()) == (0, "survived")


def test_verify_checks_pinned_sha256_only_for_the_mount(tmp_path, monkeypatch) -> None:
    amax, meta = fixture()
    p = str(tmp_path / "fp8_scales.safetensors")
    write_safetensors(p, amax, meta)  # same values, not the pinned bytes
    assert ct2_fp8.verify(p) == p  # an override: format and keys only
    monkeypatch.setattr(ct2_fp8, "DEFAULT_SCALES_PATH", p)
    with pytest.raises(RuntimeError, match="sha256"):
        ct2_fp8.verify(p)
    import hashlib

    monkeypatch.setattr(ct2_fp8, "SCALES_SHA256", hashlib.sha256(open(p, "rb").read()).hexdigest())
    assert ct2_fp8.verify(p) == p


def test_default_scales_path_matches_config_mount() -> None:
    """config.yaml's second weights entry mounts the pinned scales file where start.sh looks."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = open(os.path.join(here, "config.yaml")).read()
    src = f'hf://{ct2_fp8.SCALES_REPO}@{ct2_fp8.SCALES_REVISION}"'
    block = cfg[cfg.index(src):cfg.index("base_image:")]
    assert f'mount_location: "{ct2_fp8.SCALES_MOUNT}"' in block
    assert f'- "{ct2_fp8.SCALES_FILE}"' in block
    assert ct2_fp8.DEFAULT_SCALES_PATH in open(os.path.join(here, "data", "start.sh")).read()


# --- quantize_encoder bookkeeping with stand-in modules (no torch) ---------------------------


class FakeLinear:
    def __init__(self, name, weight, bias, act_amax, act_margin):
        self.name, self.weight, self.bias, self.act = name, weight, bias, act_amax * act_margin


def fake_layer():
    lin = lambda: types.SimpleNamespace(weight="w", bias=None)
    return Macaron(
        self_attn=types.SimpleNamespace(qkv_proj=lin(), linear_out=lin()),
        feed_forward1=types.SimpleNamespace(gate_up_proj=lin(), down_proj=lin()),
        feed_forward2=types.SimpleNamespace(gate_up_proj=lin(), down_proj=lin()),
        conv=types.SimpleNamespace(pointwise_conv1=lin(), pointwise_conv2=lin()),
    )


class Macaron(types.SimpleNamespace):
    pass


def fake_model(n_layers: int, arch: int = 2):
    enc = types.SimpleNamespace(arch_version=arch, layers=[fake_layer() for _ in range(n_layers)])
    return types.SimpleNamespace(model=types.SimpleNamespace(encoder=enc))


def test_quantize_encoder_replaces_every_mapped_linear() -> None:
    amax, meta = fixture()
    n_layers, scales = ct2_fp8.map_scales(amax, meta)
    model = fake_model(n_layers)
    q, s = ct2_fp8.quantize_encoder(model, scales, n_layers, 2.0, FakeLinear, Macaron)
    assert (q, s) == (336, 48)
    layer = model.model.encoder.layers[47]
    assert isinstance(layer.self_attn.linear_out, FakeLinear)
    assert layer.self_attn.linear_out.name == "encoder.layers.47.self_attn.linear_out"
    assert layer.self_attn.linear_out.act == amax["47.self_attn.o_proj"] * 2.0
    assert isinstance(layer.conv.pointwise_conv1, FakeLinear)
    assert not isinstance(layer.conv.pointwise_conv2, FakeLinear)
    # a second pass refuses instead of double-quantizing
    with pytest.raises(TypeError, match="already quantized"):
        ct2_fp8.quantize_encoder(model, scales, n_layers, 1.0, FakeLinear, Macaron)


def test_quantize_encoder_fails_on_layer_mismatch() -> None:
    amax, meta = fixture()
    n_layers, scales = ct2_fp8.map_scales(amax, meta)
    with pytest.raises(RuntimeError, match="47 encoder layers"):
        ct2_fp8.quantize_encoder(fake_model(47), scales, n_layers, 1.0, FakeLinear, Macaron)
    with pytest.raises(RuntimeError, match="arch_version"):
        ct2_fp8.quantize_encoder(fake_model(48, arch=1), scales, n_layers, 1.0, FakeLinear,
                                 Macaron)


def test_import_hook_patches_cohere_asr_on_import(tmp_path, monkeypatch) -> None:
    """A stand-in vllm package: the finder wraps the module's exec and calls patch_module."""
    import sys

    pkg = tmp_path / "vllm" / "model_executor" / "models"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "vllm", tmp_path / "vllm" / "model_executor", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "cohere_asr.py").write_text("MARK = 1\n")
    amax, meta = fixture()
    p = str(tmp_path / "fp8_scales.safetensors")
    write_safetensors(p, amax, meta)
    monkeypatch.setenv("CT2_FP8_ENCODER", "1")
    monkeypatch.setenv("CT2_FP8_SCALES_PATH", p)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [n for n in sys.modules if n == "vllm" or n.startswith("vllm.")]:
        monkeypatch.delitem(sys.modules, name)
    patched = []
    monkeypatch.setattr(ct2_fp8, "patch_module", lambda m: patched.append(m.__name__))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    ct2_fp8.install()
    import vllm.model_executor.models.cohere_asr as mod

    assert mod.MARK == 1
    assert patched == [ct2_fp8.TARGET_MODULE]
    for name in [n for n in sys.modules if n == "vllm" or n.startswith("vllm.")]:
        del sys.modules[name]
