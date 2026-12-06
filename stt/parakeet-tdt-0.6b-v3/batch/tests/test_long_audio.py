"""Long-audio routing in model/model.py (LONG_AUDIO_* knobs).

Not run by this repository's CI, which has no Python test job -- run by hand with

    uv run --with pytest --with numpy --with prometheus-client pytest stt/parakeet-tdt-0.6b-v3/batch/tests

CPU only: which batches decode with NeMo's eager label-looping loop instead of its
CUDA graph, that the graph mode is restored afterwards, even on an error, and that
timestamps requests past the thresholds skip transcribe() for the same long-audio
path. The local-attention encoder itself needs NeMo and a GPU and is exercised by
deployments.
"""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.py"
SR = 16_000
KEYS = (
    "LONG_AUDIO_LOCAL_ATTENTION_SECONDS",
    "LONG_AUDIO_EAGER_DECODER_SECONDS",
    "LONG_AUDIO_BATCH_SECONDS",
)


def _load(monkeypatch, **env):
    from prometheus_client import REGISTRY

    for collector, names in list(REGISTRY._collector_to_names.items()):
        if any(name.startswith("parakeet_") for name in names):
            REGISTRY.unregister(collector)
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in {"MAX_BATCH_SIZE": "16", **env}.items():
        monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location("parakeet_tdt_long_audio", MODEL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(mm, mode="full_graph"):
    computer = types.SimpleNamespace(cuda_graphs_mode=mode)
    model = mm.Model.__new__(mm.Model)
    model._model = types.SimpleNamespace(
        decoding=types.SimpleNamespace(decoding=types.SimpleNamespace(decoding_computer=computer))
    )
    return model, computer


def _clips(*seconds):
    return [np.zeros(int(s * SR), dtype=np.float32) for s in seconds]


def test_defaults_are_off(monkeypatch):
    mm = _load(monkeypatch)
    assert mm.LONG_AUDIO_LOCAL_ATTENTION_SECONDS == 0
    assert mm.LONG_AUDIO_EAGER_DECODER_SECONDS == 0
    assert mm.LONG_AUDIO_BATCH_SECONDS == 0
    model, computer = _model(mm)
    with model._eager_decoder_if_long(_clips(1800)):
        assert computer.cuda_graphs_mode == "full_graph"


def test_long_batch_decodes_eagerly_then_restores(monkeypatch):
    mm = _load(monkeypatch, LONG_AUDIO_EAGER_DECODER_SECONDS="1440")
    model, computer = _model(mm)
    with model._eager_decoder_if_long(_clips(5, 1800)):
        assert computer.cuda_graphs_mode is None
    assert computer.cuda_graphs_mode == "full_graph"
    with model._eager_decoder_if_long(_clips(1440, 30)):
        assert computer.cuda_graphs_mode == "full_graph"


def test_mode_is_restored_after_an_error(monkeypatch):
    mm = _load(monkeypatch, LONG_AUDIO_EAGER_DECODER_SECONDS="1440")
    model, computer = _model(mm)
    with pytest.raises(RuntimeError):
        with model._eager_decoder_if_long(_clips(3600)):
            raise RuntimeError("decode failed")
    assert computer.cuda_graphs_mode == "full_graph"


def test_eager_decoder_without_graphs_is_a_no_op(monkeypatch):
    mm = _load(monkeypatch, LONG_AUDIO_EAGER_DECODER_SECONDS="1440")
    model, computer = _model(mm, mode=None)
    with model._eager_decoder_if_long(_clips(3600)):
        assert computer.cuda_graphs_mode is None
    assert computer.cuda_graphs_mode is None


@pytest.mark.parametrize("name", KEYS)
def test_negative_values_are_rejected(monkeypatch, name):
    with pytest.raises(ValueError):
        _load(monkeypatch, **{name: "-1"})


# --- Timestamps requests past the long-audio thresholds -------------------------
# NeMo, omegaconf and torch are stubbed; the tests check the routing (transcribe()
# below the thresholds, the long-audio encoder and eager decoder above them), the
# compute_timestamps decoding, and NeMo's frame-to-seconds conversion.


class _Cfg(dict):
    """A dict with DictConfig's attribute assignment."""

    def __setattr__(self, key, value):
        self[key] = value


class _Hypothesis:
    def __init__(self):
        self.text = "hello world"
        self.timestamp = {
            "word": [{"word": "hello", "start_offset": 0, "end_offset": 2}],
            "segment": [{"segment": "hello world", "start_offset": 0, "end_offset": 5}],
        }


class _TimestampsModel:
    """Stands in for EncDecRNNTBPEModel: records which encoder and decoding ran."""

    def __init__(self, computer):
        self.calls = []
        self.computer = computer
        self.cfg = _ModelCfg(_Cfg(compute_timestamps=False))
        self.encoder = types.SimpleNamespace(subsampling_factor=8)
        self.preprocessor = types.SimpleNamespace(
            featurizer=types.SimpleNamespace(dither=1e-5, pad_to=16)
        )
        self.decoding = self._decoding()
        self.serving_decoding = self.decoding

    def _decoding(self):
        model = self

        class Decoding:
            decoding = types.SimpleNamespace(decoding_computer=model.computer)

            def rnnt_decoder_predictions_tensor(self, **kwargs):
                model.calls.append(("decode", model.computer.cuda_graphs_mode, self))
                return [_Hypothesis() for _ in range(int(kwargs["encoded_lengths"]))]

        return Decoding()

    def change_decoding_strategy(self, cfg, verbose=True):
        self.calls.append(("change_decoding", cfg.get("compute_timestamps")))
        self.decoding = self._decoding()

    def forward(self, input_signal, input_signal_length):
        featurizer = self.preprocessor.featurizer
        self.calls.append(("full_attention_encode", featurizer.dither, featurizer.pad_to))
        return "encoded", len(input_signal_length)

    def eval(self):
        return self

    def transcribe(self, waveforms, **kwargs):
        self.calls.append(("transcribe", kwargs.get("timestamps")))
        return [_Hypothesis() for _ in waveforms]


class _ModelCfg:
    def __init__(self, decoding):
        self.decoding = decoding

    def __getitem__(self, key):
        assert key == "preprocessor"
        return {"window_stride": 0.01}


@pytest.fixture
def stubs(monkeypatch):
    import contextlib
    import sys

    torch = types.ModuleType("torch")
    torch.inference_mode = contextlib.nullcontext
    torch.from_numpy = lambda array: types.SimpleNamespace(to=lambda **_kwargs: array)
    monkeypatch.setitem(sys.modules, "torch", torch)
    omegaconf = types.ModuleType("omegaconf")
    omegaconf.open_dict = lambda _cfg: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "omegaconf", omegaconf)

    def process_timestamp_outputs(outputs, subsampling_factor=1, window_stride=0.01):
        for hyp in outputs:
            for key in ("word", "segment"):
                for item in hyp.timestamp[key]:
                    item["start"] = item["start_offset"] * window_stride * subsampling_factor
                    item["end"] = item["end_offset"] * window_stride * subsampling_factor
        return outputs

    names = (
        "nemo",
        "nemo.collections",
        "nemo.collections.asr",
        "nemo.collections.asr.parts",
        "nemo.collections.asr.parts.utils",
        "nemo.collections.asr.parts.utils.timestamp_utils",
    )
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[names[-1]].process_timestamp_outputs = process_timestamp_outputs


def _timestamps_model(mm, *, long_encoder=True):
    computer = types.SimpleNamespace(cuda_graphs_mode="full_graph")
    model = mm.Model.__new__(mm.Model)
    model._model = _TimestampsModel(computer)
    model._long_encoder = None
    if long_encoder:

        def encode(audio_signal, length):
            featurizer = model._model.preprocessor.featurizer
            model._model.calls.append(("local_attention_encode", featurizer.dither, featurizer.pad_to))
            return "encoded", length

        model._long_encoder = encode

        class Preprocessor:
            featurizer = model._model.preprocessor.featurizer

            def __call__(self, input_signal, length):
                return input_signal, len(length)

        model._model.preprocessor = Preprocessor()
    return model, computer


SHIPPED = {
    "LONG_AUDIO_LOCAL_ATTENTION_SECONDS": "1440",
    "LONG_AUDIO_EAGER_DECODER_SECONDS": "1440",
    "LONG_AUDIO_BATCH_SECONDS": "2600",
    "PARAKEET_DIRECT_FORWARD": "true",
}


def test_short_timestamps_still_use_transcribe(monkeypatch, stubs):
    mm = _load(monkeypatch, **SHIPPED)
    model, _ = _timestamps_model(mm)
    hyps = model._infer_waveforms(_clips(1440, 30), with_timestamps=True)
    assert [c[0] for c in model._model.calls] == ["transcribe"]
    assert len(hyps) == 2


@pytest.mark.parametrize("seconds", [1441, 1800, 3600])
def test_long_timestamps_use_local_attention_and_eager_decoder(monkeypatch, stubs, seconds):
    mm = _load(monkeypatch, **SHIPPED)
    model, computer = _timestamps_model(mm)
    hyps = model._infer_waveforms(_clips(seconds, 5), with_timestamps=True)
    calls = model._model.calls
    # The timestamps decoding is built first, as transcribe(timestamps=True) does.
    assert calls[0] == ("change_decoding", True)
    # Local-attention encoder with transcribe()'s featurizer settings.
    assert calls[1] == ("local_attention_encode", 0.0, 0)
    # Decoded by the timestamps decoding, with the CUDA graph off for this call only.
    kind, mode, decoding = calls[2]
    assert (kind, mode) == ("decode", None)
    assert decoding is model._model.decoding
    assert "transcribe" not in [c[0] for c in calls]
    assert computer.cuda_graphs_mode == "full_graph"
    featurizer = model._model.preprocessor.featurizer
    assert (featurizer.dither, featurizer.pad_to) == (1e-5, 16)
    # transcribe()'s seconds conversion: offset * window_stride * subsampling_factor.
    assert len(hyps) == 2
    word = hyps[0].timestamp["word"][0]
    assert word["start"] == 0 and word["end"] == pytest.approx(0.16)
    assert hyps[0].timestamp["segment"][0]["end"] == pytest.approx(0.4)


def test_long_timestamps_reuse_an_existing_timestamps_decoding(monkeypatch, stubs):
    mm = _load(monkeypatch, **SHIPPED)
    model, _ = _timestamps_model(mm)
    model._model.cfg.decoding["compute_timestamps"] = True
    model._infer_waveforms(_clips(1800), with_timestamps=True)
    assert "change_decoding" not in [c[0] for c in model._model.calls]


def test_long_timestamps_then_direct_batch_restores_serving_decoding(monkeypatch, stubs):
    mm = _load(monkeypatch, **SHIPPED)
    model, _ = _timestamps_model(mm)
    model._decoding_cfg = _Cfg(compute_timestamps=False)
    model._serving_decoding = model._model.decoding
    model._infer_waveforms(_clips(1800), with_timestamps=True)
    assert model._model.decoding is not model._serving_decoding
    restored = []
    model._restore_decoding = lambda phase, decoder_only=False: restored.append(phase)
    model._infer_direct = lambda waveforms: "direct"
    assert model._infer_waveforms(_clips(5), with_timestamps=False) == "direct"
    assert restored == ["rewarm_after_timestamps"]


def test_eager_decoder_only_uses_full_attention_encoder(monkeypatch, stubs):
    mm = _load(monkeypatch, LONG_AUDIO_EAGER_DECODER_SECONDS="1440")
    model, computer = _timestamps_model(mm, long_encoder=False)
    model._infer_waveforms(_clips(1800), with_timestamps=True)
    calls = model._model.calls
    assert calls[1] == ("full_attention_encode", 0.0, 0)
    assert calls[2][:2] == ("decode", None)
    assert computer.cuda_graphs_mode == "full_graph"


def test_long_timestamps_with_knobs_off_use_transcribe(monkeypatch, stubs):
    mm = _load(monkeypatch)
    model, _ = _timestamps_model(mm, long_encoder=False)
    model._infer_waveforms(_clips(3600), with_timestamps=True)
    assert [c[0] for c in model._model.calls] == ["transcribe"]


def test_force_timestamps_is_off_by_default(monkeypatch):
    monkeypatch.delenv("FORCE_TIMESTAMPS", raising=False)
    assert _load(monkeypatch).FORCE_TIMESTAMPS is False
    assert _load(monkeypatch, FORCE_TIMESTAMPS="true").FORCE_TIMESTAMPS is True
