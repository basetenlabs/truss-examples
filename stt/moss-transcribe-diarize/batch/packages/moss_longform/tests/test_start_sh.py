"""data/start.sh: the default command is main's exact command; knobs map to flags/pipeline yaml."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PRESET = Path(__file__).resolve().parents[3]
START = PRESET / "data" / "start.sh"
MAIN_ARGS = ["serve", "--config", "/app/data/moss_pipeline.yaml", "--model-path", "/app/checkpoint/model",
             "--port", "8000", "--max-running-requests", "64", "--cuda-graph-max-bs", "64",
             "--mem-fraction-static", "0.80"]  # fmt: skip


@pytest.fixture
def fake_bin(tmp_path):
    """A fake SGLang Omni venv bin dir: sgl-omni records argv; python is this interpreter."""
    b = tmp_path / "bin"
    b.mkdir()
    log = tmp_path / "argv"
    (b / "sgl-omni").write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > {log}\n')
    (b / "sgl-omni").chmod(0o755)
    os.symlink(sys.executable, b / "python")
    return b, log


def _run(fake_bin, env, config_dir=None):
    b, log = fake_bin
    script = START.read_text()
    if config_dir is not None:  # point the script at a copy of data/moss_pipeline.yaml
        script = script.replace("CONFIG=/app/data/moss_pipeline.yaml", f"CONFIG={config_dir}/moss_pipeline.yaml")
        script = script.replace("RENDERED=/tmp/moss_pipeline.yaml", f"RENDERED={config_dir}/rendered.yaml")
    p = subprocess.run(["bash", "-c", script], env={"PATH": os.environ["PATH"], "MOSS_OMNI_BIN": str(b), **env},
                       capture_output=True, text=True, timeout=60)  # fmt: skip
    assert p.returncode == 0, p.stderr
    return log.read_text().split("\n")[:-1], p.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash missing")
def test_default_is_mains_exact_command(fake_bin):
    argv, _ = _run(fake_bin, {})
    assert argv == MAIN_ARGS
    argv, _ = _run(fake_bin, {"MOSS_PROXY": "0", "MOSS_CHUNK_S": "300"})  # proxy knobs alone change nothing
    assert argv == MAIN_ARGS


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash missing")
def test_engine_knobs_and_pipeline_render(fake_bin, tmp_path):
    shutil.copy(PRESET / "data" / "moss_pipeline.yaml", tmp_path / "moss_pipeline.yaml")
    env = {"MOSS_MAX_RUNNING_REQUESTS": "32", "MOSS_EXTRA_SERVE_ARGS": "--foo 1",
           "MOSS_FACTORY_ARGS_JSON": '{"encoder_torch_compile": true}',
           "MOSS_SERVER_ARGS_JSON": '{"chunked_prefill_size": 16384}'}  # fmt: skip
    argv, _ = _run(fake_bin, env, config_dir=tmp_path)
    assert argv[argv.index("--config") + 1] == f"{tmp_path}/rendered.yaml"
    assert argv[argv.index("--max-running-requests") + 1] == "32" and argv[-2:] == ["--foo", "1"]
    cfg = yaml.safe_load((tmp_path / "rendered.yaml").read_text())
    base = yaml.safe_load((tmp_path / "moss_pipeline.yaml").read_text())
    fa = cfg["stages"][0]["factory_args"]
    assert fa["encoder_torch_compile"] is True
    assert fa["server_args_overrides"] == {"kv_cache_dtype": "fp8_e4m3", "cuda_graph_max_bs": 64,
                                           "chunked_prefill_size": 16384}  # fmt: skip
    fa.pop("encoder_torch_compile")
    fa["server_args_overrides"].pop("chunked_prefill_size")
    assert cfg == base  # nothing else changed
