"""The encoder_flex .pth: written at build time, inert unless start.sh exports the compile knob.

Deploy wo1r2dk crash-looped because start.sh wrote the .pth into the root-owned venv while the
container ran as uid 60000. These tests run the config.yaml build command against a temp
site-packages and load it with site.addsitedir in a fresh interpreter.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_PURELIB_EXPR = re.compile(r"\$\(/opt/nemo-speech/venv/bin/python -c '[^']*'\)")


def _pth_build_command():
    commands = yaml.safe_load((_ROOT / "config.yaml").read_text())["build_commands"]
    matches = [c for c in commands if "nemotron_encoder_flex.pth" in c and c.startswith("echo ")]
    assert len(matches) == 1, matches
    return matches[0]


def _write_pth(tmp_path, stub):
    command, n = _PURELIB_EXPR.subn(str(tmp_path), _pth_build_command())
    assert n == 1, command
    subprocess.run(["sh", "-c", command], check=True)
    pth = tmp_path / "nemotron_encoder_flex.pth"
    text = pth.read_text()
    assert text.count("\n") == 1 and text.startswith("import "), text
    assert "/app/data/encoder_flex.py" in text
    pth.write_text(text.replace("/app/data/encoder_flex.py", str(stub)))


def _loaded(tmp_path, compile_env):
    stub = tmp_path / "stub_flex.py"
    marker = tmp_path / "installed"
    stub.write_text(f"def install():\n    open({str(marker)!r}, 'w').close()\n")
    _write_pth(tmp_path, stub)
    env = {k: v for k, v in os.environ.items() if k != "NEMOTRON_ENCODER_COMPILE"}
    if compile_env is not None:
        env["NEMOTRON_ENCODER_COMPILE"] = compile_env
    code = (
        f"import site, sys; site.addsitedir({str(tmp_path)!r}); "
        "print('encoder_flex' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], env=env, check=True,
                         capture_output=True, text=True)
    return out.stdout.strip() == "True", marker.exists()


def test_pth_installs_when_compile_on(tmp_path):
    assert _loaded(tmp_path, "1") == (True, True)


def test_pth_inert_when_compile_off_or_unset(tmp_path):
    assert _loaded(tmp_path, "0") == (False, False)
    assert _loaded(tmp_path, None) == (False, False)


def test_start_sh_writes_nothing_into_venv_and_exports_knob():
    start = (_ROOT / "data" / "start.sh").read_text()
    code = "\n".join(line for line in start.splitlines() if not line.lstrip().startswith("#"))
    assert ".pth" not in code
    assert not re.search(r'>\s*"?\$\{?VENV', code)
    assert 'export NEMOTRON_ENCODER_COMPILE="${ENCODER_COMPILE}"' in code
