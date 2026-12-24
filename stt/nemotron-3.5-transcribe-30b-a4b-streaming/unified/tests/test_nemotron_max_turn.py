"""The turn limit the backend declares: NEMOTRON_STT_MAX_TURN_S, or none.

The batch preset (``stt/nemotron-3.5-transcribe-30b-a4b/unified``) sets it, and baseten-stt's
batch route cuts files into chunks no longer than it. The streaming preset leaves it unset. Run
with the other tests here (see test_nemotron_stream.py).
"""

from __future__ import annotations

import pytest
from nemotron_stt.backend import NemotronBackend, parse_max_turn_s


class NoEngine:
    async def transcribe(self, *args: object, **kwargs: object) -> tuple[str, str | None]:
        raise AssertionError("no decode expected")


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_unset_declares_no_limit(raw: str | None) -> None:
    assert parse_max_turn_s(raw) is None
    assert NemotronBackend(NoEngine()).capabilities.max_turn_s is None


@pytest.mark.parametrize("raw, value", [("120", 120.0), (" 60.5 ", 60.5)])
def test_a_value_is_declared(raw: str, value: float) -> None:
    assert parse_max_turn_s(raw) == value
    backend = NemotronBackend(NoEngine(), max_turn_s=parse_max_turn_s(raw))
    assert backend.capabilities.max_turn_s == value


@pytest.mark.parametrize("raw", ["0", "-1", "inf", "nan", "120s", "abc"])
def test_a_bad_value_stops_startup(raw: str) -> None:
    with pytest.raises(ValueError, match="NEMOTRON_STT_MAX_TURN_S"):
        parse_max_turn_s(raw)
