"""Parse MOSS-Transcribe-Diarize's raw transcript and stitch chunk transcripts.

The model replies ``[start][Sxx]text[end][start][Syy]text[end]...`` (timestamps in
seconds, anonymous speaker labels ``S01``, ``S02``, ...). ``parse`` returns what SGLang
Omni's segment regex (``sglang_omni/serve/transcription_adapters/moss_transcribe_diarize.py``,
v0.1.2) matches, so a chunk parses the way the server's ``verbose_json`` would, but in one
pass over the tags: that regex is quadratic on a reply of repeated headers. Text outside any
complete segment (a reply cut by the output budget mid-segment) is kept as one untagged
segment, as the server's fallback does, so its words still count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SPECIAL_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>")
_TAG_RE = re.compile(r"\[(?:(?P<time>\d+(?:\.\d+)?)|S\d{2,})\]")


@dataclass
class Segment:
    start: float
    end: float
    speaker: str  # "S01"-style label, or "unknown"
    text: str


def clean(text: str | None) -> str:
    return _SPECIAL_TOKEN_RE.sub("", text or "").strip()


def parse(text: str | None, length: float | None = None) -> list[Segment]:
    """Segments of one raw reply. ``length`` (the chunk's duration) bounds an untagged tail."""
    s = clean(text)
    if not s:
        return []
    tags = list(_TAG_RE.finditer(s))
    n = len(tags)

    def gap(a: int, b: int) -> bool:  # only whitespace between tags a and b
        return not s[tags[a].end():tags[b].start()].strip()

    header = [tags[i]["time"] is not None and i + 1 < n and tags[i + 1]["time"] is None
              and gap(i, i + 1) for i in range(n)]  # fmt: skip
    # A closing tag is a time tag followed by whitespace and then a header or the end of the reply.
    closing = [tags[i]["time"] is not None
               and (tags[i].end() == len(s) or (i + 1 < n and header[i + 1] and gap(i, i + 1)))
               for i in range(n)]  # fmt: skip
    next_closing = [n] * (n + 1)
    for i in range(n - 1, -1, -1):
        next_closing[i] = i if closing[i] else next_closing[i + 1]
    segs: list[Segment] = []
    last = 0
    i = 0
    while i < n:
        if not header[i]:
            i += 1
            continue
        k = next_closing[i + 2]
        if k == n:
            break
        start, end = float(tags[i]["time"]), float(tags[k]["time"])
        speaker = tags[i + 1].group()[1:-1]
        segs.append(Segment(start, max(end, start), speaker, s[tags[i + 1].end():tags[k].start()].strip()))
        last = tags[k].end()
        i = k + 1
    rest = _TAG_RE.sub(" ", s[last:]).strip()
    if rest:
        start = segs[-1].end if segs else 0.0
        end = max(start, length if length is not None else start)
        segs.append(Segment(start, end, "unknown", " ".join(rest.split())))
    return segs


def _label(n: int) -> str:
    return f"S{n + 1:02d}"


def stitch(
    chunks: list[tuple[float, float, list[Segment]]],
    labels: dict[tuple[int, str], str] | None = None,
) -> list[Segment]:
    """Shift each chunk's segments by its offset and clamp them into the chunk.

    ``labels`` maps (chunk index, local speaker) to a file-wide cluster index as a string
    (``linking.labels``, ``MOSS_LINK=embed``), written back as ``S01``, ``S02``, ... in order
    of first appearance. A speaker with no label (``MOSS_LINK=none``, or nothing to embed)
    becomes ``S<chunk+1><local>`` (chunk 3's ``S02`` -> ``S0302``), so a speaker who spans two
    chunks gets two labels, which tcpWER/cpWER count as speaker errors. A single chunk keeps
    the model's own labels.
    """
    out: list[Segment] = []
    for i, (offset, length, segs) in enumerate(chunks):
        for s in segs:
            start = min(max(s.start, 0.0), length) + offset
            end = min(max(s.end, s.start, 0.0), length) + offset
            spk = s.speaker
            if len(chunks) > 1 and spk != "unknown":
                g = labels.get((i, spk)) if labels is not None else None
                spk = _label(int(g)) if g is not None else f"S{i + 1:02d}{spk[1:]}"
            out.append(Segment(start, end, spk, s.text))
    return out


def to_raw(segs: list[Segment]) -> str:
    """Segments back in the model's own reply format (what ``response_format=json`` returns)."""
    parts = []
    for s in segs:
        if s.speaker == "unknown":
            parts.append(s.text)
        else:
            parts.append(f"[{s.start:.2f}][{s.speaker}]{s.text}[{s.end:.2f}]")
    return "".join(parts)


def to_verbose_json(segs: list[Segment], duration: float, language: str | None) -> dict:
    """SGLang Omni's ``verbose_json`` shape: the speaker as an inline ``[Sxx]`` tag at the start
    of each segment's ``text`` (b10-bench ``openai_transcriptions_tagged`` reads it), no
    ``speaker`` key, untagged text for segments without a speaker."""
    rows = []
    for i, s in enumerate(segs):
        text = s.text if s.speaker == "unknown" else f"[{s.speaker}]{s.text}"
        rows.append({"id": i, "start": round(s.start, 2), "end": round(s.end, 2), "text": text})
    return {
        "task": "transcribe",
        "language": language,
        "duration": round(duration, 2),
        "text": to_raw(segs),
        "segments": rows,
        "usage": None,
    }
