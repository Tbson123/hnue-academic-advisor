"""Choose whole source sentences to show on a notice card; never rewrites the text."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
import re

Scorer = Callable[[str, list[str]], Sequence[float]]

PENDING, TITLE_ONLY, SHOW_AS_IS, RERANKED = "PENDING", "TITLE_ONLY", "SHOW_AS_IS", "RERANKED"
_MIN_BODY_CHARS = 40
_MIN_SENTENCE_CHARS = 25
_MAX_SENTENCES = 3
_DATE = re.compile(r"(?<![\d/])(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])(/\d{2,4})?(?![\d/])"
                   r"|(?<!\d)\d{1,2}h\d{0,2}(?!\w)")
_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+(?=[A-ZĐÀ-Ỹ*\-]|\d+\.\s)")
_BOILERPLATE = re.compile(r"(Căn cứ|Trân trọng|Thực hiện (theo|Kế hoạch))")
_EDGE = " -*\t"


def split_sentences(body: str, title: str = "") -> list[str]:
    lines = [line.strip(_EDGE) for line in body.splitlines() if line.strip(_EDGE)]
    merged: list[str] = []
    for line in lines:
        if merged and merged[-1].endswith(":"):
            merged[-1] += " " + line
        else:
            merged.append(line)
    sentences: list[str] = []
    for line in merged:
        for part in _SENTENCE_END.split(line):
            text = part.strip(_EDGE)
            if (len(text) < _MIN_SENTENCE_CHARS or text.endswith(":") or re.fullmatch(r"\[.*\]", text)
                    or _BOILERPLATE.match(text)
                    or SequenceMatcher(None, text.lower(), title.lower()).ratio() > .75):
                continue
            sentences.append(text)
    return list(dict.fromkeys(sentences))


def build_highlights(title: str, body: str, scorer: Scorer | None) -> tuple[str, list[str]]:
    """Return (mode, sentences). Without a scorer a long notice stays PENDING for a later retry."""
    title = title.strip("﻿ ")
    text = body.strip()
    sentences = split_sentences(text, title) if len(text) > _MIN_BODY_CHARS else []
    if not sentences:
        return TITLE_ONLY, []
    if len(sentences) <= _MAX_SENTENCES:
        return SHOW_AS_IS, sentences
    if scorer is None:
        return PENDING, []
    scores = list(scorer(title, sentences))
    if len(scores) != len(sentences):
        raise ValueError("Reranker trả sai số điểm")
    ranked = sorted(range(len(sentences)), key=lambda index: -scores[index])
    chosen = ranked[:_MAX_SENTENCES]
    dated = [index for index in ranked if _DATE.search(sentences[index])]
    # A title rarely names the deadline, so similarity alone can drop the date a student needs.
    if dated and not set(chosen) & set(dated):
        chosen[-1] = dated[0]
    return RERANKED, [sentences[index] for index in sorted(chosen)]
