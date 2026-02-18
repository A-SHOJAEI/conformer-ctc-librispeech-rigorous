from __future__ import annotations

import re

_ALLOWED = re.compile(r"[^A-Z' ]+")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = text.upper().strip()
    text = _ALLOWED.sub(" ", text)
    text = _SPACES.sub(" ", text)
    return text.strip()
