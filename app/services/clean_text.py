"""Text pasted from a messenger or a word processor carries characters nobody can see. They are not whitespace to
Python, so "•<U+2060> <U+2060>Remove units" is not seen as a list line and a long scope goes to the model in one piece."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import BeforeValidator

# zero-width space/joiners, direction marks, word joiner and invisible operators, byte-order mark, soft hyphen
_INVISIBLE = re.compile(
    "[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]"
)


def strip_invisible(value: object) -> object:
    """Remove invisible characters from a string; anything else is returned as it came."""
    if not isinstance(value, str):
        return value
    return _INVISIBLE.sub("", value)


CleanText = Annotated[str, BeforeValidator(strip_invisible)]
