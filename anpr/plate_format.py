"""UK number plate formats and OCR post-correction.

OCR engines often confuse look-alike characters (O and 0, I and 1, S and 5...).
UK plates follow fixed patterns, so once we know which positions must be letters
and which must be digits, we can repair most of these mistakes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# L = letter, D = digit
FORMATS = {
    "current": "LLDDLLL",  # 2001 onwards, e.g. AB12 CDE
    "prefix": "LDDDLLL",   # 1983-2001, e.g. A123 BCD (1-3 digits; most common 3-digit shape)
    "suffix": "LLLDDDL",   # 1963-1983, e.g. ABC 123D
}

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7", "A": "4"}
TO_LETTER = {v: k for k, v in TO_DIGIT.items() if k not in {"Q", "D", "L", "T", "A"}}
TO_LETTER.update({"0": "O", "1": "I", "2": "Z", "3": "E", "5": "S", "8": "B", "6": "G", "4": "A", "7": "T"})


@dataclass(frozen=True)
class PlateReading:
    raw: str
    plate: str | None
    format: str | None
    corrections: int

    @property
    def is_valid(self) -> bool:
        return self.plate is not None

    def display(self) -> str:
        """Plate with the standard space, e.g. AB12CDE -> AB12 CDE."""
        if not self.plate:
            return self.raw
        split = 4 if self.format in ("current", "prefix") else 3
        return f"{self.plate[:split]} {self.plate[split:]}"


def normalise(text: str) -> str:
    """Upper-case and keep only A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _fit(text: str, pattern: str) -> tuple[str, int] | None:
    out, fixes = [], 0
    for ch, kind in zip(text, pattern):
        if kind == "L":
            if ch.isalpha():
                out.append(ch)
            elif ch in TO_LETTER:
                out.append(TO_LETTER[ch]); fixes += 1
            else:
                return None
        else:
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT:
                out.append(TO_DIGIT[ch]); fixes += 1
            else:
                return None
    return "".join(out), fixes


def correct(text: str) -> PlateReading:
    """Return the most likely valid UK plate for an OCR reading.

    Tries each known format and keeps the one needing the fewest corrections.
    On a tie the newer format wins, since most cars on the road use it.
    If none fit, the reading is returned as invalid.
    """
    clean = normalise(text)
    best: tuple[str, str, int] | None = None
    for name, pattern in FORMATS.items():
        if len(clean) != len(pattern):
            continue
        fitted = _fit(clean, pattern)
        if fitted and (best is None or fitted[1] < best[2]):
            best = (fitted[0], name, fitted[1])
    if best is None:
        return PlateReading(raw=text, plate=None, format=None, corrections=0)
    return PlateReading(raw=text, plate=best[0], format=best[1], corrections=best[2])
