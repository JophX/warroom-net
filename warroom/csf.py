"""Reader for the game's string table (generals.csf)."""

from __future__ import annotations

import struct


def parse_csf(data: bytes) -> dict[str, str]:
    """Return {LABEL: text}. Labels are upper-cased for case-insensitive lookups."""
    out: dict[str, str] = {}
    if not data or data[:4] != b" FSC":
        return out
    _, num_labels, _, _, _ = struct.unpack("<5I", data[4:24])
    p = 24
    n = len(data)
    for _ in range(num_labels):
        if p + 12 > n or data[p:p + 4] != b" LBL":
            break
        count, llen = struct.unpack("<II", data[p + 4:p + 12])
        p += 12
        label = data[p:p + llen].decode("latin-1")
        p += llen
        text = ""
        for i in range(count):
            tag = data[p:p + 4]
            slen = struct.unpack("<I", data[p + 4:p + 8])[0]
            p += 8
            raw = bytes(255 - b for b in data[p:p + slen * 2])
            p += slen * 2
            if i == 0:
                text = raw.decode("utf-16-le", errors="replace")
            if tag == b"WRTS":
                elen = struct.unpack("<I", data[p:p + 4])[0]
                p += 4 + elen
        out[label.upper()] = text
    return out


def hotkey_of(text: str) -> str | None:
    """Button text marks its hotkey with '&' (for example '&Ranger' -> 'R')."""
    i = text.find("&")
    while i != -1 and i + 1 < len(text):
        c = text[i + 1]
        if c != "&":
            return c.upper()
        i = text.find("&", i + 2)
    return None


def strip_hotkey(text: str) -> str:
    import re
    text = re.sub(r"\s*\(&.\)\s*$", "", text)       # hotkey mods write "Ranger (&D)"
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&")
