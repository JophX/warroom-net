"""Tolerant reader for SAGE INI files.

The community patch ships its INI files without indentation, so nesting cannot be read from
whitespace. Instead every top-level definition ("Object Name", "Weapon Name", ...) starts a new
chunk, and the fields we care about are pulled out of that chunk. Top-level headers never contain
an '=' sign, while fields always do, which keeps the split reliable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_COMMENT = re.compile(r"(;|//).*$")


def clean_lines(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        line = _COMMENT.sub("", raw).strip()
        if line:
            out.append(line)
    return out


@dataclass
class Chunk:
    kind: str            # Object, ObjectReskin, ChildObject, Weapon, Armor, ...
    name: str
    parent: str | None   # base object for ObjectReskin / ChildObject
    lines: list[str] = field(default_factory=list)
    source: str = ""

    def first(self, key: str) -> str | None:
        k = key.lower()
        for line in self.lines:
            if "=" in line:
                left, _, right = line.partition("=")
                if left.strip().lower() == k:
                    return right.strip()
        return None

    def all(self, key: str) -> list[str]:
        k = key.lower()
        res = []
        for line in self.lines:
            if "=" in line:
                left, _, right = line.partition("=")
                if left.strip().lower() == k:
                    res.append(right.strip())
        return res

    def blocks(self, opener: str) -> list[list[str]]:
        """Return the lines of every flat sub-block that starts with `opener` and ends with End."""
        res = []
        op = opener.lower()
        i = 0
        n = len(self.lines)
        while i < n:
            head = self.lines[i].split("=")[0].split()[0].lower() if self.lines[i] else ""
            if head == op:
                body = [self.lines[i]]
                i += 1
                while i < n and self.lines[i].lower() != "end":
                    body.append(self.lines[i])
                    i += 1
                res.append(body)
            i += 1
        return res


def split_chunks(text: str, kinds: set[str], source: str = "") -> list[Chunk]:
    """Split a file into top-level chunks whose header keyword is in `kinds`."""
    kinds_l = {k.lower(): k for k in kinds}
    chunks: list[Chunk] = []
    cur: Chunk | None = None
    for line in clean_lines(text):
        if "=" not in line:
            parts = line.split()
            if parts and parts[0].lower() in kinds_l and len(parts) >= 2:
                kind = kinds_l[parts[0].lower()]
                parent = parts[2] if len(parts) >= 3 and kind in ("ObjectReskin", "ChildObject") else None
                cur = Chunk(kind, parts[1], parent, [], source)
                chunks.append(cur)
                continue
        if cur is not None:
            cur.lines.append(line)
    return chunks


def parse_number(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    m = re.search(r"-?\d+(\.\d+)?", value)
    return float(m.group(0)) if m else default


def parse_percent(value: str) -> float:
    m = re.search(r"(-?\d+(\.\d+)?)\s*%", value)
    if m:
        return float(m.group(1)) / 100.0
    return parse_number(value, 1.0)
