"""Read-only access to the game's data the way the engine sees it.

Zero Hour reads files from loose folders first, then from .BIG archives. Archives in the game
folder are searched in name order and the first one that has a file wins (that is why mods are
named "!Something.big"). Archives loaded as mods (GeneralsOnline's community patch) go on top,
and the original Generals install sits underneath everything.
"""

from __future__ import annotations

import fnmatch
import os
import struct
import threading
from dataclasses import dataclass, field


def norm(name: str) -> str:
    return name.replace("/", "\\").strip("\\").lower()


@dataclass
class BigArchive:
    path: str
    entries: dict = field(default_factory=dict)   # lower name -> (offset, size, original name)

    @classmethod
    def open(cls, path: str) -> "BigArchive":
        arc = cls(path)
        with open(path, "rb") as f:
            head = f.read(16)
            if len(head) < 16 or head[:4] not in (b"BIGF", b"BIG4"):
                raise ValueError(f"not a BIG archive: {path}")
            count = struct.unpack(">I", head[8:12])[0]
            first = struct.unpack(">I", head[12:16])[0]
            table = f.read(max(0, first - 16))
        p = 0
        for _ in range(count):
            off, size = struct.unpack(">II", table[p:p + 8])
            p += 8
            end = table.index(b"\0", p)
            name = table[p:end].decode("latin-1")
            p = end + 1
            arc.entries.setdefault(norm(name), (off, size, name))
        return arc

    def read(self, name: str) -> bytes | None:
        hit = self.entries.get(norm(name))
        if not hit:
            return None
        off, size, _ = hit
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(size)


class GameFS:
    """Layered file system: loose folders, then archives, highest priority first."""

    def __init__(self):
        self.loose_dirs: list[str] = []
        self.archives: list[BigArchive] = []
        self._lock = threading.Lock()
        self.sources: list[str] = []

    @classmethod
    def for_install(cls, game_dir: str, mod_dirs: list[str] | None = None,
                    base_generals_dir: str | None = None) -> "GameFS":
        fs = cls()
        if game_dir and os.path.isdir(game_dir):
            fs.loose_dirs.append(game_dir)
        # Archives from the game folder and GeneralsOnline's game-data folder are merged and
        # searched by name; the community patch is named "500_900_..." so it lands after
        # "!" and "340_" user mods but before the original INIZH.big.
        merged = []
        for d in ([game_dir] if game_dir else []) + list(mod_dirs or []):
            if d and os.path.isdir(d):
                merged += [(n.lower(), os.path.join(d, n)) for n in os.listdir(d) if n.lower().endswith(".big")]
        for _, path in sorted(merged):
            fs._add_archive(path)
        if base_generals_dir and os.path.isdir(base_generals_dir):
            for name in sorted(os.listdir(base_generals_dir), key=str.lower):
                if name.lower().endswith(".big"):
                    fs._add_archive(os.path.join(base_generals_dir, name))
        return fs

    def _add_archive(self, path: str):
        try:
            self.archives.append(BigArchive.open(path))
            self.sources.append(path)
        except (OSError, ValueError, struct.error):
            pass

    def read(self, name: str) -> bytes | None:
        rel = name.replace("/", "\\").strip("\\")
        for d in self.loose_dirs:
            p = os.path.join(d, rel)
            if os.path.isfile(p):
                try:
                    with open(p, "rb") as f:
                        return f.read()
                except OSError:
                    pass
        for arc in self.archives:
            data = arc.read(rel)
            if data is not None:
                return data
        return None

    def read_text(self, name: str) -> str | None:
        data = self.read(name)
        return None if data is None else data.decode("latin-1")

    def exists(self, name: str) -> bool:
        key = norm(name)
        if any(key in a.entries for a in self.archives):
            return True
        rel = name.replace("/", "\\").strip("\\")
        return any(os.path.isfile(os.path.join(d, rel)) for d in self.loose_dirs)

    def list_dir(self, directory: str, pattern: str = "*.ini", recursive: bool = True) -> list[str]:
        """Union of matching files under a directory, sorted case-insensitively like the engine."""
        prefix = norm(directory) + "\\"
        found: dict[str, str] = {}
        for arc in self.archives:
            for key, (_, _, original) in arc.entries.items():
                if key.startswith(prefix):
                    rest = key[len(prefix):]
                    if not recursive and "\\" in rest:
                        continue
                    if fnmatch.fnmatch(rest.rsplit("\\", 1)[-1], pattern.lower()):
                        found.setdefault(key, original)
        for d in self.loose_dirs:
            root = os.path.join(d, directory.replace("/", "\\"))
            if not os.path.isdir(root):
                continue
            for dirpath, _, files in os.walk(root):
                for fn in files:
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, d)
                    key = norm(rel)
                    rest = key[len(prefix):]
                    if not recursive and "\\" in rest:
                        continue
                    if fnmatch.fnmatch(fn.lower(), pattern.lower()):
                        found.setdefault(key, rel)
        return [found[k] for k in sorted(found)]

    def ini_files(self, directory: str) -> list[str]:
        """INI::loadFileDirectory order: <dir>.ini, then files in <dir>, then files in subfolders."""
        out = []
        single = directory.rstrip("\\/") + ".ini"
        if self.exists(single):
            out.append(single)
        names = self.list_dir(directory, "*.ini", recursive=True)
        prefix = norm(directory) + "\\"
        top = [n for n in names if "\\" not in norm(n)[len(prefix):]]
        sub = [n for n in names if "\\" in norm(n)[len(prefix):]]
        return out + top + sub
