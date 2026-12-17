"""Find the game, its data folder and War Room's own storage, without touching the game process."""

from __future__ import annotations

import ctypes
import os
import uuid
try:
    import winreg
except ImportError:             # (30 Oct) Linux (hosta): the bot's take-overs use this module's paths
    winreg = None
from ctypes import wintypes

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# WARROOM_DATA lets a second copy (tests, a spare profile) run without touching your real data
DATA_DIR = os.environ.get("WARROOM_DATA") or os.path.join(APP_DIR, "data")
WEB_DIR = os.path.join(APP_DIR, "web")
VOICE_DIR = os.path.join(APP_DIR, "voices")


def ensure_dirs():
    for d in (DATA_DIR, VOICE_DIR, os.path.join(DATA_DIR, "replays"), os.path.join(DATA_DIR, "sessions"),
              os.path.join(DATA_DIR, "community"), os.path.join(DATA_DIR, "cache"), online_replay_dir()):
        os.makedirs(d, exist_ok=True)


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD), ("Data4", wintypes.BYTE * 8)]


def documents_dir() -> str:
    """The real Documents folder, which is often redirected into OneDrive."""
    try:
        u = uuid.UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}")
        guid = _GUID(u.fields[0], u.fields[1], u.fields[2], (wintypes.BYTE * 8)(*u.bytes[8:]))
        out = ctypes.c_wchar_p()
        if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(out)) == 0:
            path = out.value
            ctypes.windll.ole32.CoTaskMemFree(out)
            if path:
                return path
    except Exception:
        pass
    return os.path.join(os.path.expanduser("~"), "Documents")


def zh_user_dir() -> str:
    return os.path.join(documents_dir(), "Command and Conquer Generals Zero Hour Data")


def _reg(path: str, value: str) -> str | None:
    if winreg is None:          # (30 Oct) hosta: no registry; the folders are given instead
        return None
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(hive, path, 0, winreg.KEY_READ | view) as k:
                    v, _ = winreg.QueryValueEx(k, value)
                    if v:
                        return str(v)
            except OSError:
                continue
    return None


def _is_zh_dir(d: str) -> bool:
    return bool(d) and os.path.isfile(os.path.join(d, "INIZH.big"))


def find_game_dirs() -> list[str]:
    """Zero Hour folders, best guess first (a GeneralsOnline install wins)."""
    cands: list[str] = []
    for key in (r"SOFTWARE\Electronic Arts\EA Games\Command and Conquer Generals Zero Hour",
                r"SOFTWARE\Electronic Arts\EA Games\Generals Zero Hour"):
        v = _reg(key, "InstallPath")
        if v:
            cands.append(v.rstrip("\\"))
    roots = [os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), os.environ.get("ProgramFiles", r"C:\Program Files"),
             r"C:\Games", os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), r"Steam\steamapps\common")]
    for root in roots:
        if not os.path.isdir(root):
            continue
        try:
            level1 = [os.path.join(root, n) for n in os.listdir(root)]
        except OSError:
            continue
        for d1 in level1:
            if not os.path.isdir(d1):
                continue
            low = os.path.basename(d1).lower()
            if not any(t in low for t in ("command", "generals", "zero", "mechanics", "c&c", "cnc", "ea games", "origin")):
                continue
            cands.append(d1)
            try:
                for n2 in os.listdir(d1):
                    d2 = os.path.join(d1, n2)
                    if os.path.isdir(d2):
                        cands.append(d2)
                        try:
                            for n3 in os.listdir(d2):
                                d3 = os.path.join(d2, n3)
                                if os.path.isdir(d3):
                                    cands.append(d3)
                        except OSError:
                            pass
            except OSError:
                pass
    seen, out = set(), []
    for d in cands:
        if _is_zh_dir(d) and d.lower() not in seen:
            seen.add(d.lower())
            out.append(d)
    out.sort(key=lambda d: (not os.path.isfile(os.path.join(d, "GeneralsOnlineZH.exe")), d.lower()))
    return out


def find_generals_dir(zh_dir: str | None) -> str | None:
    v = _reg(r"SOFTWARE\Electronic Arts\EA Games\Generals", "InstallPath")
    if v and os.path.isfile(os.path.join(v, "INI.big")):
        return v.rstrip("\\")
    if zh_dir:
        parent = os.path.dirname(zh_dir)
        for n in os.listdir(parent):
            d = os.path.join(parent, n)
            if os.path.isfile(os.path.join(d, "INI.big")) and os.path.isfile(os.path.join(d, "generals.exe")):
                return d
    return None


def go_game_data_dir() -> str | None:
    d = os.path.join(zh_user_dir(), "GeneralsOnlineGameData")
    return d if os.path.isdir(d) else None


def go_user_data_dir() -> str | None:
    """GeneralsOnline's own settings and log folder (its file names carry your account id)."""
    d = os.path.join(zh_user_dir(), "GeneralsOnlineData")
    return d if os.path.isdir(d) else None


def online_replay_dir() -> str:
    """Replays of your GeneralsOnline matches that War Room downloaded (one folder per month)."""
    return os.path.join(DATA_DIR, "online", "replays")


def replay_dirs() -> list[str]:
    base = zh_user_dir()
    out = []
    for sub in ("Replays", "ArchivedReplays"):
        d = os.path.join(base, sub)
        if os.path.isdir(d):
            out.append(d)
    return out
