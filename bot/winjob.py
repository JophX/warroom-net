"""Windows job object with kill-on-close for the learner (remote9, 1 Nov): the process and every child it spawns (the transport's tape pool, ~1.5 GB each)
die when the learner dies, even on a hard crash or a kill of the learner alone, so no pool worker is left with a dead parent.
  winjob.kill_children_on_exit()   # call once at startup; keeps the job handle open for the life of the process (the OS closes it at death)
"""
from __future__ import annotations

import ctypes
import sys

_HANDLE = None


def kill_children_on_exit() -> bool:
    global _HANDLE
    if sys.platform != "win32":
        return False
    from ctypes import wintypes as w

    class BASIC(ctypes.Structure):
        _fields_ = [("a", ctypes.c_longlong), ("b", ctypes.c_longlong), ("LimitFlags", w.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                    ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", ctypes.c_ulonglong * 6), ("m1", ctypes.c_size_t), ("m2", ctypes.c_size_t), ("m3", ctypes.c_size_t), ("m4", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.GetCurrentProcess.restype = w.HANDLE
    h = k.CreateJobObjectW(None, None)
    info = EXT()
    info.Basic.LimitFlags = 0x2000      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not h or not k.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
        return False
    if not k.AssignProcessToJobObject(h, k.GetCurrentProcess()):      # Windows 8+ nests jobs: the supervisor's job around us does not stop this
        return False
    _HANDLE = h
    return True
