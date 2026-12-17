"""Where is a running trainer waiting? Prints each thread's call stack, named from the trainer's own symbols.

The trainer is a 32-bit program; this walks its threads from 64-bit Python with dbghelp (WOW64 contexts), with the
PDB the build leaves next to GeneralsOnlineZH.exe. Each thread is suspended only while its stack is read.

    python -m bot.stacks <pid> [--all]
"""
from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import sys

import psutil

k32 = C.WinDLL("kernel32", use_last_error=True)
psapi = C.WinDLL("psapi", use_last_error=True)
dbg = C.WinDLL("dbghelp", use_last_error=True)

PROCESS_ALL = 0x0400 | 0x0010            # query information, read memory
THREAD_ALL = 0x0008 | 0x0002 | 0x0040    # get context, suspend/resume, query information
WOW64_CONTEXT_FULL = 0x00010007
MACHINE_I386 = 0x014C
SYMBOL_PATH = r"D:\WarRoomEngine\GameClient\build\win32\GeneralsMD\Release"


class Wow64Context(C.Structure):
    _fields_ = [("ContextFlags", W.DWORD), ("Dr", W.DWORD * 6), ("FloatSave", C.c_byte * 112),
                ("SegGs", W.DWORD), ("SegFs", W.DWORD), ("SegEs", W.DWORD), ("SegDs", W.DWORD),
                ("Edi", W.DWORD), ("Esi", W.DWORD), ("Ebx", W.DWORD), ("Edx", W.DWORD), ("Ecx", W.DWORD),
                ("Eax", W.DWORD), ("Ebp", W.DWORD), ("Eip", W.DWORD), ("SegCs", W.DWORD), ("EFlags", W.DWORD),
                ("Esp", W.DWORD), ("SegSs", W.DWORD), ("ExtendedRegisters", C.c_byte * 512)]


class Address64(C.Structure):
    _fields_ = [("Offset", C.c_uint64), ("Segment", W.WORD), ("Mode", C.c_int)]


class StackFrame64(C.Structure):
    _fields_ = [("AddrPC", Address64), ("AddrReturn", Address64), ("AddrFrame", Address64),
                ("AddrStack", Address64), ("AddrBStore", Address64), ("FuncTableEntry", C.c_void_p),
                ("Params", C.c_uint64 * 4), ("Far", W.BOOL), ("Virtual", W.BOOL), ("Reserved", C.c_uint64 * 3),
                ("KdHelp", C.c_byte * 512)]   # KDHELP64 has grown over dbghelp versions: room to spare


class SymbolInfoW(C.Structure):
    _fields_ = [("SizeOfStruct", W.ULONG), ("TypeIndex", W.ULONG), ("Reserved", C.c_uint64 * 2),
                ("Index", W.ULONG), ("Size", W.ULONG), ("ModBase", C.c_uint64), ("Flags", W.ULONG),
                ("Value", C.c_uint64), ("Address", C.c_uint64), ("Register", W.ULONG), ("Scope", W.ULONG),
                ("Tag", W.ULONG), ("NameLen", W.ULONG), ("MaxNameLen", W.ULONG), ("Name", W.WCHAR * 1024)]


class LineW64(C.Structure):
    _fields_ = [("SizeOfStruct", W.DWORD), ("Key", C.c_void_p), ("LineNumber", W.DWORD),
                ("FileName", W.LPWSTR), ("Address", C.c_uint64)]


class ModuleInfo(C.Structure):
    _fields_ = [("lpBaseOfDll", C.c_void_p), ("SizeOfImage", W.DWORD), ("EntryPoint", C.c_void_p)]


FTA = C.WINFUNCTYPE(C.c_void_p, W.HANDLE, C.c_uint64)
GMB = C.WINFUNCTYPE(C.c_uint64, W.HANDLE, C.c_uint64)
dbg.StackWalk64.argtypes = [W.DWORD, W.HANDLE, W.HANDLE, C.POINTER(StackFrame64), C.c_void_p, C.c_void_p,
                            FTA, GMB, C.c_void_p]
dbg.SymFromAddrW.argtypes = [W.HANDLE, C.c_uint64, C.POINTER(C.c_uint64), C.POINTER(SymbolInfoW)]
dbg.SymGetLineFromAddrW64.argtypes = [W.HANDLE, C.c_uint64, C.POINTER(W.DWORD), C.POINTER(LineW64)]
dbg.SymLoadModuleExW.argtypes = [W.HANDLE, W.HANDLE, W.LPCWSTR, W.LPCWSTR, C.c_uint64, W.DWORD, C.c_void_p, W.DWORD]
dbg.SymLoadModuleExW.restype = C.c_uint64
dbg.SymInitializeW.argtypes = [W.HANDLE, W.LPCWSTR, W.BOOL]
k32.OpenProcess.restype = W.HANDLE
k32.OpenThread.restype = W.HANDLE
psapi.EnumProcessModulesEx.argtypes = [W.HANDLE, C.POINTER(W.HMODULE), W.DWORD, C.POINTER(W.DWORD), W.DWORD]
psapi.GetModuleFileNameExW.argtypes = [W.HANDLE, W.HMODULE, W.LPWSTR, W.DWORD]
psapi.GetModuleInformation.argtypes = [W.HANDLE, W.HMODULE, C.POINTER(ModuleInfo), W.DWORD]


def load_modules(hp):
    mods = (W.HMODULE * 1024)()
    need = W.DWORD()
    psapi.EnumProcessModulesEx(hp, mods, C.sizeof(mods), C.byref(need), 0x01)   # LIST_MODULES_32BIT
    for i in range(need.value // C.sizeof(W.HMODULE)):
        name = C.create_unicode_buffer(520)
        psapi.GetModuleFileNameExW(hp, mods[i], name, 520)
        mi = ModuleInfo()
        psapi.GetModuleInformation(hp, mods[i], C.byref(mi), C.sizeof(mi))
        dbg.SymLoadModuleExW(hp, None, name.value, None, mi.lpBaseOfDll or 0, mi.SizeOfImage, None, 0)


def name_of(hp, addr: int) -> str:
    sym = SymbolInfoW()
    sym.SizeOfStruct = 88
    sym.MaxNameLen = 1024
    disp = C.c_uint64()
    if not dbg.SymFromAddrW(hp, addr, C.byref(disp), C.byref(sym)):
        return f"0x{addr:08x}"
    s = f"{sym.Name}+0x{disp.value:x}"
    line = LineW64()
    line.SizeOfStruct = C.sizeof(LineW64)
    d32 = W.DWORD()
    if dbg.SymGetLineFromAddrW64(hp, addr, C.byref(d32), C.byref(line)):
        s += f"  ({line.FileName.split(chr(92))[-1]}:{line.LineNumber})"
    return s


def stacks(pid: int, depth: int = 40) -> list[tuple[int, float, list[str]]]:
    hp = k32.OpenProcess(PROCESS_ALL, False, pid)
    if not hp:
        raise OSError(f"cannot open process {pid}")
    dbg.SymSetOptions(0x2 | 0x4 | 0x10)   # undecorate names, deferred loads, line numbers
    dbg.SymInitializeW(hp, SYMBOL_PATH, False)
    load_modules(hp)
    fta = C.cast(dbg.SymFunctionTableAccess64, FTA)
    gmb = C.cast(dbg.SymGetModuleBase64, GMB)
    out = []
    for t in psutil.Process(pid).threads():
        ht = k32.OpenThread(THREAD_ALL, False, t.id)
        if not ht:
            continue
        frames = []
        k32.Wow64SuspendThread(ht)
        try:
            ctx = Wow64Context()
            ctx.ContextFlags = WOW64_CONTEXT_FULL
            if k32.Wow64GetThreadContext(ht, C.byref(ctx)):
                sf = StackFrame64()
                sf.AddrPC.Offset, sf.AddrPC.Mode = ctx.Eip, 3          # AddrModeFlat
                sf.AddrFrame.Offset, sf.AddrFrame.Mode = ctx.Ebp, 3
                sf.AddrStack.Offset, sf.AddrStack.Mode = ctx.Esp, 3
                for _ in range(depth):
                    if not dbg.StackWalk64(MACHINE_I386, hp, ht, C.byref(sf), C.byref(ctx), None, fta, gmb, None):
                        break
                    if not sf.AddrPC.Offset:
                        break
                    frames.append(name_of(hp, sf.AddrPC.Offset))
        finally:
            k32.ResumeThread(ht)
            k32.CloseHandle(ht)
        out.append((t.id, t.user_time + t.system_time, frames))
    dbg.SymCleanup(hp)
    k32.CloseHandle(hp)
    return out


def sample(pid: int, n: int = 200, every_s: float = 0.02, depth: int = 12) -> list[tuple[int, tuple[str, ...]]]:
    """The busiest thread's stack n times: where it spends its time, waiting included (a poor man's profiler)."""
    import collections
    import time
    hp = k32.OpenProcess(PROCESS_ALL, False, pid)
    dbg.SymSetOptions(0x2 | 0x4 | 0x10)
    dbg.SymInitializeW(hp, SYMBOL_PATH, False)
    load_modules(hp)
    fta = C.cast(dbg.SymFunctionTableAccess64, FTA)
    gmb = C.cast(dbg.SymGetModuleBase64, GMB)
    main_tid = max(psutil.Process(pid).threads(), key=lambda t: t.user_time + t.system_time).id
    ht = k32.OpenThread(THREAD_ALL, False, main_tid)
    tally = collections.Counter()
    for _ in range(n):
        frames = []
        k32.Wow64SuspendThread(ht)
        try:
            ctx = Wow64Context()
            ctx.ContextFlags = WOW64_CONTEXT_FULL
            if k32.Wow64GetThreadContext(ht, C.byref(ctx)):
                sf = StackFrame64()
                sf.AddrPC.Offset, sf.AddrPC.Mode = ctx.Eip, 3
                sf.AddrFrame.Offset, sf.AddrFrame.Mode = ctx.Ebp, 3
                sf.AddrStack.Offset, sf.AddrStack.Mode = ctx.Esp, 3
                for _ in range(depth):
                    if not dbg.StackWalk64(MACHINE_I386, hp, ht, C.byref(sf), C.byref(ctx), None, fta, gmb, None):
                        break
                    frames.append(name_of(hp, sf.AddrPC.Offset).split("+")[0])
        finally:
            k32.ResumeThread(ht)
        tally[tuple(frames)] += 1
        time.sleep(every_s)
    k32.CloseHandle(ht)
    dbg.SymCleanup(hp)
    k32.CloseHandle(hp)
    return sorted(((c, s) for s, c in tally.items()), reverse=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pid = int(argv[0])
    if "--sample" in argv:
        for c, s in sample(pid)[:12]:
            print(f"{c:4d}  " + " < ".join(s[:8]))
        return
    show_all = "--all" in argv
    for tid, cpu, frames in sorted(stacks(pid), key=lambda r: -r[1]):
        if not show_all and not any("Generals" in f or "GameEngine" in f or "::" in f for f in frames):
            continue
        print(f"--- thread {tid}, cpu {cpu:.1f} s")
        for f in frames:
            print("   ", f)


if __name__ == "__main__":
    sys.exit(main())
