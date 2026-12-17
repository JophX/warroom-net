"""Replay-bat guard (4 Nov): a bat is written only for a replay that plays back the game that was recorded.

Cause of the 4 Nov "mismatch / wrong rotation / v6 win just ends" bats: the Hard and Medium gate games are played with
`<rep>.wr.json` next to the .rep (oil capture, no-cheat AI slots, fair economy; the engine reads it at replay start and prints
"WarRoom replay setup: ... sidecar=1"). v7_gate.verify_and_bats copied only the .rep to the PC's Replays folder, so the viewer
started the replay with a different rule set: CRC Mismatch at frame 3100 (51 s) on every one.

check_replay() copies the .rep and its sidecar to a scratch name, plays it headless with the viewer's own exe, and requires
(1) the sidecar if the game's res row says the AI ran with oil/no-cheat, (2) 0 "CRC Mismatch", (3) the replay's end time equal
to the recorded length_s (+-2 s), i.e. the same simulation to the same end, hence the recorded winner and destroyed counts."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile

TRAINER = r"C:\WarRoomBot\Trainer"
EXE = "WarRoomTrainer_e1x.exe"      # the default engine of a replay whose sidecar asks for nothing special
SIDECAR = ".wr.json"


def exe_for(rep: str) -> str:
    """(5 Nov) The engine that replays `rep`, chosen from the replay's own sidecar, never from the environment alone: a hard_aggro game
    (sidecar key "aggro") was played by an exe with the controller (preflight.AGGRO_ENGINE) and the stock exe mismatches it at frame 12300.
    WARROOM_GUARD_EXE may only name an engine of preflight's table (name AND md5 checked) that the sidecar allows; anything else raises,
    so the guard can not replay with the wrong engine and call it a mismatch (or, worse, a pass)."""
    from bot import preflight as PF
    need = None
    try:
        with open(rep + SIDECAR, encoding="utf-8") as f:
            sc = json.load(f)
            if sc.get("aggro"):
                need = PF.AGGRO7_ENGINE if sc.get("cheat_scale_slots") else PF.AGGRO_ENGINE      # (6 Nov) aggro + graded cheat: aggro7
    except (OSError, ValueError):
        pass
    over = os.environ.get("WARROOM_GUARD_EXE")
    if over and over not in PF.PLAY_ENGINES:
        raise ValueError(f"WARROOM_GUARD_EXE={over!r} is not an engine of preflight.PLAY_ENGINES")
    if over and need and over != need:
        raise ValueError(f"the sidecar of {rep} has an aggro controller: it needs {need}, WARROOM_GUARD_EXE={over!r}")
    name = over or need or EXE
    _check_md5(name)
    return name


_MD5_OK: dict = {}


def _check_md5(name: str) -> None:
    from bot import preflight as PF
    import hashlib
    p = os.path.join(TRAINER, name)
    key = (p, os.path.getmtime(p))
    if key not in _MD5_OK:
        with open(p, "rb") as f:
            _MD5_OK[key] = hashlib.md5(f.read()).hexdigest()
    if _MD5_OK[key] != PF.PLAY_ENGINES[name]:
        raise ValueError(f"{p}: md5 {_MD5_OK[key]} is not the {PF.PLAY_ENGINES[name]} that preflight lists for {name}")


def parse_output(text: str) -> dict:
    """the headless run's text -> mismatch count, first mismatch frame, end time in s, whether the sidecar was read."""
    mm = re.findall(r"CRC Mismatch in Frame (\d+)", text)
    times = re.findall(r"Game Time: (\d+):(\d+)/(\d+):(\d+)", text)
    cur = tot = None
    if times:
        a, b, c, d = map(int, times[-1])
        cur, tot = a * 60 + b, c * 60 + d
    return {"mismatches": len(mm), "first_mismatch": int(mm[0]) if mm else None, "reached_s": cur, "total_s": tot,
            "sidecar_read": bool(re.search(r"sidecar=1", text))}


def judge(res: dict, length_s: float | None, need_sidecar: bool, has_sidecar: bool, tol: float = 2.0) -> str | None:
    """None when the replay is good, else the reason it is not."""
    if need_sidecar and not has_sidecar:
        return "no .wr.json sidecar next to the .rep (the AI's oil/no-cheat rules would be lost)"
    if has_sidecar and not res["sidecar_read"]:
        return "the engine did not read the sidecar"
    if res["mismatches"]:
        return f"CRC Mismatch at frame {res['first_mismatch']}"
    if res["total_s"] is None or res["reached_s"] != res["total_s"]:
        return f"replay did not play to its end ({res['reached_s']}/{res['total_s']} s)"
    if length_s is not None and abs(res["total_s"] - length_s) > tol:
        return f"replay ends at {res['total_s']} s, the recorded game {length_s:.0f} s"
    return None


def check_replay(rep: str, length_s: float | None, need_sidecar: bool = True, timeout: int = 1800) -> tuple[str | None, dict]:
    """headless replay of a copy of rep (+ sidecar) in the viewer's Trainer; returns (None | reason, parsed output)."""
    side = rep + SIDECAR
    has = os.path.isfile(side)
    rdir = os.path.join(TRAINER, "UserData", "Replays")
    name = f"guardchk_{os.getpid()}_{abs(hash(rep)) % 10**8}.rep"
    dst = os.path.join(rdir, name)
    try:
        shutil.copyfile(rep, dst)
        if has:
            shutil.copyfile(side, dst + SIDECAR)
        run = subprocess.run([os.path.join(TRAINER, exe_for(rep)), "-headless", "-nologo", "-wrstopat", "2500", "-replay", name], cwd=TRAINER,
                             capture_output=True, timeout=timeout, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        res = parse_output(run.stdout.decode(errors="replace") + run.stderr.decode(errors="replace"))
    finally:
        for p in (dst, dst + SIDECAR):
            if os.path.isfile(p):
                os.remove(p)
    return judge(res, length_s, need_sidecar, has), res


def write_bat(bats_dir: str, bname: str, rep_name: str, exe: str | None = None) -> str:
    exe = exe or EXE
    os.makedirs(bats_dir, exist_ok=True)
    path = os.path.join(bats_dir, bname)
    with open(path, "w", encoding="ascii", newline="\r\n") as f:
        f.write(f'@echo off\ncd /d {TRAINER}\nstart "" {exe} -nologo -win -replay "{rep_name}"\n')
    return path


def publish(rep_src: str, rep_name: str, bats_dir: str, bname: str, length_s: float | None, need_sidecar: bool = True) -> str | None:
    """the only way to hand a replay over: copy .rep + sidecar into the Replays folder, play that copy headless, write the bat only if
    it passes. Returns None on success, else the reason (and nothing is left behind)."""
    rdir = os.path.join(TRAINER, "UserData", "Replays")
    dst = os.path.join(rdir, rep_name)
    if os.path.abspath(rep_src) != os.path.abspath(dst):
        shutil.copyfile(rep_src, dst)
        if os.path.isfile(rep_src + SIDECAR):
            shutil.copyfile(rep_src + SIDECAR, dst + SIDECAR)
    why, _ = check_replay(dst, length_s, need_sidecar)
    if why is None:
        write_bat(bats_dir, bname, rep_name, exe_for(dst))
    return why
