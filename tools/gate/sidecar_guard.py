"""The `.rep.wr.json` sidecar is part of a bot replay (oil capture, no-cheat AI slots): a re-simulation without it drifts at ~frame 4200 on
nocheat+oil levels and keeps ~60 s (4 Nov replay audit). Every place that re-simulates a .rep goes through here:
  need_sidecar(level)            easy needs none; every other level does (env NEED_SIDECAR=0/1 overrides)
  sidecar_of(rep)                path of <rep>.wr.json (rep may be x.rep or x.rep.gz)
  stage(rep, dst_rep, need)      copy the sidecar next to dst_rep (the file the engine plays); SidecarMissing when needed and absent
  length_problem(sim, length_s)  None, or why the re-simulated length is not the recorded one (+-2 s, as bot/replay_guard.py)
"""
import os
import shutil


class SidecarMissing(RuntimeError):
    pass


def need_sidecar(level: str = "") -> bool:
    e = os.environ.get("NEED_SIDECAR")
    if e in ("0", "1"):
        return e == "1"
    return bool(level) and level.split("_")[0].split("+")[0] != "easy"


def sidecar_of(rep: str) -> str:
    return (rep[:-3] if rep.endswith(".gz") else rep) + ".wr.json"


def stage(rep: str, dst_rep: str, need: bool) -> bool:
    """Copy rep's sidecar to dst_rep + '.wr.json' (a stale one there is removed first). Returns whether one was copied."""
    dst = dst_rep + ".wr.json"
    if os.path.isfile(dst):
        os.remove(dst)
    src = sidecar_of(rep)
    if os.path.isfile(src):
        shutil.copyfile(src, dst)
        return True
    if need:
        raise SidecarMissing(f"{src} is missing: this level's replays cannot be re-simulated without their .wr.json sidecar")
    return False


def length_problem(sim, length_s, tol: float = 2.0):
    """sim = the engine's [seconds reached, seconds in the replay] (bot.extract sim['game_time'])."""
    if not sim or not sim.get("game_time"):
        return "the re-simulation reported no game time"
    reached, total = sim["game_time"]
    if abs(reached - total) > tol:
        return f"re-simulation stopped at {reached} s of {total} s"
    if length_s is not None and abs(total - length_s) > tol:
        return f"replay is {total} s, the recorded game {length_s:.0f} s"
    return None
