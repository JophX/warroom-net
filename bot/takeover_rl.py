"""Take-over start episodes for RL (v1, 1 Nov): a game starts mid-way, the bot plays on as the pro who was playing.

The user's definition: a take-over = the bot starts at ANY point of a game and plays on as the player who was playing.
For RL it gives reward within minutes (jump-start) and lets the failure states (early collapse at 20-90 s, stalls at
6-10 min) be practised.  bot/online.py --takeover-mix P uses this module:

  sample(a, g)         which pro game, which seat, which moment F (seeded by the game number g, so a run is repeatable)
  make_drill(a, g, ..) the trainer's own take-over drill (warroom.trainer.make_takeover): the engine plays the real
                       replay in fast mode up to a frame and hands the pro's seat to the bot; the other seat is a ghost
                       that plays the real opponent's orders
  restore(pol, rec)    the policy's game memory at the moment of the hand-over (see the doc string)

Memory restore (a fresh Policy knows nothing of the game so far):
 * burn-in with real observations.  The engine hands the seat over BURN_S = 8 s of game time before F.  The bot sees
   every observation from then on (its recurrent core, up_has, last_frame are filled by running the policy on them) but
   sends no order until F and at least BURN_N = 8 decisions (the wait it asks for is cut to <= 1 s, so 8 s hold >= 8
   decisions).  These decisions are not learned from: they are context.  Cost: the pro's own orders of those 8 s are
   not played (the replay stopped for that seat at F - 8 s).
 * History (frames since each object was last ordered, order counts), prev (the previous order type) and the plan flags
   (plan_done/z_done: which entries of the build order are done) are rebuilt from the pro's recorded decisions before
   F - 8 s (the seat's extracted npz), by the very rules the live Policy applies to its own orders, so they are what
   the policy would hold had it played the game so far.  The plan, when --plan, is the seat's own plan from that game.
 * the game state the learner starts from (state0) is the Policy snapshot AFTER the restore, so the learner's replay
   of the stored log-probabilities begins from exactly what the game began from.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CACHE_DIR = os.environ.get("WARROOM_TAKEOVER_CACHE", "C:/WarRoomBot/wrdata/cache/takeover")      # the engine's take-over data per game (one headless run each)

def _trainer():
    """warroom.trainer, with its take-over cache at CACHE_DIR whatever WARROOM_DATA the importing script set first (several
    bot scripts setdefault it to different disks)."""
    from warroom import trainer as tr

    def cache(key: str) -> str:
        os.makedirs(CACHE_DIR, exist_ok=True)
        return os.path.join(CACHE_DIR, f"{key}.json.gz")
    tr._takeover_cache = cache
    tr.EXE = os.environ.get("WARROOM_TRAINER_EXE") or tr.EXE      # the build the games run on (the hosts' is WarRoomTrainer_e1x.exe)
    return tr

FPS = 60
BURN_N = 8
BURN_S = 8.0
DEFAULT_NPZ = r"C:\WarRoomBot\data\x_uvu,C:\WarRoomBot\data\x_v5,C:\WarRoomBot\data\all_maps_v4"
_CACHE: dict = {}


def npz_of(dirs: str, gid, slot) -> str | None:
    for d in dirs.split(","):
        p = os.path.join(d.strip(), f"{gid}_{slot}.npz")
        if os.path.isfile(p):
            return p
    return None


def eligible(src: str, map_name: str, npz_dirs: str = DEFAULT_NPZ, general: str = "USA") -> list:
    """Every seat that can be taken over: USA v USA on this map, the seat a vanilla `general` (the bot plays vanilla USA, as
    pick_plan(general=) assumes), the replay in `src`, the seat's decisions extracted (history and plan), and the engine's
    take-over data for the game made (python -m bot.takeover_rl prepare).  Sorted: the same list on every machine."""
    key = (src, map_name, npz_dirs, general)
    if key in _CACHE:
        return _CACHE[key]
    from bot.imitate import game_index
    tr = _trainer()
    out = []
    for gid, g in game_index().items():
        ps = g.get("players") or []
        if g.get("map") != map_name or len(ps) != 2 or any(p.get("side") != "USA" for p in ps):
            continue
        if not os.path.isfile(os.path.join(src, f"{gid}.rep.gz")) or not os.path.isfile(tr._takeover_cache(f"pro_{gid}")):
            continue
        for p in ps:
            z = npz_of(npz_dirs, gid, p["slot"])
            if p.get("general") == general and z:
                out.append({"gid": str(gid), "slot": int(p["slot"]), "name": p["name"], "dur": float(g["dur"]),
                            "won": bool(p.get("won")), "npz": z})
    out.sort(key=lambda e: (e["gid"], e["slot"]))
    _CACHE[key] = out
    return out


def sample(a, g: int) -> dict | None:
    """F is drawn uniformly in [--takeover-frames-min, --takeover-frames-max] s; the game among those that last at least
    --takeover-guard-s past F (the ghost plays the real opponent only up to the end of the replay; after that it idles).  If
    no game is that long the longest ones are used and F is pulled back to fit.  None if there is no eligible game."""
    el = eligible(a.takeover_src, a.map_name, a.takeover_npz)
    if not el:
        return None
    rng = np.random.default_rng([int(g), 61])
    lo, hi = max(a.takeover_frames_min, BURN_S + 2), max(a.takeover_frames_max, a.takeover_frames_min)
    t = float(rng.uniform(lo, hi))
    pool = [e for e in el if e["dur"] >= t + a.takeover_guard_s]
    if not pool:
        top = max(e["dur"] for e in el)
        pool = [e for e in el if e["dur"] == top]
        t = max(lo, min(t, top - a.takeover_guard_s))
    e = dict(pool[int(rng.integers(len(pool)))])
    e["F"] = int(round(t * FPS))
    e["F0"] = e["F"] - int(BURN_S * FPS)
    return e


def make_drill(a, rec: dict, session: str, unique: str) -> dict:
    """The trainer's take-over drill for this game, seat and moment; the bot takes the pro's seat (the engine hands it over at
    F0, the bot starts acting at F).  max_s counts from the game's start: F + --takeover-limit-min of play."""
    from bot import takeover as TO
    from bot.imitate import game_index
    tr = _trainer()
    idx = game_index()
    app = SimpleNamespace(buildlib=SimpleNamespace(game=lambda g: idx.get(str(g)), rep_dir=a.takeover_src),
                          gamedata=TO.gamedata(), library=None)
    d = tr.make_takeover(app, {"gid": rec["gid"]}, rec["F0"] / FPS, rec["name"], unique=unique)
    if abs(d["takeover"]["frame"] - rec["F0"]) > 5 * FPS:
        raise RuntimeError(f"take-over of {rec['gid']} moved from {rec['F0']} to {d['takeover']['frame']}")
    d["bots"] = [{"slot": rec["slot"]}]
    d["end_on_win"] = True
    d["max_s"] = rec["F"] / FPS + a.takeover_limit_min * 60
    d["session"] = session
    d.pop("state", None)
    d.pop("state_every", None)
    return d


def cleanup(drill: dict) -> None:
    """The staged replay and the ghost's order file are this game's own copies: gone with it."""
    tr = _trainer()
    rel = drill["takeover"]["replay"].replace("\\", os.sep)
    for p in (os.path.join(tr._dir("Replays", "warroom"), os.path.basename(rel)), drill["ghosts"][0]["file"], drill.get("path")):
        try:
            if p:
                os.remove(p)
        except OSError:
            pass


def seat_record(rec: dict, nt: int, nu: int):
    """The seat's decisions from its npz, light: frame, type, template, object ids ordered, whether kept, and its plan."""
    from bot.imitate import OT, keep_rows, plan_of, units_of, repeat_rows, COLLAPSE_REPEATS
    d = np.load(rec["npz"])
    typ = d["type"].astype(np.int64)
    n_rows = d["ent_n"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(n_rows)])
    ids = d["ids"].astype(np.int64)
    us = units_of(d)
    keep, _ = keep_rows(d, typ)
    tmpl = d["tmpl"].astype(np.int64)
    orders = []
    for j in range(len(typ)):
        u = us[j][(us[j] >= 0) & (us[j] < n_rows[j])]
        orders.append([int(x) for x in ids[off[j] + u]])
    # (3 Nov) the label set training samples: kept rows less the repeats it collapses (Data: keep & ~repeat_rows); the
    # game's plan and z_k are built over it (_file_parts), so the take-over's own plan and PlanState are too
    label = keep & ~repeat_rows(d, typ, keep) if COLLAPSE_REPEATS else keep
    bo, cum = plan_of(typ, tmpl, label, nt, nu)
    return {"frame": d["frame"].astype(np.int64), "type": typ, "tmpl": tmpl, "ids": orders, "keep": keep, "label": label,
            "plan": {"bo": bo, "cum": cum, "gid": rec["gid"], "name": rec["name"], "rule": "prefix", "npz": rec["npz"],
                     "slot": int(os.path.basename(rec["npz"])[:-4].split("_")[-1])}, "OT": OT}   # (3 Nov) a net model: net_plan_for


def restore(pol, sr: dict, F0: int) -> dict:
    """Overwrite what the burn-in's discarded decisions left in `pol` with what the game so far says: History, prev and the
    plan flags from the seat's own decisions before F0.  Returns counts for the log."""
    from bot.imitate import History
    OT = sr["OT"]
    m = np.nonzero(sr["frame"] < F0)[0]
    label = sr.get("label", sr["keep"])
    # (3 Nov parity, item 7) the books training kept: History over every click for hist "all" models, over the label set for
    # hist "kept" ones (history_arrays(d, keep)); prev and the gap's last frame from the last label row (PACE_KEPT: Data's
    # prev/gap run over the label set). Before, prev was the last row of any kind and last_frame stayed None (gap = F0).
    kept_books = getattr(pol, "books_kept", False)
    hist = History()
    for j in m:
        if label[j] or not kept_books:
            hist.record(int(sr["frame"][j]), int(sr["type"][j]), sr["ids"][j])
    pol.hist = hist
    ml = m[label[m]] if len(m) else m
    if len(ml):
        pol.prev, pol.last_frame = int(sr["type"][ml[-1]]), int(sr["frame"][ml[-1]])
    marked = 0
    if hasattr(pol, "plan_tr"):
        # (3 Nov) the pro's kept orders before F0 through the same PlanState play uses. Only the orders that make something:
        # training's z_k counts those and ignores the pro's cancels (a cancelled build and its rebuild are two plan entries), so
        # replaying a cancel would reopen an entry the pro's own plan never reopens (43% of rows 1 behind z_k on 96 games)
        from bot.imitate import PlanState, OT as _OT
        import torch
        tr = PlanState(pol.plan_bo, reopen=pol.plan_tr.reopen, sync=pol.plan_tr.sync_mode)   # the rule play uses
        for j in m:
            if label[j] and int(sr["type"][j]) in (_OT["construct"], _OT["queue_unit"], _OT["queue_upgrade"]) and int(sr["tmpl"][j]) >= 0:
                tr.order(int(sr["type"][j]), int(sr["tmpl"][j]))
        tr.last = tr.last_cancel = None
        marked = int(tr.marked.sum())
        pol.plan_tr = tr
        pol.plan_done = tr.done()
        pol.plan_marked = None
        pol.extra["z_done"][0] = torch.as_tensor(pol.plan_done, device=pol.extra["z_done"].device)
    v7 = v7_books(pol, sr, F0)
    seen = {}
    if getattr(pol, "seen_rec", None) is not None:
        # (12 Nov, memory-1011) the record of what the seat saw before F0, from its own decisions' observations in the file (the burn-in's
        # observations are already in it: merged, bot/seen_mem.Record.merge)
        from bot import seen_mem as SM
        fr = SM.Record.from_file(np.load(sr["plan"]["npz"]), F0)
        pol.seen_rec.merge(fr)
        seen = {"seen_obs": int(fr.n), "seen_types": int((pol.seen_rec.max > 0).sum())}
    return {"hist_objects": len(hist.last), "hist_orders": int(hist.counts.sum()), "plan_done": marked,
            **{"v7_" + k: v for k, v in v7.items()}, **seen}


def v7_books(pol, sr: dict, F0: int) -> dict:
    """(v7) For a model with the spawn input or z_rep v2: the seat's start and its made counts before F0 from its own file
    (Policy.v7_restore: file_spawn, file_made_count, what training shows that file's decisions). Called before the burn-in
    (its decisions then see the seat's start, not the grown base's mean, and the plan's places in that frame) and again at
    restore (the burn-in's draws were never sent). {} for any other model."""
    if getattr(pol, "made", None) is None and "spawn" not in getattr(pol, "extra", {}):
        return {}
    return pol.v7_restore(np.load(sr["plan"]["npz"]), F0)


def prepare(argv=None) -> int:
    """Make the engine's take-over data (one headless run of each replay, cached) for every seat that could be taken over, so
    that games side by side never make it at the same time.  Run it once per machine/data folder."""
    import argparse
    from bot import takeover as TO
    from bot.imitate import game_index
    tr = _trainer()
    ap = argparse.ArgumentParser(prog="python -m bot.takeover_rl prepare")
    ap.add_argument("--src", required=True)
    ap.add_argument("--map-name", required=True)
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--only", default="", help="comma-separated game ids")
    ap.add_argument("--general", default="USA")
    a = ap.parse_args(argv)
    idx = game_index()
    app = SimpleNamespace(buildlib=SimpleNamespace(game=lambda g: idx.get(str(g)), rep_dir=a.src), gamedata=TO.gamedata(), library=None)
    only = {x for x in a.only.split(",") if x}
    seen = set()
    for gid, g in idx.items():
        ps = g.get("players") or []
        if g.get("map") != a.map_name or len(ps) != 2 or any(p.get("side") != "USA" for p in ps) or (only and str(gid) not in only):
            continue
        p = next((p for p in ps if p.get("general") == a.general and npz_of(a.npz, gid, p["slot"])), None)
        if not p or not os.path.isfile(os.path.join(a.src, f"{gid}.rep.gz")) or gid in seen:
            continue
        seen.add(gid)
        if os.path.isfile(tr._takeover_cache(f"pro_{gid}")):
            print(gid, "cached", flush=True)
            continue
        try:
            d = tr.make_takeover(app, {"gid": gid}, 60.0, p["name"], unique="prep")
            cleanup(d)
            print(gid, "made", flush=True)
        except Exception as e:      # a replay our build drifts from, or one too short: not a source
            print(gid, "skipped:", repr(e)[:200], flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        sys.exit(prepare(sys.argv[2:]))
    print(__doc__)
