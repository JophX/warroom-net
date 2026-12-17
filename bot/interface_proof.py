"""Interface proof over many games (30 Oct): does our bot interface reproduce top players' games?

    python -m bot.interface_proof --games 200 --parallel 48 [--maps all] [--min-minutes 8] [--data DIR] [--out FILE]
    python -m bot.interface_proof --summary FILE

For each player-game, four runs of the same replay through the same extraction pass (gate_engine.one_game):
  ref    the replay as it is (the reference state)
  exact  the player's recorded commands removed, our interface's orders sent instead from the training labels, with
         the player's exact click, rotation and selection order (tests everything but placement precision)
  kept   as exact, only the rows training keeps (tests "the rows we drop make no observable difference")
  grid   as exact but points/rotations as the model can express them (click grid, angle bins)
Each run records every object's position and health every STATE_EVERY frames (-wrstate); the first sample where a
run's state differs from ref is reported, with what differed, and the game's own CRC check (first mismatch frame).
Runs anywhere the trainer runs (on hosta under Wine). One JSON line per player-game in --out, written as it finishes.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODES = {"exact": "all_exact", "kept": "kept_exact", "grid": "all", "offset": "all_offset"}


def read_state(path: str) -> dict:
    """A -wrstate file: {"samples": [[frame, [[id, x, y, hp, flags], ...]], ...], "objects": {id: [template, ...]}}."""
    samples, objects = [], {}
    if not path or not os.path.isfile(path):
        return {"samples": samples, "objects": objects}
    with open(path, encoding="utf-8") as f:
        first = True
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                break
            if first:
                first = False
                continue
            if "end" in row:
                continue
            for oid, tmpl, pl in row.get("new") or []:
                objects[oid] = [tmpl, pl]
            samples.append([row["f"], row["o"]])
    return {"samples": samples, "objects": objects}


def one(npz: str, work: str, modes: tuple = tuple(MODES)) -> dict:
    from bot import gate_engine as G
    gid, slot = os.path.basename(npz)[:-4].split("_")
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    res = {"game": gid, "slot": slot}
    try:
        # the reference run also logs the group each order was applied to: the exact runs select in that order
        groups = os.path.join(work, f"{gid}_{slot}.groups.txt")
        if os.path.isfile(groups):
            os.remove(groups)
        os.environ.pop("WARROOM_PROOF_GROUPS", None)
        os.environ["WARROOM_GROUP_LOG"] = groups
        ref = G.one_game(npz, work, proof="ref")
        os.environ.pop("WARROOM_GROUP_LOG", None)
        os.environ["WARROOM_PROOF_GROUPS"] = groups
        if "skipped" in ref:
            return {**res, "skipped": ref["skipped"]}
        real = read_state(ref["state"])
        # (29 Oct) only the game itself: the run goes on a moment past the replay's end, when the leaving player's
        # objects are gone in the reference (7 of the 300 varied games "differed" 0.7-1.7 s after their end)
        end = ref["game_end"]
        real["samples"] = [s for s in real["samples"] if s[0] <= end]
        res.update({"end_s": round(ref["game_end"] / 60, 1), "samples": len(real["samples"]), "ref_crc": ref["mismatch"]})
        if not real["samples"]:
            # (29 Oct) a reference with no samples compares nothing, and nothing compared reads as "identical to the end":
            # v16_29games.jsonl reported 29/29 that way. It is an error, never a pass
            return {**res, "error": "the reference run recorded no state samples: nothing to compare"}
        for name, mode in MODES.items():
            if name not in modes:
                continue
            r = G.one_game(npz, work, proof=mode)
            ours = read_state(r["state"])
            ours["samples"] = [s for s in ours["samples"] if s[0] <= end]
            dif = G.first_difference(real, ours)
            if not dif.get("frame") and len(ours["samples"]) < len(real["samples"]):
                # the run stopped early (crash, hang, a missing file): what wasn't recorded didn't match
                fr = ours["samples"][-1][0] if ours["samples"] else 0
                dif = {"frame": int(fr), "what": "run ended early", "compared": len(ours["samples"])}
            sent = [x for x in r["recs"] if x["g"] == 2]
            res[name] = {"first_diff_s": round(dif["frame"] / 60, 1) if dif.get("frame") is not None else None,
                         "what": dif.get("what"), "template": dif.get("template"),
                         "detail": {k: v for k, v in dif.items() if k not in ("frame", "what", "template")},
                         "crc_s": round(r["mismatch"] / 60, 1) if r["mismatch"] else None,
                         "orders": len(sent), "refused": sum(1 for x in sent if x["result"] not in ("sent", "rewritten"))}
            if os.path.isfile(r["state"] or ""):
                os.remove(r["state"])
        if os.path.isfile(ref["state"] or ""):
            os.remove(ref["state"])
    except Exception as e:                                          # one bad game must not stop the batch
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    res["seconds"] = round(time.time() - t0, 1)
    return res


def pick(data: str, games: int, maps: str, min_minutes: float, seed: int = 0) -> list[str]:
    """Player-games spread over maps (round robin), each at least min_minutes long, top players' files."""
    from bot.imitate import game_index
    ix = game_index()
    by_map = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(data, "*.npz"))):
        gid = os.path.basename(f).split("_")[0]
        g = ix.get(gid, {})
        if maps != "all" and g.get("map") not in maps.split(","):
            continue
        if (g.get("dur") or 0) < min_minutes * 60:
            continue
        by_map[g.get("map") or "?"].append(f)
    rng = random.Random(seed)
    for v in by_map.values():
        rng.shuffle(v)
    out, k = [], 0
    names = sorted(by_map)
    while len(out) < games and any(by_map[m] for m in names):
        m = names[k % len(names)]
        if by_map[m]:
            out.append(by_map[m].pop())
        k += 1
    return out


LENGTHS = [(0, 300, "<5 min"), (300, 600, "5-10 min"), (600, 1200, "10-20 min"), (1200, 10 ** 9, "20+ min")]


def length_band(dur) -> str:
    return next(n for lo, hi, n in LENGTHS if lo <= (dur or 0) < hi)


def traits(f: str, ix: dict) -> set:
    """What a player-game covers: its map, length band, the tested player's general, the opponent's, and pairs."""
    gid, slot = os.path.basename(f)[:-4].split("_")
    g = ix.get(gid, {})
    me = next((p for p in g.get("players", []) if str(p.get("slot")) == slot), {})
    op = next((p for p in g.get("players", []) if str(p.get("slot")) != slot), {})
    m, L, gm, go = g.get("map", "?"), length_band(g.get("dur")), me.get("general", "?"), op.get("general", "?")
    return {("map", m), ("len", L), ("gen", gm), ("vs", go), ("map-len", m, L), ("map-gen", m, gm), ("matchup", gm, go)}


def pick_varied(data: str, games: int, seed: int = 0) -> list[str]:
    """(29 Oct: "a more variety of maps and match lengths and armies, to catch everything") Greedy coverage:
    each pick adds the most not-yet-covered traits (maps, length bands, generals on both sides, map x length, map x
    general, matchups); once everything is covered, the rest are random."""
    from bot.imitate import game_index
    ix = game_index()
    files = sorted(glob.glob(os.path.join(data, "*.npz")))
    random.Random(seed).shuffle(files)
    tr = {f: traits(f, ix) for f in files}
    seen, out = set(), []
    while len(out) < games and tr:
        f = max(tr, key=lambda x: len(tr[x] - seen))
        if not tr[f] - seen:
            break
        out.append(f)
        seen |= tr.pop(f)
    rest = [f for f in files if f in tr]
    out += rest[:max(0, games - len(out))]
    print(f"varied pick: {len(out)} player-games covering {len({t for t in seen if t[0] == 'map'})} maps, "
          f"{len({t for t in seen if t[0] == 'gen'})} generals, {len({t for t in seen if t[0] == 'matchup'})} matchups, "
          f"{len({t for t in seen if t[0] == 'len'})} length bands", flush=True)
    return out


def summary(path: str):
    from bot.imitate import game_index
    ix = game_index()
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if "exact" in r]
    print(f"{len(rows)} player-games ({len(ok)} complete, {sum(1 for r in rows if 'skipped' in r)} skipped, "
          f"{sum(1 for r in rows if 'error' in r)} errors); maps: {len({ix.get(r['game'], {}).get('map') for r in ok})}")
    for name in MODES:
        if not all(name in r for r in ok):
            continue
        fd = [r[name]["first_diff_s"] if r[name]["first_diff_s"] is not None else r["end_s"] for r in ok]
        full = sum(1 for r in ok if r[name]["first_diff_s"] is None)
        frac = [f / max(1e-6, r["end_s"]) for f, r in zip(fd, ok)]
        print(f"  {name:5s}: identical to the end {full}/{len(ok)}; first difference median {np.median(fd):.0f} s, "
              f"p10 {np.percentile(fd, 10):.0f} s; median share of the game identical {np.median(frac):.0%}")
    by = defaultdict(list)
    for r in ok:
        by[ix.get(r["game"], {}).get("map", "?")].append(r)
    print("  by map (exact): games, identical to end, median first difference / median length")
    for m, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        fd = [r["exact"]["first_diff_s"] if r["exact"]["first_diff_s"] is not None else r["end_s"] for r in rs]
        print(f"     {m[:38]:38s} {len(rs):3d}  {sum(1 for r in rs if r['exact']['first_diff_s'] is None):3d}  "
              f"{np.median(fd):5.0f} s / {np.median([r['end_s'] for r in rs]):5.0f} s")
    for key, label in (("gen", "general"), ("len", "length")):
        by = defaultdict(list)
        for r in ok:
            f = f"{r['game']}_{r['slot']}.npz"
            by[next(t[1] for t in traits(f, ix) if t[0] == key)].append(r)
        print(f"  by {label} (exact): " + ", ".join(
            f"{k} {sum(1 for r in rs if r['exact']['first_diff_s'] is None)}/{len(rs)}" for k, rs in sorted(by.items())))
    whats = defaultdict(int)
    for r in ok:
        if r["exact"]["first_diff_s"] is not None:
            whats[(r["exact"]["what"], r["exact"]["template"])] += 1
    print("  what differs first (exact), most common:", sorted(whats.items(), key=lambda kv: -kv[1])[:12])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--maps", default="all")
    ap.add_argument("--min-minutes", type=float, default=0)
    ap.add_argument("--data", default=os.environ.get("WARROOM_DATA", r"C:\WarRoomBot\data\all_maps_v4"))
    ap.add_argument("--work", default=os.environ.get("WARROOM_PROOF_WORK", r"C:\WarRoomBot\eval\proof"))
    ap.add_argument("--out", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--modes", default="exact,kept,grid")
    ap.add_argument("--ids", default="", help="these player-games only (gid_slot,...), e.g. to re-run known failures")
    ap.add_argument("--varied", action="store_true", help="cover every map, length band, general and matchup first")
    a = ap.parse_args(argv)
    if a.summary:
        return summary(a.summary)
    if a.ids:
        files = [os.path.join(a.data, i + ".npz") for i in a.ids.split(",")]
    elif a.varied:
        files = pick_varied(a.data, a.games)
    else:
        files = pick(a.data, a.games, a.maps, a.min_minutes)
    out = a.out or os.path.join(a.work, "proof_results.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)   # 29 Oct: a fresh --work died on open(out)
    done = set()
    if os.path.isfile(out):                                          # resumable: skip what's already measured
        done = {(r["game"], r["slot"]) for r in map(json.loads, open(out, encoding="utf-8")) if r}
    todo = [f for f in files if tuple(os.path.basename(f)[:-4].split("_")) not in done]
    print(f"{len(files)} player-games picked ({len(todo)} to run) over {len({os.path.basename(f) for f in files})} files", flush=True)
    from bot import jobs
    with ProcessPoolExecutor(a.parallel) as ex, open(out, "a", encoding="utf-8") as fo:
        futs = {ex.submit(one, f, os.path.join(a.work, f"w{k % a.parallel}"), tuple(a.modes.split(","))): f
                for k, f in enumerate(todo)}
        for n, fu in enumerate(as_completed(futs)):
            r = fu.result()
            fo.write(json.dumps(r, default=str) + "\n")
            fo.flush()
            ex_ = r.get("exact", {})
            print(f"[{n + 1}/{len(todo)}] {r['game']}_{r['slot']} ({r.get('end_s')} s): exact {ex_.get('first_diff_s')} "
                  f"kept {r.get('kept', {}).get('first_diff_s')} grid {r.get('grid', {}).get('first_diff_s')} "
                  f"{r.get('skipped') or r.get('error') or ''} [{r['seconds']} s]", flush=True)
            jobs.update("proof", "Interface proof: pro games through the bot interface", n + 1, len(todo), "games")
    jobs.finish("proof")
    summary(out)


if __name__ == "__main__":
    main()
