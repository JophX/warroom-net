"""Pro push / bank / dozer / Ranger / transport statistics, USA v USA on same-terrain CXN maps (analysis only).

    python tools/pro_push_stats.py [--limit N] [--top-only] [--out docs/PRO_PUSH_STATS.md]

Data: per-decision extraction shards (C:\\WarRoomBot\\data\\x_*\\<game>_<slot>.npz; one row per order the player gave, with
the player's own entity list and scalars), games from the index C:\\WarRoomBot\\data\\_modal_stage_s1\\index_e1x.json.
Time = frame / 60 s (checked against game duration).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

D = r"C:\WarRoomBot\data"
INDEX = os.path.join(D, "_modal_stage_s1", "index_e1x.json")
TEMPL = os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")
FPS = 60.0
# same-terrain CXN maps (memory: terrain byte-identical); "nomoney" variants and 2v2 are excluded (different economy / mode)
MAPS = {"!1v1 cxn 3 oils", "!1v1 cxn", "!!1v1 cxn", "! 1v 1 cxn", "!1v1 cxn - no rules", "!1v1 cxn ap official"}
# entity columns (bot/obs_spec.py ENTITY)
C = dict(rel=1, x=2, y=3, hp=7, built=8, structure=19, infantry=20, vehicle=21, aircraft=22, worker=23, cost=26,
         contained=15, goal_x=42, goal_y=43, attacking=44, inside=45)
PUSH_MIN = 4          # combat units in the enemy half to call it a push
END_MIN = 2           # a push ends when fewer than this stay in the enemy half ...
END_HOLD = 15.0       # ... for this many seconds
NAMES = [r[0] for r in json.load(open(TEMPL, encoding="utf-8"))]
ORD_ENTER, ORD_EVAC, ORD_EXIT = 19, 20, 21
ORD_DROP = (39, 40)


def shard_index():
    have = {}
    for d in os.listdir(D):
        p = os.path.join(D, d)
        if d.startswith("x_") and os.path.isdir(p) and "raw" not in d:
            for f in os.listdir(p):
                if f.endswith(".npz"):
                    have.setdefault(f, p)
    return have


def kinds():
    k = np.zeros((len(NAMES), 5), bool)          # dozer, ranger, humvee, chinook, noncombat
    for i, s in enumerate(NAMES):
        k[i, 0] = "Dozer" in s and "Vehicle" in s
        k[i, 1] = "InfantryRanger" in s
        k[i, 2] = "VehicleHumvee" in s
        k[i, 3] = "VehicleChinook" in s
        k[i, 4] = k[i, 0] or k[i, 3] or "Supply" in s
    return k


K = kinds()
CC = np.array(["CommandCenter" in s for s in NAMES], bool)


def base_of(z):
    """Own start position: the Command Center in the first rows that show one."""
    n = z["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
    for r in range(min(len(n), 40)):
        e = z["ent"][off[r]:off[r + 1]]; t = z["ent_tmpl"][off[r]:off[r + 1]].astype(np.int64)
        if len(t):
            m = (e[:, C["rel"]] == 0) & CC[np.clip(t, 0, len(CC) - 1)]
            if m.any():
                return float(e[m, C["x"]].astype(np.float32).mean()), float(e[m, C["y"]].astype(np.float32).mean())
    return None


def analyze(args):
    gid, slot, other, dur, path, opath = args
    z = np.load(os.path.join(path, f"{gid}_{slot}.npz"))
    # (opath may be the enemy base (x, y) itself: bot games have no shard for the AI's side; tools/bot_replay_audit.py)
    me, en = base_of(z), (tuple(opath) if isinstance(opath, tuple) else base_of(np.load(os.path.join(opath, f"{gid}_{other}.npz"))))
    if me is None or en is None:
        return None
    fr = z["frame"].astype(np.float64) / FPS
    n = z["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
    ent = z["ent"].astype(np.float32); tm = z["ent_tmpl"].astype(np.int64)
    sc = z["scalars"]; typ = z["type"]; tgt = z["target"]
    R = len(fr)
    out = dict(gid=gid, slot=slot, dur=dur, rows=R, rep_s=float(fr[-1]))
    bank = sc[:, 0].astype(np.float64)
    bank[(bank > 30000) | (bank < 0)] = np.nan          # a few rows hold garbage money (up to ~1e7); not real bank
    dozer = np.zeros(R); ranger = np.zeros(R); inf = np.zeros(R); army = np.zeros(R); armyv = np.zeros(R)
    cont_t = np.zeros(R); inside_inf = np.zeros(R); npush = np.zeros(R); pushv = np.zeros(R)
    for r in range(R):
        e = ent[off[r]:off[r + 1]]; t = tm[off[r]:off[r + 1]]
        if not len(e):
            continue
        own = (e[:, C["rel"]] == 0) & (e[:, C["hp"]] > 0)
        st = e[:, C["structure"]] > 0
        unit = own & ~st & (e[:, C["built"]] >= 1)
        kk = K[np.clip(t, 0, len(K) - 1)]
        dozer[r] = (unit & kk[:, 0]).sum(); ranger[r] = (unit & kk[:, 1]).sum()
        inf[r] = (unit & (e[:, C["infantry"]] > 0)).sum()
        comb = unit & ~kk[:, 4] & ((e[:, C["infantry"]] > 0) | (e[:, C["vehicle"]] > 0) | (e[:, C["aircraft"]] > 0))
        army[r] = comb.sum(); armyv[r] = e[comb, C["cost"]].sum() * 1000
        carriers = unit & (kk[:, 2] | kk[:, 3])
        cont_t[r] = e[carriers, C["contained"]].sum()
        inside_inf[r] = (unit & (e[:, C["infantry"]] > 0) & (e[:, C["inside"]] > 0)).sum()
        x, y = e[:, C["x"]], e[:, C["y"]]
        dme = np.hypot(x - me[0], y - me[1]); den = np.hypot(x - en[0], y - en[1])
        ine = comb & (den < dme) & (e[:, C["inside"]] == 0)
        npush[r] = ine.sum(); pushv[r] = e[ine, C["cost"]].sum() * 1000
    pushes = []; cur = None; low_since = None
    for r in range(R):
        tt = fr[r]
        if cur is None:
            if npush[r] >= PUSH_MIN:
                cur = dict(start=tt, army=army[r], armyv=armyv[r], grp=npush[r], grpv=pushv[r])
                low_since = None
        else:
            if tt - cur["start"] <= 20 and npush[r] > cur["grp"]:   # committed group = peak in the enemy half in the first 20 s
                cur["grp"], cur["grpv"] = npush[r], pushv[r]
            if npush[r] < END_MIN:
                if low_since is None:
                    low_since = tt
                if tt - low_since >= END_HOLD or r == R - 1:
                    cur["end"] = low_since; cur["army_end"] = army[r]; cur["armyv_end"] = armyv[r]
                    pushes.append(cur); cur = None
            else:
                low_since = None
    if cur is not None:
        cur["end"] = None; pushes.append(cur)
    out["pushes"] = [dict(start=p["start"], end=p["end"], army=p["army"], armyv=p["armyv"], grp=p["grp"], grpv=p["grpv"],
                          army_end=p.get("army_end"), armyv_end=p.get("armyv_end")) for p in pushes]
    g = np.arange(0, max(dur, fr[-1]) + 1, 5.0)
    idx = np.clip(np.searchsorted(fr, g, side="right") - 1, 0, R - 1)
    out["grid"] = g; out["bank"] = bank[idx]; out["dozer"] = dozer[idx]; out["ranger"] = ranger[idx]
    out["inf"] = inf[idx]; out["army"] = army[idx]
    out["max_cont"] = float(cont_t.max()); out["frac_cont"] = float((cont_t > 0).mean())
    out["max_inside_inf"] = float(inside_inf.max())
    out["n_enter"] = int((typ == ORD_ENTER).sum()); out["n_evac"] = int((typ == ORD_EVAC).sum())
    out["n_exit"] = int((typ == ORD_EXIT).sum()); out["n_drop"] = int(np.isin(typ, ORD_DROP).sum())
    eh = ec = eo = 0
    for r in np.nonzero(typ == ORD_ENTER)[0]:
        j = int(tgt[r])
        if 0 <= j < n[r]:
            nm = NAMES[int(tm[off[r] + j])]
            if "VehicleHumvee" in nm: eh += 1
            elif "VehicleChinook" in nm: ec += 1
            else: eo += 1
    out["enter_humvee"], out["enter_chinook"], out["enter_other"] = eh, ec, eo
    return out


def q(a, p):
    a = [v for v in a if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.percentile(a, p)) if a else float("nan")


def med_iqr(a, fmt="{:.0f}"):
    a = [v for v in a if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not a:
        return "n=0"
    f = fmt.format
    return f"{f(q(a, 50))} [{f(q(a, 25))}-{f(q(a, 75))}] (n={len(a)})"


def mmss(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=r"C:\Users\you\WarRoom\docs\PRO_PUSH_STATS.md")
    a = ap.parse_args()
    try:
        import psutil; psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception:
        pass
    G = json.load(open(INDEX, encoding="utf-8")); G = G.get("games", G)
    have = shard_index()
    jobs = []; ngames = 0
    for gid, g in G.items():
        ps = g["players"]
        if g["map"] not in MAPS or len(ps) != 2 or any(p["side"] != "USA" for p in ps):
            continue
        if any(f"{gid}_{p['slot']}.npz" not in have for p in ps):
            continue
        if a.top_only and not all(p.get("top") for p in ps):
            continue
        ngames += 1
        for p, o in ((ps[0], ps[1]), (ps[1], ps[0])):
            jobs.append((gid, p["slot"], o["slot"], g["dur"], have[f"{gid}_{p['slot']}.npz"], have[f"{gid}_{o['slot']}.npz"]))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{ngames} games, {len(jobs)} player-games", flush=True)
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(analyze, jobs, chunksize=4)):
            if r: res.append(r)
            if i % 100 == 0: print(i, flush=True)
    mp = {}
    for gid, s, *_ in jobs:
        mp[(gid, s)] = G[gid]["map"]
    top = {(gid, s): next(p for p in G[gid]["players"] if p["slot"] == s).get("top") for gid, s, *_ in jobs}
    L = []; w = L.append
    w("# Pro push, bank and unit statistics (USA v USA, same-terrain CXN maps)\n")
    w(f"Script: `tools/pro_push_stats.py` (`python tools/pro_push_stats.py{' --top-only' if a.top_only else ''}`). Analysis only, read from the extracted shards.\n")
    maps = {}
    for r in res:
        maps[mp[(r['gid'], r['slot'])]] = maps.get(mp[(r['gid'], r['slot'])], 0) + 1
    w(f"Sample: **{len(res)} player-games** from {len({r['gid'] for r in res})} games; flagged top players: {sum(1 for r in res if top[(r['gid'], r['slot'])])} player-games. "
      f"Maps (player-games): {maps}. Median game length {mmss(q([r['dur'] for r in res], 50))}.\n")
    w("Time = frame/60. The shards hold one row per order the player gave (median %d rows per player-game), so positions are sampled when pros act; state is carried forward between rows.\n" % q([r['rows'] for r in res], 50))
    w("## Definitions\n")
    w("- Combat unit: own, finished, non-structure infantry/vehicle/aircraft, excluding Dozers, Chinooks and supply units. Units inside a transport do not count as in the enemy half.\n"
      f"- Enemy half: closer (Euclid, normalised map coords) to the enemy Command Center than to the own one. Both start bases come from the first rows of the two players' own shards.\n"
      f"- A push starts at the first row with >= {PUSH_MIN} combat units in the enemy half. It ends when fewer than {END_MIN} stay there for >= {END_HOLD:.0f} s (retreat or wipe). The next push needs the previous one to have ended. (Attack orders are not used as a condition; the position test alone.)\n"
      "- Army at push = all own combat units (count, $) at the start row; committed = peak count in the enemy half in the first 20 s ($ = their cost).\n"
      "- Failed/ended push = ended with the game running >= 30 s afterwards. 'Hurt' = army value at the end <= 70% of the value at the start.\n")
    w("## 1. Pushes\n")
    w("| push | player-games reaching it | start min:s, median [IQR] | army units at start | army $ at start | committed units | committed $ |\n|---|---|---|---|---|---|---|")
    for k in range(3):
        ps = [r["pushes"][k] for r in res if len(r["pushes"]) > k]
        w(f"| {k+1} | {len(ps)} of {len(res)} | {mmss(q([p['start'] for p in ps],50))} [{mmss(q([p['start'] for p in ps],25))}-{mmss(q([p['start'] for p in ps],75))}] | "
          f"{med_iqr([p['army'] for p in ps])} | {med_iqr([p['armyv'] for p in ps])} | {med_iqr([p['grp'] for p in ps])} | {med_iqr([p['grpv'] for p in ps])} |")
    npush = [len(r["pushes"]) for r in res]
    w(f"\nPushes per player-game: median {q(npush,50):.0f}, IQR {q(npush,25):.0f}-{q(npush,75):.0f}, max {max(npush)}.\n")
    w("## 2. After a failed push\n")
    gaps = []; gaps_hurt = []; gs2s = []; rebuild = []; fails = 0; allp = 0
    for r in res:
        P = r["pushes"]
        for i, p in enumerate(P):
            allp += 1
            if p["end"] is None or p["end"] > r["dur"] - 30:
                continue
            fails += 1
            hurt = p["armyv_end"] is not None and p["armyv"] > 0 and p["armyv_end"] <= 0.7 * p["armyv"]
            if i + 1 < len(P):
                gaps.append(P[i + 1]["start"] - p["end"]); gs2s.append(P[i + 1]["start"] - p["start"])
                rebuild.append((P[i + 1]["army"], P[i + 1]["armyv"], p["army"]))
                if hurt: gaps_hurt.append(P[i + 1]["start"] - p["end"])
    w(f"Pushes in total: {allp}; ended with the game continuing: {fails}; of those followed by another push: {len(gaps)}.\n")
    w(f"- Push end to next push start (s): {med_iqr(gaps)}\n- Push start to next push start (s): {med_iqr(gs2s)}\n"
      f"- Push end to next push start, only pushes that cost >= 30% of army value: {med_iqr(gaps_hurt)}\n"
      f"- Army at the following push: units {med_iqr([x[0] for x in rebuild])}, $ {med_iqr([x[1] for x in rebuild])}; the failed push's army at its start: units {med_iqr([x[2] for x in rebuild])}.\n")
    w("## 3. Bank (unspent money) per 2-minute bin\n")
    w("Median over player-games of the within-bin median (with IQR); pooled p90 and p99 of all 5-s samples; share of samples above $3,000 and $5,000.\n")
    w("| bin | player-games | median of games [IQR] | pooled p90 | pooled p99 | > $3,000 | > $5,000 |\n|---|---|---|---|---|---|---|")
    nb = int(q([r["dur"] for r in res], 90) // 120) + 1
    for b in range(min(nb, 15)):
        per = []; pool = []
        for r in res:
            m = (r["grid"] >= b * 120) & (r["grid"] < b * 120 + 120) & (r["grid"] <= r["rep_s"])
            if m.sum() >= 3:
                per.append(float(np.nanmedian(r["bank"][m]))); pool.extend(r["bank"][m][~np.isnan(r["bank"][m])].tolist())
        if len(per) < 20: continue
        pool = np.array(pool)
        w(f"| {b*2}-{b*2+2} min | {len(per)} | {q(per,50):.0f} [{q(per,25):.0f}-{q(per,75):.0f}] | {q(pool,90):.0f} | {q(pool,99):.0f} | {100*(pool>3000).mean():.0f}% | {100*(pool>5000).mean():.0f}% |")
    w("\nThe 0-2 min bin includes the $10,000 starting cash before it is spent. Money readings above $30,000 or negative (garbage rows) are dropped.\n")
    w("## 4. Dozers, infantry, Rangers over time (own count; within-bin median per game, then median [IQR] over player-games)\n")
    w("| bin | dozers | Rangers | all infantry | combat units |\n|---|---|---|---|---|")
    for b in range(min(nb, 15)):
        cols = {k: [] for k in ("dozer", "ranger", "inf", "army")}
        for r in res:
            m = (r["grid"] >= b * 120) & (r["grid"] < b * 120 + 120) & (r["grid"] <= r["rep_s"])
            if m.sum() >= 3:
                for k in cols: cols[k].append(float(np.median(r[k][m])))
        if len(cols["dozer"]) < 20: continue
        w(f"| {b*2}-{b*2+2} min | " + " | ".join(med_iqr(cols[k]) for k in ("dozer", "ranger", "inf", "army")) + " |")
    md = [float(r["dozer"].max()) for r in res]; mr = [float(r["ranger"].max()) for r in res]
    w(f"\nPeak dozers alive in a game: {med_iqr(md)}, p90 {q(md,90):.0f}, max {max(md):.0f}. Peak Rangers alive: {med_iqr(mr)}, p90 {q(mr,90):.0f}.\n")
    w("### Loading infantry into Humvees / Chinooks\n")
    anyc = sum(1 for r in res if r["max_cont"] > 0)
    w(f"- Player-games where a Humvee/Chinook ever held units: {anyc} of {len(res)} ({100*anyc/len(res):.0f}%); peak units inside carriers: {med_iqr([r['max_cont'] for r in res])}; share of order rows with something loaded: {100*np.mean([r['frac_cont'] for r in res]):.1f}%.")
    w(f"- Enter orders per player-game: {med_iqr([float(r['n_enter']) for r in res])}; total {sum(r['n_enter'] for r in res)}, of which target a Humvee {sum(r['enter_humvee'] for r in res)}, a Chinook {sum(r['enter_chinook'] for r in res)}, other/unresolved {sum(r['enter_other'] for r in res)}. "
      f"Evacuate {sum(r['n_evac'] for r in res)}, exit {sum(r['n_exit'] for r in res)}, combat drop {sum(r['n_drop'] for r in res)}.")
    w(f"- Peak infantry inside any vehicle/building at once: {med_iqr([r['max_inside_inf'] for r in res])}.\n")
    open(a.out, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
