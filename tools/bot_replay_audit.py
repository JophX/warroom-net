"""Audit of the bot's play from game data, against the pros (analysis only; no games, no training).

    # 1. pros (PC; reads the extraction shards like tools/pro_push_stats.py):
    python tools/bot_replay_audit.py pro --out pro_facts.jsonl [--limit N] [--workers 3]
    # 2. bot games (hosta, after bot.extract re-simulated the gate .rep files: tools/rs_extract.py on the host gives npz/<label>_<slot>.npz):
    python tools/bot_replay_audit.py bot --npz DIR --manifest manifest.json --spawns pro_facts.jsonl --out bot_facts.jsonl
    # 3. the document:
    python tools/bot_replay_audit.py report --pro pro_facts.jsonl --bot bot_facts.jsonl --out docs/BOT_REPLAY_AUDIT.md

manifest.json: {label: {"model": "v6"|"v7"|"la05", "level": "medium"|"hard", "res": {the game's res.jsonl row}}}.
One facts row per player-game. Definitions of pushes, bank, dozers, loading are tools/pro_push_stats.py's (analyze() is called as is).
Everything is read from the shard rows (one row per order the player gave; state carried forward between rows), so a position is
the one at the time of the player's order; coordinates are map-normalised (0..1), distances are reported x100 (1 = 1% of the map side).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pro_push_stats as P  # noqa: E402

TEMPL = os.environ.get("WARROOM_TEMPLATES", P.TEMPL)
if os.path.exists(TEMPL):
    P.NAMES = [r[0] for r in json.load(open(TEMPL, encoding="utf-8"))]
NAMES = P.NAMES
FPS = P.FPS
PRO_MAPS = {"!1v1 cxn 3 oils"}                 # the map the bot plays (same terrain as the other CXN maps; the 3 oils variant has the oils)
BUILDINGS = ["CommandCenter", "PowerPlant", "Barracks", "WarFactory", "SupplyCenter", "PatriotBattery", "FireBase", "Airfield",
             "StrategyCenter", "ParticleCannonUplink", "SupplyDropZone"]
SHORT = {"PatriotBattery": "Patriot", "FireBase": "Fire Base", "ParticleCannonUplink": "Particle Cannon"}
KIND = np.array([next((b for b in BUILDINGS if s.endswith("America" + b)), "") for s in NAMES], dtype=object)
DERRICK = np.array([s == "TechOilDerrick" for s in NAMES], bool)
C = dict(P.C, sin=5, cos=6)
SC_MONEY, SC_POWER_MADE, SC_POWER_USED = 0, 2, 3      # bot/obs_spec.py SCALAR
ANG_BINS = 16


def construct_type():
    from bot import obs_spec as S
    return S.ORDERS.index("construct")


def wrap(a):                                           # degrees into [-180, 180)
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def seg_geom(p, a, b):
    """Projection t of p on the segment a->b (0 at a, 1 at b) and the perpendicular distance."""
    ab = np.array(b) - np.array(a); ap = np.array(p) - np.array(a)
    t = float(ap @ ab / max(ab @ ab, 1e-12))
    return t, float(np.hypot(*(ap - t * ab)))


def game_facts(z, me, en, dur, ct):
    n = z["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
    fr = z["frame"].astype(np.float64) / FPS
    R = len(fr)
    ent = z["ent"]; tm = z["ent_tmpl"].astype(np.int64); ids = z["ids"]
    sc = z["scalars"]; typ = z["type"]
    out = {}
    # ---- construct orders: type, angle (deg), click position, time
    ci = np.nonzero(typ == ct)[0]
    cons = []
    for r in ci:
        t = int(z["tmpl"][r])
        k = KIND[t] if 0 <= t < len(KIND) else ""
        cons.append(dict(k=k or (NAMES[t] if 0 <= t < len(NAMES) else "?"), ang=float(math.degrees(z["angle"][r])), x=float(z["x"][r]),
                         y=float(z["y"][r]), t=float(fr[r])))
    out["construct"] = cons
    # ---- structures by id: first/last sighting, built, position, facing
    S_ = {}
    derr = {}
    for r in range(R):
        e = ent[off[r]:off[r + 1]]; t = tm[off[r]:off[r + 1]]; i_ = ids[off[r]:off[r + 1]]
        if not len(e):
            continue
        rel = e[:, C["rel"]]
        isst = e[:, C["structure"]] > 0
        for j in np.nonzero(DERRICK[np.clip(t, 0, len(DERRICK) - 1)])[0]:
            d = derr.setdefault(int(i_[j]), dict(x=float(e[j, 2]), y=float(e[j, 3]), own_t=None))
            if rel[j] == 0 and d["own_t"] is None:
                d["own_t"] = float(fr[r])
        for j in np.nonzero((rel == 0) & isst & (e[:, C["hp"]] > 0))[0]:
            k = KIND[int(t[j])] if 0 <= t[j] < len(KIND) else ""
            if not k:
                continue
            s = S_.get(int(i_[j]))
            b = float(e[j, C["built"]])
            if s is None:
                s = S_[int(i_[j])] = dict(k=k, x=float(e[j, 2]), y=float(e[j, 3]), t0=float(fr[r]), tdone=None, bmax=b, blast=b,
                                          tlast=float(fr[r]), tchg=float(fr[r]), face=None)
            if b > s["bmax"] + 1e-4:
                s["tchg"] = float(fr[r])
            s["bmax"] = max(s["bmax"], b); s["blast"] = b; s["tlast"] = float(fr[r])
            if b >= 0.999 and s["tdone"] is None:
                s["tdone"] = float(fr[r])
            if s["face"] is None and b > 0:
                s["face"] = float(math.degrees(math.atan2(float(e[j, C["sin"]]), float(e[j, C["cos"]]))))
    # ---- commanded vs realised facing: nearest same-type structure first seen after the order
    diffs = []
    for c in cons:
        best = None
        for s in S_.values():
            if s["k"] != c["k"] or s["face"] is None or s["t0"] < c["t"] - 1:
                continue
            dd = math.hypot(s["x"] - c["x"], s["y"] - c["y"])
            if dd < 0.04 and (best is None or dd < best[0]):
                best = (dd, s)
        if best:
            diffs.append(float(wrap(best[1]["face"] - c["ang"])))
    out["face_minus_cmd"] = diffs
    # ---- buildings: per type counts, distances
    own_der = [d for d in derr.values() if d["own_t"] is not None]
    all_der = list(derr.values())
    out["n_derricks_own"] = len(own_der); out["n_derricks_seen"] = len(all_der)
    first_der = min([d["own_t"] for d in own_der], default=None)
    out["t_first_derrick"] = first_der
    B = defaultdict(list)
    for s in S_.values():
        B[s["k"]].append(s)
    bld = {}
    for k, L in B.items():
        done = [s for s in L if s["bmax"] >= 0.999]
        rec = dict(seen=len(L), done=len(done), orders=sum(1 for c in cons if c["k"] == k))
        pts = []
        for s in done:
            t_, perp = seg_geom((s["x"], s["y"]), me, en)
            dcc = math.hypot(s["x"] - me[0], s["y"] - me[1])
            dder = min([math.hypot(s["x"] - d["x"], s["y"] - d["y"]) for d in own_der], default=None)
            pts.append(dict(dcc=100 * dcc, dder=None if dder is None else 100 * dder, t=t_, perp=100 * perp, t0=s["t0"]))
        rec["pts"] = pts
        bld[k] = rec
    out["bld"] = bld
    # ---- unfinished structures (CC excluded): never reached built=1; stalled = present, unchanged >= 45 s; gone = absent at the end
    unf = []
    t_end = float(fr[-1])
    for s in S_.values():
        if s["k"] == "CommandCenter" or s["bmax"] >= 0.999:
            continue
        unf.append(dict(k=s["k"], b=s["blast"], stalled=bool(s["tlast"] - s["tchg"] >= 45 or t_end - s["tchg"] >= 45 and s["tlast"] >= t_end - 1),
                        gone=bool(s["tlast"] < t_end - 1), cost=1))
    out["unfinished"] = unf
    out["orders_construct"] = len(cons)
    out["structs_started"] = len(S_) - sum(1 for s in S_.values() if s["k"] == "CommandCenter")
    # ---- supply centres vs derricks (completed own SC; own derricks)
    scs = [s for s in S_.values() if s["k"] == "SupplyCenter" and s["bmax"] >= 0.999]
    if scs and own_der:
        out["sc_to_derrick"] = [100 * min(math.hypot(d["x"] - s["x"], d["y"] - s["y"]) for s in scs) for d in own_der]
        out["sc_min_to_any_derrick"] = [100 * min(math.hypot(d["x"] - s["x"], d["y"] - s["y"]) for d in own_der) for s in scs]
    else:
        out["sc_to_derrick"] = []; out["sc_min_to_any_derrick"] = []
    out["n_sc"] = len(scs)
    # ---- power: time share with used > made
    pm = sc[:, SC_POWER_MADE].astype(float); pu = sc[:, SC_POWER_USED].astype(float)
    dt = np.diff(np.append(fr, fr[-1]))
    dt = np.clip(dt, 0, 30)
    low = (pu > pm) & (pu > 0)
    out["low_power_share"] = float((dt * low).sum() / max(dt.sum(), 1e-9))
    out["low_power_s"] = float((dt * low).sum())
    # ---- push, bank, dozers, loading: pro_push_stats.analyze as is
    return out


def one_pro(args):
    gid, slot, other, dur, path, opath = args
    z = np.load(os.path.join(path, f"{gid}_{slot}.npz"))
    zo = np.load(os.path.join(opath, f"{gid}_{other}.npz"))
    me, en = P.base_of(z), P.base_of(zo)
    if me is None or en is None:
        return None
    ct = construct_type()
    f = game_facts(z, me, en, dur, ct)
    a = P.analyze(args)
    return fin(f, a, me, en, dur, dict(src="pro", gid=gid, slot=slot))


def fin(f, a, me, en, dur, meta):
    f.update(meta); f["me"] = list(me); f["en"] = list(en); f["dur"] = dur
    if a is None:
        return f
    g = a["grid"]; ok = g <= a["rep_s"]
    f["pushes"] = a["pushes"]
    f["bank"] = [None if np.isnan(v) else float(v) for v in a["bank"][ok][::6]]       # every 30 s
    f["dozer"] = a["dozer"][ok][::6].tolist(); f["ranger"] = a["ranger"][ok][::6].tolist()
    f["inf"] = a["inf"][ok][::6].tolist(); f["army"] = a["army"][ok][::6].tolist()
    for k in ("max_cont", "frac_cont", "max_inside_inf", "n_enter", "n_evac", "n_exit", "n_drop", "enter_humvee", "enter_chinook", "rep_s"):
        f[k] = a[k]
    f["dozer_peak"] = float(a["dozer"][ok].max()); f["ranger_peak"] = float(a["ranger"][ok].max())
    return f


def cmd_pro(a):
    G = json.load(open(P.INDEX, encoding="utf-8")); G = G.get("games", G)
    have = P.shard_index()
    jobs = []
    for gid, g in G.items():
        ps = g["players"]
        if g["map"] not in PRO_MAPS or len(ps) != 2 or any(p["side"] != "USA" for p in ps):
            continue
        if any(f"{gid}_{p['slot']}.npz" not in have for p in ps):
            continue
        for p, o in ((ps[0], ps[1]), (ps[1], ps[0])):
            jobs.append((gid, p["slot"], o["slot"], g["dur"], have[f"{gid}_{p['slot']}.npz"], have[f"{gid}_{o['slot']}.npz"]))
    if a.limit:
        jobs = jobs[:a.limit]
    print(len(jobs), "pro player-games", flush=True)
    with open(a.out, "w") as fo, ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one_pro, jobs, chunksize=2)):
            if r:
                fo.write(json.dumps(r) + "\n")
            if i % 50 == 0:
                print(i, flush=True)


def spawns_of(pro_path):
    pts = np.array([json.loads(l)["me"] for l in open(pro_path)])
    c = pts[[0, int(np.argmax(np.hypot(*(pts - pts[0]).T)))]]
    for _ in range(10):
        lab = np.argmin(np.hypot(pts[:, None, 0] - c[None, :, 0], pts[:, None, 1] - c[None, :, 1]), 1)
        c = np.array([pts[lab == k].mean(0) if (lab == k).any() else c[k] for k in range(2)])
    return c


def one_bot(args):
    label, meta, d, spawns = args
    path = [f for f in os.listdir(d) if f.startswith(label + "_") and f.endswith(".npz")]
    if not path:
        return None
    slot = path[0][len(label) + 1:-4]
    z = np.load(os.path.join(d, path[0]))
    me = P.base_of(z)
    if me is None:
        return None
    k = int(np.argmin(np.hypot(spawns[:, 0] - me[0], spawns[:, 1] - me[1])))
    en = tuple(spawns[1 - k]); me = tuple(spawns[k]) if np.hypot(*(np.array(me) - spawns[k])) < 0.05 else me
    res = meta["res"]
    f = game_facts(z, me, en, res["length_s"], construct_type())
    P.analyze_en = en
    a = P.analyze((label, slot, None, res["length_s"], d, en))
    f = fin(f, a, me, en, res["length_s"], dict(src=meta["model"], level=meta["level"], gid=label, slot=slot, won=bool(res["won"]), adjudicated=res.get("adjudicated"),
                                                units_lost=res.get("units_lost"), units_destroyed=res.get("units_destroyed"),
                                                buildings_lost=res.get("buildings_lost"), buildings_destroyed=res.get("buildings_destroyed")))
    f["spawn"] = k
    return f


def cmd_bot(a):
    man = json.load(open(a.manifest))
    sp = spawns_of(a.spawns)
    print("spawns", sp.tolist(), flush=True)
    jobs = [(l, m, a.npz, sp) for l, m in sorted(man.items())]
    with open(a.out, "w") as fo, ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one_bot, jobs)):
            if r:
                fo.write(json.dumps(r) + "\n")
            print(i, flush=True)


# ------------------------------------------------------------------ report

def q(a, p):
    a = [v for v in a if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.percentile(a, p)) if a else float("nan")


def mi(a, fmt="{:.0f}"):
    a = [v for v in a if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not a:
        return "-"
    return f"{fmt.format(q(a, 50))} [{fmt.format(q(a, 25))}-{fmt.format(q(a, 75))}]"


def mmss(s):
    return "-" if s is None or s != s else f"{int(s // 60)}:{int(s % 60):02d}"


def load(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p)]
    return rows


def circ_mode(angs):
    h = hist(angs)
    return (int(np.argmax(h)) * 360 / ANG_BINS + 180) % 360 - 180, float(h.max())


def hist(angs):
    angs = np.asarray(angs, float)
    if not len(angs):
        return np.zeros(ANG_BINS)
    b = np.round(((angs % 360) / (360 / ANG_BINS))).astype(int) % ANG_BINS
    return np.bincount(b, minlength=ANG_BINS) / len(angs)


def tvd(h1, h2):
    return 0.5 * float(np.abs(h1 - h2).sum())


def spawn_of(f, sp):
    return int(np.argmin(np.hypot(sp[:, 0] - f["me"][0], sp[:, 1] - f["me"][1])))


def group_vals(rows, fn):
    return [v for r in rows for v in [fn(r)] if v is not None]


def cmd_report(a):
    pro = load([a.pro]); bot = load([a.bot])
    sp = spawns_of(a.pro)
    for r in pro:
        r["spawn"] = spawn_of(r, sp)
    G = [("pro", pro)] + [(m, [r for r in bot if r["src"] == m]) for m in ("v6", "v7", "la05")]
    G = [(k, v) for k, v in G if v]
    nm = {"pro": "pro", "v6": "v6 (tc_base)", "v7": "v7 (v7_s3w_last)", "la05": "v7 TAU 0.5 (v7la05)"}
    L = []; w = L.append
    w("# Bot replay audit: v6 vs v7 vs v7 TAU 0.5 against the pros\n")
    w("Script: `tools/bot_replay_audit.py` (reuses `tools/pro_push_stats.py` for pushes, bank, dozers, loading and its shard loaders; the bot's gate "
      ".rep files re-simulated headless by `bot/extract.py` through `rs_extract.py` on hosta, the bot's own orders and observations as for a pro). "
      "Analysis only; no game was played.\n")
    w("## Sample\n")
    w("| group | player-games | levels | wins | source |\n|---|---|---|---|---|")
    for k, v in G:
        lv = defaultdict(int)
        for r in v:
            lv[r.get("level", "pro")] += 1
        wins = sum(1 for r in v if r.get("won"))
        src = "495-game pro index, USA v USA, `!1v1 cxn 3 oils`" if k == "pro" else "gate .rep, nocheat+oil AI"
        w(f"| {nm[k]} | {len(v)} | {dict(lv)} | {wins if k != 'pro' else '-'} | {src} |")
    w("\nMedian [IQR] is over player-games (one value per game). Distances: x100 of the map side. Time = frame/60. Bots play Medium and Hard AI, pooled; "
      "the pro games are against humans. Pro game length is much shorter than the bot's (bot games run to a win, loss or the 2400 s cap), "
      "so rates per minute or timings are the fair comparison, not totals.\n")

    def row(label, fn, fmt="{:.0f}"):
        cells = [mi(group_vals(v, fn), fmt) for _, v in G]
        w(f"| {label} | " + " | ".join(cells) + " |")

    def head(title):
        w(f"\n## {title}\n")
        w("| metric | " + " | ".join(nm[k] for k, _ in G) + " |\n|---|" + "---|" * len(G))

    def cnt(kind, key):
        return lambda r: float(r["bld"].get(kind, {}).get(key, 0))

    # --- summary table
    w("\n## Wins and game length by AI level (bot games)\n")
    w("| group | level | games | wins | game length s, median [IQR] | share of games at the 2400 s cap |\n|---|---|---|---|---|---|")
    for k, v in G:
        if k == "pro":
            continue
        for lv in ("medium", "hard"):
            g_ = [r for r in v if r["level"] == lv]
            if g_:
                w(f"| {nm[k]} | {lv} | {len(g_)} | {sum(1 for r in g_ if r['won'])} | {mi([r['dur'] for r in g_])} | {100 * np.mean([r['dur'] >= 2390 or r.get('adjudicated') == 'stalemate' for r in g_]):.0f}% |")
    head("Summary table (median [IQR] per game)")
    row("game length (s)", lambda r: r["rep_s"] if r.get("rep_s") else r["dur"])
    row("construct orders per game", lambda r: float(r["orders_construct"]))
    row("structures started (not CC)", lambda r: float(r["structs_started"]))
    row("structures never completed", lambda r: float(len(r["unfinished"])))
    row("  of which stalled (built unchanged >=45 s)", lambda r: float(sum(1 for u in r["unfinished"] if u["stalled"])))
    row("  of which gone by the end (destroyed or cancelled)", lambda r: float(sum(1 for u in r["unfinished"] if u["gone"])))
    row("Patriots completed", cnt("PatriotBattery", "done"))
    row("Fire Bases completed", cnt("FireBase", "done"))
    row("Supply Centers completed", cnt("SupplyCenter", "done"))
    row("Power Plants completed", cnt("PowerPlant", "done"))
    row("Barracks completed", cnt("Barracks", "done"))
    row("War Factories completed", cnt("WarFactory", "done"))
    row("Strategy Centers completed", cnt("StrategyCenter", "done"))
    row("Particle Cannons completed", cnt("ParticleCannonUplink", "done"))
    row("Airfields completed", cnt("Airfield", "done"))
    row("oil derricks owned (ever)", lambda r: float(r["n_derricks_own"]))
    row("first derrick owned (s)", lambda r: r["t_first_derrick"])
    row("dozers peak", lambda r: r.get("dozer_peak"))
    row("Rangers peak", lambda r: r.get("ranger_peak"))
    row("low-power time share (%)", lambda r: 100 * r["low_power_share"], "{:.0f}")
    row("pushes per game", lambda r: float(len(r.get("pushes", []))))
    row("first push start (s)", lambda r: r["pushes"][0]["start"] if r.get("pushes") else None)
    row("army units at push 1", lambda r: r["pushes"][0]["army"] if r.get("pushes") else None)
    row("committed units at push 1", lambda r: r["pushes"][0]["grp"] if r.get("pushes") else None)
    row("games with >=1 push (%)", lambda r: 100.0 * (len(r.get("pushes", [])) > 0), "{:.0f}")
    row("peak units inside carriers", lambda r: r.get("max_cont"))
    row("games where carriers ever held units (%)", lambda r: 100.0 * (r.get("max_cont", 0) > 0), "{:.0f}")
    row("enter orders", lambda r: float(r.get("n_enter", 0)))
    row("units lost (bot games, from res)", lambda r: r.get("units_lost") if r["src"] != "pro" else None)
    row("units destroyed (bot games, from res)", lambda r: r.get("units_destroyed") if r["src"] != "pro" else None)
    row("kill/loss ratio (units, bot games)", lambda r: (r["units_destroyed"] / max(r["units_lost"], 1)) if r["src"] != "pro" and r.get("units_lost") is not None else None, "{:.2f}")

    # --- bank & units over time
    head("Bank, dozers, Rangers, army by 2-minute bin (per-game median in bin)")
    for b in range(0, 10):
        lo, hi = b * 120, b * 120 + 120
        cells = []
        for k, v in G:
            vals = {"bank": [], "dozer": [], "ranger": [], "army": []}
            for r in v:
                i0, i1 = lo // 30, hi // 30
                for key in vals:
                    s = [x for x in r.get(key, [])[i0:i1] if x is not None]
                    if len(s) >= 3:
                        vals[key].append(float(np.median(s)))
            if len(vals["bank"]) < 5:
                cells.append("-")
            else:
                cells.append(f"bank {mi(vals['bank'])}; doz {mi(vals['dozer'], '{:.0f}')}; rng {mi(vals['ranger'], '{:.0f}')}; army {mi(vals['army'], '{:.0f}')} (n={len(vals['bank'])})")
        w(f"| {b * 2}-{b * 2 + 2} min | " + " | ".join(cells) + " |")

    # --- defences
    head("Defences: completed Patriots and Fire Bases (per structure, pooled over games, median [IQR])")
    for kind in ("PatriotBattery", "FireBase"):
        for key, lab in (("dcc", "distance from own CC"), ("dder", "distance to nearest own derrick"), ("t", "projection on CC->enemy CC line (0 own CC, 1 enemy CC)"),
                         ("perp", "perpendicular distance from that line"), ("t0", "start time (s)")):
            cells = []
            for k, v in G:
                xs = [p[key] for r in v for p in r["bld"].get(kind, {}).get("pts", [])]
                cells.append(mi(xs, "{:.2f}" if key == "t" else "{:.0f}") + f" (n={len(xs)})")
            w(f"| {SHORT[kind]}: {lab} | " + " | ".join(cells) + " |")

    # --- supply centre
    head("Supply Center vs oil derricks")
    row("distance derrick -> nearest own Supply Center (x100)", lambda r: float(np.median(r["sc_to_derrick"])) if r["sc_to_derrick"] else None)
    row("games with a derrick and a finished SC (%)", lambda r: 100.0 * bool(r["sc_to_derrick"]), "{:.0f}")
    row("distance of each SC to nearest own derrick (x100)", lambda r: float(np.median(r["sc_min_to_any_derrick"])) if r["sc_min_to_any_derrick"] else None)
    row("distance of each SC from own CC (x100)", lambda r: float(np.median([p["dcc"] for p in r["bld"].get("SupplyCenter", {}).get("pts", [])])) if r["bld"].get("SupplyCenter", {}).get("pts") else None)

    # --- angles
    w("\n## Building rotation\n")
    w("Commanded angle = the rotation argument of the recorded construct order (degrees, wrapped to -180..180). Bins of 22.5 degrees. 'TVD' = total-variation "
      "distance between the bot's and the pros' angle histograms for the same building type and start position (0 identical, 1 disjoint); "
      "'best shift' = the rotation of the bot's histogram that minimises TVD (0 = no systematic offset; 180 = flipped). "
      "Pooled over both start positions (spawn A/B listed separately in the second table).\n")
    w("| building | group | n orders | modal angle (share of orders) | TVD vs pro | TVD if rotated 180 | best shift (deg) -> TVD |\n|---|---|---|---|---|---|---|")
    pro_h = {}
    for kind in BUILDINGS:
        if kind == "CommandCenter":
            continue
        for k, v in G:
            angs = [c["ang"] for r in v for c in r["construct"] if c["k"] == kind]
            if len(angs) < 5:
                continue
            h = hist(angs)
            if k == "pro":
                pro_h[kind] = h
            ph = pro_h.get(kind)
            m, sh = circ_mode(angs)
            if k == "pro" or ph is None:
                w(f"| {SHORT.get(kind, kind)} | {nm[k]} | {len(angs)} | {m:.0f} ({100 * sh:.0f}%) | - | - | - |")
            else:
                best = min(range(ANG_BINS), key=lambda s: tvd(np.roll(h, s), ph))
                w(f"| {SHORT.get(kind, kind)} | {nm[k]} | {len(angs)} | {m:.0f} ({100 * sh:.0f}%) | {tvd(h, ph):.2f} | {tvd(np.roll(h, ANG_BINS // 2), ph):.2f} | "
                  f"{best * 360 // ANG_BINS if best * 360 // ANG_BINS <= 180 else best * 360 // ANG_BINS - 360} -> {tvd(np.roll(h, best), ph):.2f} |")
    w("\nPer start position (Barracks, Power Plant, War Factory, Supply Center, Fire Base, Patriot; modal angle and share):\n")
    w("| building | spawn | " + " | ".join(nm[k] for k, _ in G) + " |\n|---|---|" + "---|" * len(G))
    for kind in ("Barracks", "PowerPlant", "WarFactory", "SupplyCenter", "FireBase", "PatriotBattery"):
        for s_ in (0, 1):
            cells = []
            for k, v in G:
                angs = [c["ang"] for r in v if r["spawn"] == s_ for c in r["construct"] if c["k"] == kind]
                if len(angs) < 4:
                    cells.append(f"n={len(angs)}")
                else:
                    m, sh = circ_mode(angs)
                    cells.append(f"{m:.0f} ({100 * sh:.0f}%, n={len(angs)})")
            w(f"| {SHORT.get(kind, kind)} | {'AB'[s_]} | " + " | ".join(cells) + " |")
    w("\nCommanded vs realised: facing of the finished structure (atan2(sin, cos) of its observation row) minus the commanded angle, matched by type and click position "
      "(<4% of the map side). A decode bug shows as a constant offset that differs between the bot and the pros.\n")
    w("| group | matched orders | median diff (deg) | share within 10 deg of the pro median | share within 10 deg of +180 from it |\n|---|---|---|---|---|")
    pm = None
    for k, v in G:
        d = [x for r in v for x in r["face_minus_cmd"]]
        if not d:
            continue
        m = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(d))))))
        if k == "pro":
            pm = m
        ref = pm if pm is not None else m
        dd = np.abs(wrap(np.array(d) - ref))
        w(f"| {nm[k]} | {len(d)} | {m:.0f} | {100 * (dd < 10).mean():.0f}% | {100 * (np.abs(wrap(np.array(d) - ref - 180)) < 10).mean():.0f}% |")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pro"); p.add_argument("--out", required=True); p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=3)
    b = sub.add_parser("bot"); b.add_argument("--npz", required=True); b.add_argument("--manifest", required=True); b.add_argument("--spawns", required=True)
    b.add_argument("--out", required=True); b.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("report"); r.add_argument("--pro", required=True); r.add_argument("--bot", required=True); r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"pro": cmd_pro, "bot": cmd_bot, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
