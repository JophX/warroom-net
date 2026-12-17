"""Pro-universal gaps: what (almost) every pro does and our bot often does not, over the WHOLE game vocabulary, ranked by impact.

    python tools/pro_gaps.py TAG [--also T2 T3 ...] [--level hard_nocheat_oil] [--out docs/PRO_UNIVERSAL_GAPS.md] [--json docs/PRO_UNIVERSAL_GAPS.json]
    python tools/pro_gaps.py TAG --bot-cache bots.json          (reuse an earlier collection; --refresh to re-read the hosts)

Candidates are not hand-picked: every entry of the game's vocabularies (Trainer/UserData/WarRoom templates.json = every unit and structure,
upgrades.json, sciences.json, powers.json) plus every order type of bot/obs_spec.ORDERS.  An event is "first time this player has / does it".
  * pros: extraction shards of the USA v USA games on the CXN 3-oil map (stage 2 of DATA_MANIFEST, all players) and its top-player subset
    (stage 3).  unit/structure = an own entity of that template in a shard row (units finished, structures from placement), upgrade = value 2
    (completed) in the `upgrades` vector, science = own_sciences, power = the `power` field of a power order, order = the order type.
  * bot: what EVERY gate game has (also adjudicated ones, which have no .rep): the 30 s `*.samples.jsonl` snapshots of the bot's side
    (structures, unit_types, upgrades by template/upgrade index) and res.jsonl `sent_by_type`.  A unit that lived <30 s between two snapshots
    is invisible to the bot side, so bot unit frequencies are lower bounds; structure/upgrade first times have 30 s resolution.
    Sciences and powers per name exist only in .rep files (not read here): reported pro-only.
  * games: the canonical rows of tools/score_tag.py (one row per seed by HOST_RANK, contiguous seed prefix, time-outs are losses).
  * impact: win rate of the bot's games with the event v. without it, Wilson 95% each, on the games that lasted at least the pros' median
    first-occurrence time of the event (so an event pros do at minute 12 is not blamed on games adjudicated at minute 8).  Observational,
    confounded by game length and strength: not a causal estimate.  With --also, a within-seed contrast across the tags (paired by seed).
  * rank = (pro frequency - bot frequency on the eligible games) x (win rate with - win rate without).  FLAG = pros >= 90% and bot < 80%.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import score_tag as ST  # noqa: E402

DATA = os.environ.get("WARROOM_DATA", r"C:\WarRoomBot\data")
VOCAB = os.environ.get("WARROOM_VOCAB", r"C:\WarRoomBot\Trainer\UserData\WarRoom")
PRO_DIRS = ("x_stage1_e1x", "x_stage23_e1x")
MAP_3OILS = "!1v1 cxn 3 oils"
FPS = 60.0
PRO_MIN, BOT_MAX, MIN_ELIG = 0.90, 0.80, 5
BOT_NAME = "WarRoom Bot"
POWER_ORDERS = ("power_at_object", "power_at_location", "power", "power_override_destination")
NL = chr(10)
CACHE = os.environ.get("PRO_GAPS_CACHE", r"C:\WarRoomBot\data\pro_gaps_cache")


# ------------------------------------------------------------------ vocabulary
def vocab() -> dict:
    import importlib.util      # loaded by path: importing the `bot` package here would shadow another worktree's bot on sys.path
    sp = importlib.util.spec_from_file_location("pro_gaps_obs_spec", os.path.join(ROOT, "bot", "obs_spec.py"))
    S = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(S)
    j = lambda n: [r[0] for r in json.load(open(os.path.join(VOCAB, n + ".json"), encoding="utf-8"))]
    return dict(templates=j("templates"), upgrades=j("upgrades"), sciences=j("sciences"), powers=j("powers"), orders=list(S.ORDERS))


def candidates(v: dict) -> list:
    """Every event key of the whole vocabulary (the candidate list; nothing hand-picked)."""
    k = [f"unit:{n}" for n in v["templates"]] + [f"struct:{n}" for n in v["templates"]]
    k += [f"upgrade:{n}" for n in v["upgrades"]] + [f"science:{n}" for n in v["sciences"]] + [f"power:{n}" for n in v["powers"]]
    k += [f"order:{n}" for n in v["orders"] if n != "noop"]
    return k


# ------------------------------------------------------------------ pros
def pro_files(pop: str = "3oils") -> list:
    """[(path, gid, slot, dur, top)] of USA v USA games on the CXN 3-oil map (pop '3oils', all players) or its top-player subset (stage 3)."""
    man = json.load(open(os.path.join(DATA, PRO_DIRS[0], "out", "DATA_MANIFEST.json")))["files"]
    idx = {}
    for d in PRO_DIRS:
        idx.update(json.load(open(os.path.join(DATA, d, "bundle", "index.json")))["games"])
    have = {}
    for d in PRO_DIRS:
        for f in os.listdir(os.path.join(DATA, d, "out")):
            if f.endswith(".npz"):
                have.setdefault(f, os.path.join(DATA, d, "out", f))
    out = []
    for f, m in sorted(man.items()):
        g = idx.get(m["gid"])
        if 2 not in m["stages"] or not g or g["map"] != MAP_3OILS or f not in have:
            continue
        if pop == "top" and 3 not in m["stages"]:
            continue
        gen = next((q.get("general") for q in g["players"] if q["slot"] == m["slot"]), None)
        out.append((have[f], m["gid"], m["slot"], g["dur"], 3 in m["stages"], gen))
    return out


def pro_events(job) -> dict:
    path, gid, slot, dur, top, gen = job
    V = _V()
    z = np.load(path)
    fr = z["frame"].astype(np.float64) / FPS
    n = z["ent_n"].astype(np.int64)
    ent = z["ent"].astype(np.float32)
    tm = z["ent_tmpl"].astype(np.int64)
    rows = np.repeat(np.arange(len(n)), n)
    own = (ent[:, 1] == 0) & (ent[:, 7] > 0)
    st = ent[:, 19] > 0
    ev = {}
    for kind, m in (("unit", own & ~st & (ent[:, 8] >= 1)), ("struct", own & st)):
        u, i = np.unique(tm[m], return_index=True)
        r = rows[m]
        for a, b in zip(u, i):
            k = f"{kind}:{vanilla(V['templates'][a])}"
            ev[k] = min(ev.get(k, 1e12), float(fr[r[b]]))
    up = z["upgrades"] == 2
    for j in np.nonzero(up.any(0))[0]:
        if j < len(V["upgrades"]):
            ev[f"upgrade:{V['upgrades'][j]}"] = float(fr[np.argmax(up[:, j])])
    sc = z["own_sciences"] > 0
    for j in np.nonzero(sc.any(0))[0]:
        if j < len(V["sciences"]):
            ev[f"science:{V['sciences'][j]}"] = float(fr[np.argmax(sc[:, j])])
    typ, pw = z["type"], z["power"]
    cnt = {}
    for t in np.unique(typ):
        name = V["orders"][t]
        if name == "noop":
            continue
        r = np.nonzero(typ == t)[0]
        ev[f"order:{name}"] = float(fr[r[0]])
        cnt[f"order:{name}"] = int(len(r))
        if name in POWER_ORDERS:
            for p in np.unique(pw[r]):
                if 0 <= p < len(V["powers"]):
                    ev.setdefault(f"power:{V['powers'][p]}", float(fr[r[np.argmax(pw[r] == p)]]))
    return dict(gid=gid, slot=slot, dur=float(dur), top=bool(top), general=gen, ev=ev, cnt=cnt)


_VC = None
_TSET = None
GENERAL_PREFIX = ("SupW_", "Laser_", "AirF_", "Lazr_")


def vanilla(name: str) -> str:
    """The Superweapon / Laser / Air Force general's copy of a template (SupW_AmericaBarracks) counts as the vanilla one (AmericaBarracks) when that exists:
    the pro set mixes generals, the bot plays the vanilla USA templates.  The general-only templates keep their name."""
    global _TSET
    if _TSET is None:
        _TSET = set(_V()["templates"])
    for p in GENERAL_PREFIX:
        if name.startswith(p) and name[len(p):] in _TSET:
            return name[len(p):]
    return name


def _V():
    global _VC
    if _VC is None:
        _VC = vocab()
    return _VC


def load_pros(pop: str = "3oils", refresh: bool = False, workers: int = 3, general: str | None = None) -> list:
    games = _load_pros(pop, refresh, workers)
    return [g for g in games if general is None or g.get("general") == general]


def _load_pros(pop, refresh, workers):
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"pro_{pop}.json")
    jobs = pro_files(pop)
    if not refresh and os.path.exists(cp):
        c = json.load(open(cp))
        if c.get("n") == len(jobs) and c.get("v") == 2:
            return c["games"]
    try:
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception:
        pass
    with ProcessPoolExecutor(workers) as ex:
        games = list(ex.map(pro_events, jobs, chunksize=4))
    json.dump(dict(v=2, n=len(jobs), games=games), open(cp, "w"))
    return games


# ------------------------------------------------------------------ bot games (read on the hosts, read only, nice 19)
COLLECT = r'''
import glob, json, os, sys
tag, level = sys.argv[1], sys.argv[2]
d = "/scratch/user/gate/%s/%s" % (tag, level)
KEEP = ("game", "money_earned", "won", "length_s", "adjudicated", "failed", "sent", "sent_by_type", "built")
rows = []
try:
    for ln in open(d + "/res.jsonl"):
        if ln.strip().startswith("{"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            rows.append({k: r.get(k) for k in KEEP if k in r})
except IOError:
    pass
smp = {}
for r in rows:
    g = r.get("game")
    fs = sorted(glob.glob("%s/work/*chon%s_*.samples.jsonl" % (d, g)), key=os.path.getmtime)
    if not isinstance(g, int) or not fs:
        continue
    S, U, G, end, first, last = {}, {}, {}, 0.0, None, None
    for ln in open(fs[-1]):
        try:
            s = json.loads(ln)
        except ValueError:
            continue
        if s.get("name") != "WarRoom Bot":
            continue
        t = s["t"]; end = max(end, t)
        first = first or s; last = s
        for i, _ in s.get("structures", []): S.setdefault(str(i), t)
        for i, _ in s.get("unit_types", []): U.setdefault(str(i), t)
        for i in s.get("upgrades", []): G.setdefault(str(i), t)
    smp[str(g)] = dict(S=S, U=U, G=G, end=end, files=len(fs), earned=(last["cash"] + last["spent"]) - (first["cash"] + first["spent"]) if first else None)
print(json.dumps(dict(rows=rows, samples=smp)))
'''


def collect_tag(tag: str, level: str = "hard_nocheat_oil", hosts=ST.HOSTS) -> dict:
    """{host: {rows, samples}} of one gate tag."""
    level = ST.normalise_level(level)
    out = {}
    for h in hosts:
        p = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", f"{ST.USER}@{h}.example.org", f"nice -n 19 python3 -c {shlex.quote(COLLECT)} {tag} {level}"],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
        try:
            out[h] = json.loads(p.stdout)
        except ValueError:
            raise SystemExit(f"pro_gaps: host {h} gave no usable output for {tag}: {p.stderr[-300:]}")
    if not any(v["rows"] for v in out.values()):
        raise SystemExit(f"pro_gaps: no rows for tag {tag!r} level {level!r} on any host")
    return out


def bot_games(raw: dict, protocol: str = "unverified", expect: int | None = None) -> tuple:
    """(games, score): the scored games of one tag (score_tag's rows) with events from the samples; games = [{seed, won, length, ev, orders}]."""
    V = _V()
    sc = ST.score_rows({h: v["rows"] for h, v in raw.items()}, protocol, expect=expect)
    games = []
    for sd in sc["seeds"]:
        host = sc["owner"][sd]
        row = next(r for r in raw[host]["rows"] if r.get("game") == sd and not ST.row_failed(r))
        sm = raw[host]["samples"].get(str(sd))
        ev = {}
        if sm:
            for k, pre, names in (("S", "struct", V["templates"]), ("U", "unit", V["templates"]), ("G", "upgrade", V["upgrades"])):
                for i, t in sm[k].items():
                    if int(i) < len(names):
                        nm = vanilla(names[int(i)]) if pre != "upgrade" else names[int(i)]
                        ev[f"{pre}:{nm}"] = min(ev.get(f"{pre}:{nm}", 1e12), float(t))
        for name, c in (row.get("sent_by_type") or {}).items():
            if c:
                ev[f"order:{name}"] = None          # res.jsonl has counts only, no times
        games.append(dict(seed=sd, money_res=row.get("money_earned"), earned=(sm or {}).get("earned"), won=ST.classify(row) == "W", length=float(row.get("length_s") or 0), ev=ev, sampled=bool(sm),
                          orders={f"order:{k}": v for k, v in (row.get("sent_by_type") or {}).items()}, adjudicated=bool(row.get("adjudicated"))))
    return games, sc


def res_income(g: dict) -> float:
    """Income of a game from res.jsonl money_earned.  REFUSES rows without the field: the row writer leaves money_earned None on every adjudicated
    (killed) game (checked 5 Nov on 6 tags x 180 seeds: None count == adjudicated count), so zero/None there is not zero income."""
    if g.get("money_res") is None:
        raise ValueError(f"seed {g['seed']}: res.jsonl row has no money_earned (adjudicated={g['adjudicated']}); use income_of() (samples)")
    return float(g["money_res"])


def income_of(g: dict):
    """Income of a game from the 30 s samples (cash + spent, last minus first), which every game has; None if the game has no samples file."""
    return g.get("earned")


def integrity(games: list) -> dict:
    """Data-integrity counts of one tag's scored games."""
    none = [g for g in games if g.get("money_res") is None]
    return dict(n=len(games), money_none=len(none), money_none_adjudicated=sum(1 for g in none if g["adjudicated"]), adjudicated=sum(1 for g in games if g["adjudicated"]),
                no_samples=sum(1 for g in games if not g["sampled"]))


def capture_table(games: list) -> dict:
    """W/L/T by capture / derrick-owned groups (derrick = TechOilDerrick in the bot-side samples structures; capture = upgrade completed in the samples)."""
    cap, der = "upgrade:Upgrade_InfantryCaptureBuilding", "struct:TechOilDerrick"
    gs = [g for g in games if g["sampled"]]
    grp = dict(no_capture=[g for g in gs if cap not in g["ev"]], capture_no_derrick=[g for g in gs if cap in g["ev"] and der not in g["ev"]],
               derrick_owned=[g for g in gs if der in g["ev"]])
    grp["no_derrick_total"] = grp["no_capture"] + grp["capture_no_derrick"]
    wlt = lambda x: dict(n=len(x), W=sum(g["won"] for g in x), L=len(x) - sum(g["won"] for g in x))
    loss = sum(1 for g in gs if not g["won"])
    t = {k: wlt(v) for k, v in grp.items()}
    t["losses"] = loss
    t["loss_share_no_derrick"] = (t["no_derrick_total"]["L"] / loss) if loss else None
    return t


# ------------------------------------------------------------------ statistics
def wilson(w, n):
    return ST.wilson(w, n)


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else None


def event_row(key: str, pros: list, top: list, bot: list, bot_measured: bool = True) -> dict:
    """One candidate: pro frequency/timing, bot frequency/timing, impact in the bot's games."""
    tp = [g["ev"][key] for g in pros if key in g["ev"]]
    tt = [g["ev"][key] for g in top if key in g["ev"]]
    r = dict(key=key, kind=key.split(":", 1)[0], name=key.split(":", 1)[1], pro_n=len(pros), pro=len(tp) / len(pros) if pros else 0.0,
             pro_med=pct(tp, 50), pro_p90=pct(tp, 90), top_n=len(top), top=len(tt) / len(top) if top else 0.0)
    for m in (300, 600):
        el = [g for g in pros if g["dur"] >= m]
        r[f"pro_by{m // 60}"] = sum(1 for g in el if g["ev"].get(key, 1e9) <= m) / len(el) if el else None
    cp = [g["cnt"][key] for g in pros if key in g.get("cnt", {})]
    r["pro_cnt_med"] = pct(cp, 50)
    r["bot_measured"] = bot_measured
    if not bot_measured or not bot:
        r.update(bot=None)
        return r
    t50 = r["pro_med"] or 0.0
    el = [g for g in bot if g["length"] >= t50 and (g["sampled"] or key.startswith("order:"))]
    yes = [g for g in el if key in g["ev"]]
    no = [g for g in el if key not in g["ev"]]
    allyes = [g for g in bot if key in g["ev"]]
    bt = [g["ev"][key] for g in allyes if g["ev"].get(key) is not None]
    r.update(bot_raw=len(allyes) / len(bot), bot_raw_n=len(bot), bot_n=len(el), bot=len(yes) / len(el) if el else None,
             bot_med=pct(bt, 50), bot_p90=pct(bt, 90), bot_cnt_med=pct([g["orders"][key] for g in allyes if key in g.get("orders", {})], 50))
    for m in (300, 600):
        e2 = [g for g in bot if g["length"] >= m and g["sampled"]]
        r[f"bot_by{m // 60}"] = (sum(1 for g in e2 if g["ev"].get(key) is not None and g["ev"][key] <= m) / len(e2)) if e2 and not key.startswith("order:") else None
    wy, wn = sum(g["won"] for g in yes), sum(g["won"] for g in no)
    r.update(n_yes=len(yes), n_no=len(no), win_yes=wy / len(yes) if yes else None, win_no=wn / len(no) if no else None,
             ci_yes=list(wilson(wy, len(yes))) if yes else None, ci_no=list(wilson(wn, len(no))) if no else None)
    r["dwin"] = r["win_yes"] - r["win_no"] if yes and no else None
    r["impact_ok"] = len(yes) >= MIN_ELIG and len(no) >= MIN_ELIG
    r["gap"] = r["pro"] - r["bot"] if r["bot"] is not None else None
    r["score"] = r["gap"] * r["dwin"] if r["dwin"] is not None and r["gap"] is not None and r["impact_ok"] else None     # needs >= MIN_ELIG games on each side
    # conservative score: the CI end of dwin nearest to zero (a gap whose impact CI spans 0 scores 0)
    if r["dwin"] is not None and r["impact_ok"]:
        se = math.sqrt(r["win_yes"] * (1 - r["win_yes"]) / len(yes) + r["win_no"] * (1 - r["win_no"]) / len(no))
        lo, hi = r["dwin"] - 1.96 * se, r["dwin"] + 1.96 * se
        r["dwin_ci"] = [lo, hi]
        r["score_cons"] = r["gap"] * (lo if lo > 0 else hi if hi < 0 else 0.0)
    r["flag"] = bool(max(r["pro"], 0) >= PRO_MIN and r["bot"] is not None and r["bot"] < BOT_MAX)
    r["flag_top"] = bool(r["top"] >= PRO_MIN and r["bot"] is not None and r["bot"] < BOT_MAX)
    return r


def paired_seed(key: str, tags: dict, t50: float) -> dict | None:
    """Within-seed contrast across tags: for every seed where one model has the event and another does not, win(with) - win(without); mean over seeds."""
    by = {}
    for tag, games in tags.items():
        for g in games:
            if g["length"] >= t50 and (g["sampled"] or key.startswith("order:")):
                by.setdefault(g["seed"], []).append((key in g["ev"], g["won"]))
    d = []
    for sd, v in by.items():
        y = [w for e, w in v if e]
        n = [w for e, w in v if not e]
        if y and n:
            d.append(sum(y) / len(y) - sum(n) / len(n))
    if len(d) < 5:
        return dict(seeds=len(d), diff=None)
    m = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(len(d)))
    return dict(seeds=len(d), diff=m, ci=[m - 1.96 * se, m + 1.96 * se])


def analyse(pros: list, bot: list, others: dict | None = None, keys: list | None = None) -> list:
    """All candidate rows (events that no pro and no bot game shows are dropped; the count is returned by the caller via len(keys))."""
    top = [g for g in pros if g["top"]]
    V = _V()
    keys = keys or candidates(V)
    rows = []
    for k in keys:
        kind = k.split(":", 1)[0]
        measured = kind not in ("science", "power")
        if not any(k in g["ev"] for g in pros) and not any(k in g["ev"] for g in bot):
            continue
        r = event_row(k, pros, top, bot, measured)
        if others and r.get("bot") is not None:
            allt = dict(others)
            r["paired"] = paired_seed(k, allt, r["pro_med"] or 0.0)
        rows.append(r)
    return rows


def rank(rows: list) -> list:
    """Gaps (pros more often than the bot), best score first; rows without an impact estimate after those with one, by gap."""
    g = [r for r in rows if r.get("gap") is not None and r["gap"] > 0]
    return sorted(g, key=lambda r: (r["score"] is None, -(r["score"] if r["score"] is not None else r["gap"])))


def gap_id(key: str) -> str:
    return "gap_" + "".join(c if c.isalnum() else "_" for c in key.split(":", 1)[0] + "_" + key.split(":", 1)[1]).strip("_")


def issue_gaps(tag: str, level: str = "hard_nocheat_oil", protocol: str = "unverified", expect=None, known=(), rows=None) -> dict:
    """What tools/issue_check.py needs: {metric id: dict(key, bot, pro, flag, desc)} for every flagged gap, every near miss (pros >= 90%, bot < 90%)
    and every gap metric already registered (`known` = metric ids), so a gap that was closed keeps being measured and a reappearing one is a REGRESSED."""
    if rows is None:
        pros, games, _ = run(tag, (), level, protocol, expect, refresh=True)
        rows = analyse(pros, games[tag])
    out = {}
    for r in rows:
        mid = gap_id(r["key"])
        if r.get("bot") is None:
            continue
        hit = r.get("flag") or (r["pro"] >= PRO_MIN and r["bot"] < PRO_MIN)
        if hit or mid in known:
            out[mid] = dict(key=r["key"], bot=r["bot"], pro=r["pro"], top=r["top"], flag=bool(r.get("flag")), dwin=r.get("dwin"), n=r["bot_n"],
                            desc=f"pro-universal gap {r['key']}: share of games (that lasted to the pro median time {mm(r['pro_med'])}) where the bot has/does it; pros {f(r['pro'])}")
    return out


# ------------------------------------------------------------------ report
def f(x, p=0):
    return "-" if x is None else f"{100 * x:.{p}f}%"


def sg(x):
    return "-" if x is None else f"{100 * x:+.0f}"


def sc1(x):
    return "-" if x is None else f"{100 * x:.1f}"


def n0(x):
    return "-" if x is None else f"{x:.0f}"


def mm(s):
    return "-" if s is None else f"{int(s // 60)}:{int(s % 60):02d}"


def table(rows, cols=True):
    L = ["| rank | event | pros all | pros top | pro 1st (med / p90) | bot (eligible) | bot raw | bot 1st (med) | win with (n) | win without (n) | dwin [95%] | score | flag |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        ci = r.get("dwin_ci")
        L.append(f"| {i} | {r['key']} | {f(r['pro'])} | {f(r['top'])} | {mm(r['pro_med'])} / {mm(r['pro_p90'])} | {f(r['bot'])} ({r['bot_n']}) | {f(r['bot_raw'])} | {mm(r['bot_med'])} | "
                 f"{f(r['win_yes'])} ({r['n_yes']}) | {f(r['win_no'])} ({r['n_no']}) | "
                 f"{sg(r['dwin'])}{'' if not ci else f' [{100 * ci[0]:+.0f},{100 * ci[1]:+.0f}]'} | "
                 f"{sc1(r['score'])} | {'**FLAG**' if r.get('flag') else ''} |")
    return L


def render(tag: str, level: str, rows: list, sc: dict, pros: list, top_n: int, also: dict, ncand: int, others_sc: dict, games: list) -> str:
    ranked = rank(rows)
    flagged = [r for r in ranked if r.get("flag")]
    W = []
    w = W.append
    w(f"# Pro-universal gaps: `{tag}` ({level})\n")
    w("Generated by `tools/pro_gaps.py` (re-run: `python tools/pro_gaps.py " + tag + (" --also " + " ".join(also) if also else "") + "`). Measured numbers only; limits in section 7.\n")
    w(f"Bot: {sc['n']} scored games, W/L/T {sc['W']}/{sc['L']}/{sc['T']} (Wilson95 {sc['wilson95'][0]:.3f}-{sc['wilson95'][1]:.3f}), {sc['adjudicated']} adjudicated; "
      f"scored by tools/score_tag.py (missing seeds {sorted(sc['missing'])}, post-gap not scored {len(sc['post_gap'])}).")
    gen = {}
    for g in pros:
        gen[g.get("general")] = gen.get(g.get("general"), 0) + 1
    w(f"Pros by general: {gen} (Superweapon/Laser/Air Force copies of a template are counted as the vanilla template).")
    w(f"Pros: {len(pros)} player-games, USA v USA, `{MAP_3OILS}` (stage 2 of the data manifest, all players), of which {top_n} are the top-player subset (stage 3). "
      f"Median pro game {mm(pct([g['dur'] for g in pros], 50))}; median bot game {mm(sc.get('median_len'))}.")
    w(f"Candidates: {ncand} vocabulary entries (every template as unit and as structure, every upgrade, science, power, order type); "
      f"{len(rows)} occur in at least one pro or bot game and are in the tables; **{len(flagged)} flagged** (pros >= 90% in the 3-oil set, bot < 80% on the eligible games).\n")
    ig, ct = integrity(games), capture_table(games)
    w("## 0. Capture and derricks in the bot's games, and data integrity" + NL)
    w("| group | games | W | L (incl. T) | win rate |" + NL + "|---|---|---|---|---|")
    for k in ("no_capture", "capture_no_derrick", "no_derrick_total", "derrick_owned"):
        c = ct[k]
        w(f"| {k} | {c['n']} | {c['W']} | {c['L']} | {f(c['W'] / c['n'] if c['n'] else None)} |")
    w(NL + f"Losses {ct['losses']}; share of losses in games that never owned a derrick: {f(ct['loss_share_no_derrick'])}. Capture = upgrade completed in the 30 s samples; derrick owned = TechOilDerrick in the bot's own structures of the samples." + NL)
    w(f"Data integrity: res.jsonl `money_earned` is missing (None) in {ig['money_none']} of {ig['n']} rows, of which {ig['money_none_adjudicated']} are adjudicated (adjudicated rows in total {ig['adjudicated']}): "
      f"the row writer leaves it out for killed games, so this tool never reads income from res.jsonl (`res_income` raises) and uses the samples (`income_of`). Games without a samples file: {ig['no_samples']}." + NL)
    w("## 1. Top 15 gaps (rank = (pro - bot) x (win with - win without))\n")
    w("`bot (eligible)`: games lasting at least the pros' median first-occurrence time (n in brackets). `bot raw`: all scored games. Times m:ss. `win with/without`: bot win rate on the eligible games, time-outs are losses.\n")
    W += table(ranked[:15])
    w("\n## 2. All flagged gaps (pros >= 90%, bot < 80%), by score\n")
    W += table(flagged) if flagged else ["none"]
    near = [r for r in ranked if not r.get("flag") and r["pro"] >= PRO_MIN and r["bot"] < PRO_MIN]
    w(NL + "Near misses (pros >= 90%, bot 80-90% on the eligible games; not flagged by the 80% rule):" + NL)
    W += table(near) if near else ["none"]
    w("\n## 3. Gaps without an impact estimate\n")
    w("Event never or always present in the eligible bot games, or fewer than %d games on one side: the gap exists but the win-rate difference cannot be measured here. By gap size.\n" % MIN_ELIG)
    noimp = sorted([r for r in ranked if not r.get("impact_ok") and r["pro"] >= 0.5], key=lambda r: -r["gap"])[:25]
    W += table(noimp) if noimp else ["none"]
    w("\n## 4. Order types (orders per player-game, counts only for the bot: res.jsonl has no times)\n")
    w("| order | pros | pro first med | pro orders/game (med, among users) | bot (eligible) | bot orders/game (med, among users) | dwin |\n|---|---|---|---|---|---|---|")
    for r in sorted([r for r in rows if r["kind"] == "order"], key=lambda r: -(r["pro"] - (r["bot"] or 0))):
        w(f"| {r['name']} | {f(r['pro'])} | {mm(r['pro_med'])} | {n0(r['pro_cnt_med'])} | {f(r.get('bot'))} | "
          f"{n0(r.get('bot_cnt_med'))} | {sg(r.get('dwin'))} |")
    w("\n## 5. Pro-only (not measurable on the bot from what every game has)\n")
    w("Sciences and special powers per name exist for the bot only in .rep re-simulations (not read here). Pros >= 50%:\n")
    w("| event | pros all | pros top | pro 1st (med / p90) | by 5 min | by 10 min |\n|---|---|---|---|---|---|")
    for r in sorted([r for r in rows if r["kind"] in ("science", "power") and r["pro"] >= 0.5], key=lambda r: -r["pro"]):
        w(f"| {r['key']} | {f(r['pro'])} | {f(r['top'])} | {mm(r['pro_med'])} / {mm(r['pro_p90'])} | {f(r['pro_by5'])} | {f(r['pro_by10'])} |")
    w("\n## 6. Things the bot does that pros (almost) never do\n")
    w("| event | pros | bot (eligible) | bot raw | win with (n) | win without (n) | dwin |\n|---|---|---|---|---|---|---|")
    odd = sorted([r for r in rows if r.get("bot") is not None and r["bot"] - r["pro"] > 0.3], key=lambda r: r["pro"] - r["bot"])[:20]
    for r in odd:
        w(f"| {r['key']} | {f(r['pro'])} | {f(r['bot'])} | {f(r['bot_raw'])} | {f(r['win_yes'])} ({r['n_yes']}) | {f(r['win_no'])} ({r['n_no']}) | {sg(r['dwin'])} |")
    if also:
        w("\n## 7a. Paired by seed across tags (top gaps)\n")
        w("For seeds where one of the tags {%s} has the event and another does not: mean of win(with) - win(without) over those seeds (each tag's scored games, same eligibility). Seeds with fewer than 5 such seeds give no estimate.\n" % ", ".join([tag] + list(also)))
        w("| event | seeds | paired dwin [95%] | pooled-per-tag dwin |\n|---|---|---|---|")
        for r in ranked[:15]:
            p = r.get("paired") or {}
            if p.get("diff") is not None:
                w(f"| {r['key']} | {p['seeds']} | {100 * p['diff']:+.0f} [{100 * p['ci'][0]:+.0f},{100 * p['ci'][1]:+.0f}] | {sg(r['dwin'])} |")
            else:
                w(f"| {r['key']} | {p.get('seeds', 0)} | n/a | {sg(r['dwin'])} |")
        w("\nTags in the paired view: " + "; ".join(f"{t} W/L/T {s['W']}/{s['L']}/{s['T']} of {s['n']}" for t, s in others_sc.items()) + ".")
    w("\n## 7. Limits and what is unverified\n")
    w("- Impact is observational: games with the event differ in length and strength; a positive win difference does not prove the event wins games. Pro-vs-bot frequency is the primary signal, the win difference is a ranking weight.\n"
      "- Bot units/structures/upgrades come from 30 s snapshots (`*.samples.jsonl`): a unit that lived <30 s between snapshots, or an upgrade completed and then lost, is not seen; bot frequencies for units are lower bounds. "
      "Whether a structure appears in the snapshot from placement or only from completion was not verified (a Barracks placed at 28 s shows at t=30 s in one game, which suggests placement).\n"
      "- Bot orders are counted from res.jsonl `sent_by_type` (orders the bot issued to the game); pro orders from the shard rows (one row per order the player gave, noop dropped). Counts per game are not comparable in rate (pro rows are deduplicated by the extraction, bot sends are not).\n"
      "- Sciences and powers per name: pros only (the bot's per-name data needs .rep re-simulation).\n"
      "- Pro first times are the first shard row that shows the event (rows are at the player's orders, so a few seconds late); the pro set mixes ratings in the 3-oil set (column `pros all`), `pros top` is stage 3 (Glicko-2 top players).\n"
      "- The 3-oil pro set includes games of any length; the bot columns use only games that lasted to the pros' median first time of the event.\n")
    return "\n".join(W) + "\n"


def run(tag, also=(), level="hard_nocheat_oil", protocol="unverified", expect=None, bot_cache=None, refresh=False, refresh_pros=False, general=None):
    cache = bot_cache or os.path.join(CACHE, "bots.json")
    store = json.load(open(cache)) if os.path.exists(cache) and not refresh else {}
    out = {}
    for t in [tag] + list(also):
        k = f"{t}|{ST.normalise_level(level)}"
        if k not in store:
            store[k] = collect_tag(t, level)
        out[t] = store[k]
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    json.dump(store, open(cache, "w"))
    pros = load_pros("3oils", refresh_pros, general=general)
    games, scs = {}, {}
    for t, raw in out.items():
        games[t], scs[t] = bot_games(raw, protocol, expect)
    return pros, games, scs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--also", nargs="*", default=[], help="more tags (same level) for the paired-by-seed view")
    ap.add_argument("--level", default="hard_nocheat_oil")
    ap.add_argument("--protocol", default="P-de71c4ae")
    ap.add_argument("--expect", type=int, default=180, help="protocol cap: seeds 0..expect-1")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "PRO_UNIVERSAL_GAPS.md"))
    ap.add_argument("--json", default=os.path.join(ROOT, "docs", "PRO_UNIVERSAL_GAPS.json"))
    ap.add_argument("--bot-cache")
    ap.add_argument("--refresh", action="store_true", help="re-read the bot rows from the hosts")
    ap.add_argument("--refresh-pros", action="store_true")
    ap.add_argument("--general", help="only pro player-games of this general (USA, Laser General, Superweapon General); default: all, SupW_/Laser_ templates mapped to vanilla")
    a = ap.parse_args(argv)
    pros, games, scs = run(a.tag, a.also, a.level, a.protocol, a.expect, a.bot_cache, a.refresh, a.refresh_pros, a.general)
    rows = analyse(pros, games[a.tag], {t: g for t, g in games.items() if t != a.tag} | {a.tag: games[a.tag]} if a.also else None)
    sc = dict(scs[a.tag])
    sc["median_len"] = pct([g["length"] for g in games[a.tag]], 50)
    md = render(a.tag, a.level, rows, sc, pros, sum(g["top"] for g in pros), a.also, len(candidates(_V())), {t: s for t, s in scs.items()}, games[a.tag])
    B, E = "<!-- reach:begin -->", "<!-- reach:end -->"      # keep the block tools/pro_reach.py --doc wrote
    if os.path.exists(a.out):
        prev = open(a.out, encoding="utf-8").read()
        if B in prev and E in prev:
            md = md.rstrip() + "\n\n" + prev[prev.index(B):prev.index(E) + len(E)] + "\n"
    open(a.out, "w", encoding="utf-8", newline="\n").write(md)
    json.dump(dict(tag=a.tag, level=a.level, n_bot=sc["n"], n_pro=len(pros), rows=rank(rows) + [r for r in rows if r not in rank(rows)]), open(a.json, "w"), indent=0)
    for i, r in enumerate(rank(rows)[:15], 1):
        print(f"{i:2d} {r['key']:55s} pro {f(r['pro'])} top {f(r['top'])} bot {f(r['bot'])} dwin {sg(r['dwin'])} score {sc1(r['score'])} {'FLAG' if r.get('flag') else ''}")
    print("flagged:", sum(1 for r in rows if r.get("flag")), "->", a.out)


if __name__ == "__main__":
    main()
