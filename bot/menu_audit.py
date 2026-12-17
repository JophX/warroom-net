"""Menu audit (31 Oct): does any button our bot can press differ from the game's? Recomputed from played games.

    python -m bot.menu_audit DIR [--base CKPT] [--jobs 12] [--out FILE.json] [--pro DIR --pro-games 200]

DIR holds g*.pkl as written by bot/online.py play(): rows {obs (zlib+pickle), trace, f, state0 in the first row}. Every row is
replayed through the Policy (Scored, as bot/rich_why.py does: the draws of the trace, the game's own plan state) with hooks on
the type menu, the upgrade menu and the order that comes out, and judged against two things that are not the masks:
  game   the next observation's header: `illegal` went up (refused), or `sent` went up and the order had no effect
         (a queued upgrade / unit absent from the next observation's queue, a power whose readiness did not fall)
  rules  the observation itself (upgrade state, queue, money, readiness, finished makers, orderable rows), read the way
         WarRoomActions.cpp and ProductionUpdate::queueUpgrade read them
--pro DIR (npz of top players) runs the other direction: pro orders our menu helpers would have closed (a wrongly closed
button), and (order type, power) / (order type, weapon slot) pairs no pro ever used (a button the control bar does not have).
Exit status 1 when any class below has a count.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

READY = 0.999
WINDOW = 600                  # frames within which a sent order should show in the next observation
VOCAB_DIRS = [os.environ.get("WARROOM_VOCAB", ""), r"C:\WarRoomBot\Trainer\UserData\WarRoom"]


def vocab(name: str) -> list:
    for d in VOCAB_DIRS:
        p = os.path.join(d, name + ".json") if d else ""
        if p and os.path.isfile(p):
            return [r[0] for r in json.load(open(p, encoding="utf-8"))]
    return []


class Acc:
    """Counters keyed by (class, thing); a few examples per class."""

    def __init__(self):
        self.n = Counter()
        self.ex = defaultdict(list)

    def add(self, cls: str, thing=None, ex=None, k: int = 1):
        self.n[(cls, thing)] += k
        if ex is not None and len(self.ex[cls]) < 6:
            self.ex[cls].append(ex)

    def merge(self, o: "Acc"):
        self.n.update(o.n)
        for c, v in o.ex.items():
            self.ex[c] = (self.ex[c] + v)[:6]


def scan(job: tuple) -> Acc:
    """One played game."""
    path, base, free = job              # free: None = replay the played draws; an int = sample the policy afresh with that seed
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)      # the memory state carries across decisions: with grad on, the graph of the whole game stays (9 GB)
    from bot import obs_spec as S
    import bot.imitate as I
    from bot.imitate import OT, POWERS, UNITS_OF, Policy
    from bot.online import Scored, restore
    E = lambda k: S.ENTITY.index(k)
    A = Acc()
    PW = vocab("powers")
    rows = pickle.load(open(path, "rb"))
    pol = Scored(base, device="cpu", temperature=0.8, map_name="!1v1 cxn 3 oils", upgrade_mask=True, button_rules=True, legal_menu=True,
                 seed=free or 0)
    if "state0" in rows[0]:
        restore(pol, rows[0]["state0"])
    rules, btn = pol.upg_rules, pol.btn
    needs = {p: u for p, u in pol.power_needs}
    NO = {v: k for k, v in OT.items()}
    st = {}
    orig_up, orig_s = pol._upgrades_allowed, pol._sample

    def up_hook(obs, b):
        r = orig_up(obs, b)
        st["up_ok"] = r.cpu().numpy().copy()
        st["umask"] = b["umask"][0].cpu().numpy().copy()
        return r
    pol._upgrades_allowed = up_hook

    def smp(logits, temp=None):
        a = orig_s(logits, temp)
        if "type" not in st:
            st["type"] = (logits.detach().float().cpu().numpy() > -1e3)
        return a
    pol._sample = smp
    ob_orig = I.observation_batch

    def ob_hook(*a, **k):                    # the batch the menus are cut from (after _lock_powers, b["powers"] is the power menu)
        st["b"] = ob_orig(*a, **k)
        return st["b"]
    I.observation_batch = ob_hook
    # memory: observations stay compressed; only this one and the next are open (a game's 400 open observations took 18 GB)
    dec = lambda k: pickle.loads(zlib.decompress(rows[k]["obs"]))
    g = os.path.basename(path)
    nxt_obs = dec(0)
    for k, x in enumerate(rows):
        obs = nxt_obs
        nxt_obs = dec(k + 1) if k + 1 < len(rows) else None
        st.clear()
        sold = dict(pol.selling)
        pw0 = obs.powers.copy()              # before the Policy's masks touch it
        pol.begin(None if free is not None else x["trace"])
        try:
            orders = Policy._act.__wrapped__(pol, obs)
        except Exception as e:                      # a desync of the replay: counted, never silent
            A.add("replay_error", type(e).__name__, ex=(g, x["f"], str(e)[:100]))
            continue
        o = orders[0] if orders else None
        if o is not None and o.type == "noop" and o.delay_frames in (15, 30):
            A.add("INFO early return (no order sent)", o.delay_frames)          # 15: an empty argument/template menu; 30: no order type left
        h0 = obs.header
        ent = obs.entities
        n = len(ent)
        money = float(obs.scalars[S.SCALAR.index("money")])
        typ_off = st.get("type")
        if typ_off is not None:
            for t in np.nonzero(typ_off)[0]:
                A.add("offered_type", NO[int(t)])
        # ---- menu-wide: every decision, every upgrade / power the menu offers
        if typ_off is not None and typ_off[OT["queue_upgrade"]] and "up_ok" in st:
            queued = {int(q[1]) for q in obs.queue if q[0] == 2}
            for u in np.nonzero(st["up_ok"])[0]:
                u = int(u)
                r = rules[u]
                A.add("offered_upgrade", u)
                if r["player"] and obs.upgrades[u] in (1, 2):
                    A.add("MENU upgrade offered while owned/in production (player-wide)", u, ex=(g, x["f"], u, int(obs.upgrades[u])))
                if r["player"] and u in queued:
                    A.add("MENU upgrade offered while queued (player-wide)", u, ex=(g, x["f"], u))
                if r["cost"] > money:
                    A.add("MENU upgrade offered without money", u, ex=(g, x["f"], u, r["cost"], money))
                t = ent[:, E("template")].astype(np.int64)
                if not (np.isin(t, r["makers"]) & (ent[:, E("built")] >= 1) & (st["umask"][:n] > 0)).any():
                    A.add("MENU upgrade offered with no finished maker", u, ex=(g, x["f"], u))
        if typ_off is not None and any(typ_off[p] for p in POWERS):
            menu = st["b"]["powers"][0].numpy()        # the power menu as the Policy cut it
            for p in np.nonzero(menu >= 0)[0]:
                p = int(p)
                A.add("offered_power", p)
                if pw0[p] < READY:
                    A.add("MENU power offered while not ready", p)
                col = (btn.get("plan_powers") or {}).get(str(p))
                if col and obs.scalars[S.SCALAR.index(col)] > 0.5:
                    A.add("MENU battle plan offered while it is the active plan", p)
        if o is None or o.type == "noop":
            continue
        typ = OT[o.type]
        A.add("drawn_type", o.type)
        # ---- the game's answer: next observation (meaningless when the policy is sampled afresh on recorded states)
        nxt = nxt_obs if free is None else None
        refused = noeffect = None
        if nxt is not None and nxt.header["obs_seq"] == h0["obs_seq"] + 1:
            refused = nxt.header["illegal"] > h0["illegal"]
            sent = nxt.header["sent"] > h0["sent"]
            A.add("refused_type" if refused else "sent_type", o.type)
            if refused:
                A.add("refused_by_arg", (o.type, o.tmpl if o.tmpl >= 0 else o.power if o.power >= 0 else -1),
                      ex=(g, x["f"], o.type, o.tmpl, o.power, len(o.units)))
        else:
            sent = None
        within = nxt is not None and nxt.header["frame"] - h0["frame"] <= WINDOW
        def bad(cls, thing, ex=None):
            A.add(cls, thing, ex=ex)
            if refused:
                A.add(cls + " [refused]", thing)
        if sold and o.units:
            ids = {int(obs.ids[q]) for q in o.units if q < len(obs.ids)}
            if ids & {i for i, f0 in sold.items() if h0["frame"] - f0 < 6 * 60}:
                A.add("INFO order names a building sold less than 6 s ago (the dispatcher drops structures from unit orders)", o.type)
        # ---- units of the order against the dispatcher's unit rules
        if typ in UNITS_OF and o.units:
            mob, armed = UNITS_OF[typ]
            um = obs.unit_mask
            nb = 0
            for r in o.units:
                if r >= n or not um[r] or ent[r, E("inside")] != 0 or (mob and ent[r, E("structure")] > 0 and not (armed and (ent[r, E("antimask")] > 0 or ent[r, E("contained")] > 0))):
                    nb += 1
            if nb == len(o.units):
                bad("DRAW order with no unit the dispatcher takes", o.type, ex=(g, x["f"], o.type, o.units[:4]))
            elif nb:
                A.add("order with some units the dispatcher drops", o.type)
        # ---- per type
        if o.type == "queue_upgrade":
            u = o.tmpl
            r = rules[u]
            A.add("drawn_upgrade", u)
            (A.add("refused_upgrade", u, ex=(g, x["f"], u, int(obs.upgrades[u]), money)) if refused else None)
            if r["player"] and obs.upgrades[u] in (1, 2):
                bad("DRAW upgrade owned/in production", u, ex=(g, x["f"], u, int(obs.upgrades[u])))
            if r["cost"] > money:
                bad("DRAW upgrade without money", u, ex=(g, x["f"], u, r["cost"], money))
            t = ent[:, E("template")].astype(np.int64)
            fin = np.isin(t, r["makers"]) & (ent[:, E("built")] >= 1)
            if not any(0 <= q < n and fin[q] for q in o.units):
                bad("DRAW upgrade with no finished maker among the units", u, ex=(g, x["f"], u, o.units[:4]))
            if any(0 <= q < n and ent[q, E("queue_n")] >= btn["queue_max"].get(str(int(t[q])), 0) for q in o.units[:1]):
                bad("DRAW upgrade at a full queue", u, ex=(g, x["f"], u))
            if not r["player"] and obs.upgrades[u] > 0:
                A.add("drawn object upgrade the observation already shows somewhere", u)
            if nxt is not None and refused is False and within and (r["player"] or obs.upgrades[u] == 0):   # an object upgrade already shown on another building cannot be told from the observation
                q1 = any(int(q[0]) == 2 and int(q[1]) == u for q in nxt.queue)
                if not q1 and not (nxt.upgrades[u] > 0 and (r["player"] or obs.upgrades[u] == 0)):
                    A.add("SENT upgrade with no effect", u, ex=(g, x["f"], u, int(obs.upgrades[u])))
        elif o.type == "queue_unit":
            t_ = o.tmpl
            A.add("drawn_template", ("queue_unit", t_))
            t = ent[:, E("template")].astype(np.int64)
            if t_ not in set(int(v) for v in obs.buildable):
                bad("DRAW unit not buildable now (prerequisite, money, maxed)", t_, ex=(g, x["f"], t_, money))
            ok = np.isin(t, btn["makers"].get(str(t_), [])) & (ent[:, E("built")] >= 1) & (ent[:, E("inside")] == 0)
            qmax = np.array([btn["queue_max"].get(str(int(v)), 9) for v in t])
            ok &= ent[:, E("queue_n")] < qmax
            if not any(0 <= q < n and ok[q] for q in o.units):
                bad("DRAW unit with no producer in the units (no maker/unfinished/full/inside)", t_, ex=(g, x["f"], t_, o.units[:4]))
            if nxt is not None and refused is False and nxt.header["frame"] - h0["frame"] < 240:   # infantry finish in ~5 s (measured: all 17 gaps were 306-600 frames, money was spent)
                if not any(int(q[0]) == 1 and int(q[1]) == t_ for q in nxt.queue):
                    A.add("SENT unit absent from the next queue", t_, ex=(g, x["f"], t_))
        elif o.type == "construct":
            A.add("drawn_template", ("construct", o.tmpl))
            if o.tmpl not in set(int(v) for v in obs.buildable):
                bad("DRAW building not buildable now", o.tmpl, ex=(g, x["f"], o.tmpl, money))
        elif o.type == "cancel_unit":
            if not any(int(q[0]) == 1 and int(q[1]) == o.tmpl for q in obs.queue):
                bad("DRAW cancel_unit of something not queued", o.tmpl, ex=(g, x["f"], o.tmpl))
        elif o.type == "cancel_upgrade":
            if not any(int(q[0]) == 2 and int(q[1]) == o.tmpl for q in obs.queue):
                bad("DRAW cancel_upgrade of something not queued", o.tmpl, ex=(g, x["f"], o.tmpl))
        elif o.type in ("power", "power_at_object", "power_at_location"):
            p = o.power
            A.add("drawn_power", (o.type, p))
            r_ = float(pw0[p]) if p >= 0 else -1
            if r_ < 0:
                bad("DRAW power not owned", (o.type, p), ex=(g, x["f"], o.type, p))
            elif r_ < READY:
                bad("DRAW power not ready", (o.type, p), ex=(g, x["f"], o.type, p, round(r_, 2)))
            if p in needs and obs.upgrades[needs[p]] != 2:
                bad("DRAW power locked by its upgrade", (o.type, p), ex=(g, x["f"], o.type, p))
            plan = {"HoldTheLine": "plan_hold", "SearchAndDestroy": "plan_search", "Bombardment": "plan_bombard"}
            nmp = PW[p] if p < len(PW) else ""
            if nmp.startswith("Command_InitiateBattlePlan"):
                col = plan.get(nmp.split("Plan")[-1])
                if col and obs.scalars[S.SCALAR.index(col)] > 0.5:
                    bad("DRAW battle plan already active", (o.type, p), ex=(g, x["f"], nmp))
            src = btn["power_sources"].get(str(p))
            if src and not (np.isin(ent[:, E("template")].astype(np.int64), src) & (ent[:, E("built")] >= 1) & (ent[:, E("relation")] == 0)).any():
                bad("DRAW power with no finished source", (o.type, p), ex=(g, x["f"], o.type, p))
            if o.type == "power_at_object" and o.target_row >= 0:
                rels = btn["power_targets"].get(str(p))
                if rels and int(ent[o.target_row, E("relation")]) not in rels:
                    bad("DRAW power target of the wrong relation", (o.type, p), ex=(g, x["f"], p, int(ent[o.target_row, E("relation")])))
            if nxt is not None and refused is False and within and r_ >= READY and nxt.powers[p] > r_ - 0.3:
                A.add("INFO power readiness unchanged after send (cooldown-less powers included)", (o.type, p), ex=(g, x["f"], o.type, p))
        elif o.type == "buy_science":
            A.add("drawn_science", o.power)
            if not obs.sciences[o.power]:
                bad("DRAW science not buyable", o.power, ex=(g, x["f"], o.power))
    return A


# ---------------------------------------------------------------- pro data, the other direction

def pro_scan(job: tuple) -> Acc:
    path, base = job
    import torch
    torch.set_num_threads(1)
    from bot import obs_spec as S
    from bot.imitate import OT, POWERS, WEAPON_SLOT, Policy
    E = lambda k: S.ENTITY.index(k)
    A = Acc()
    d = np.load(path, allow_pickle=True)
    NO = {v: k for k, v in OT.items()}
    pol = Policy(base, device="cpu", upgrade_mask=True, button_rules=True, legal_menu=True)
    rules, btn = pol.upg_rules, pol.btn
    needs = {p: u for p, u in pol.power_needs}
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    typ, tmpl, power, units = d["type"], d["tmpl"], d["power"], d["units"]
    for i in range(len(typ)):
        t = NO.get(int(typ[i]))
        A.add("pro_type", t)
        if int(typ[i]) in POWERS | WEAPON_SLOT:
            A.add("pro_pair", (t, int(power[i])))
        if t not in ("queue_upgrade", "queue_unit", "power", "power_at_object", "power_at_location", "buy_science", "cancel_unit", "cancel_upgrade"):
            continue
        lo, hi = off[i], off[i + 1]
        ent = d["ent"][lo:hi].astype(np.float32)
        um = d["unit_mask"][lo:hi].astype(bool)
        queue = d["queue"][i]
        ups = d["upgrades"][i]
        money = float(d["scalars"][i][S.SCALAR.index("money")])
        n = len(ent)
        tm = ent[:, E("template")].astype(np.int64)
        us = [int(v) for v in units[i] if v >= 0 and v < n]
        if t == "queue_upgrade":
            u = int(tmpl[i])
            r = rules[u]
            why = None
            if r["player"] and ups[u] in (1, 2):
                why = "owned/in production"
            elif r["cost"] > money:
                why = "cost above money"
            elif not any(np.isin(tm[q], r["makers"]) and ent[q, E("built")] >= 1 for q in us):
                why = "no finished maker among the pro's units"
            A.add("pro_ok", t)
            if why:
                A.add("PRO order our menu would close", (t, why, u), ex=(os.path.basename(path), int(d["frame"][i]), u, why))
        elif t == "queue_unit":
            u = int(tmpl[i])
            A.add("pro_ok", t)
            ok = np.isin(tm, btn["makers"].get(str(u), [])) & (ent[:, E("built")] >= 1) & (ent[:, E("inside")] == 0)
            qmax = np.array([btn["queue_max"].get(str(int(v)), 9) for v in tm])
            ok &= ent[:, E("queue_n")] < qmax
            if u not in set(int(v) for v in d["buildable"][i] if v >= 0):
                A.add("PRO order our menu would close", (t, "not in buildable", u), ex=(os.path.basename(path), int(d["frame"][i]), u, money))
            elif not (ok & um).any():
                A.add("PRO order our menu would close", (t, "no producer row", u), ex=(os.path.basename(path), int(d["frame"][i]), u))
        elif t in ("power", "power_at_object", "power_at_location"):
            p = int(power[i])
            A.add("pro_ok", t)
            r_ = float(d["powers"][i][p])
            why = "not owned" if r_ < 0 else "locked by upgrade" if (p in needs and ups[needs[p]] != 2) else "not ready (<%.3f)" % READY if r_ < READY else None
            if why:
                A.add("PRO order our menu would close", (t, why, p), ex=(os.path.basename(path), int(d["frame"][i]), p, why))
        elif t == "buy_science":
            A.add("pro_ok", t)
            if not d["sciences"][i][int(power[i])]:
                A.add("PRO order our menu would close", (t, "not buyable", int(power[i])))
        elif t in ("cancel_unit", "cancel_upgrade"):
            k = 1 if t == "cancel_unit" else 2
            A.add("pro_ok", t)
            if not any(int(q[0]) == k and int(q[1]) == int(tmpl[i]) for q in queue):
                A.add("PRO order our menu would close", (t, "not in queue", int(tmpl[i])))
    return A


# ---------------------------------------------------------------- report

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--base", default=os.environ.get("WARROOM_BASE", "/scratch/user/auto_ladder/workers/pass_18.pt"))
    ap.add_argument("--jobs", type=int, default=4, help="at most 6: each game replay holds a network and one observation pair")
    ap.add_argument("--out", default="")
    ap.add_argument("--free", type=int, default=None, help="sample the policy afresh (this seed) on the recorded states instead of replaying the draws: "
                    "tests a changed Policy for crashes, empty menus and rule breaks (no game answer is judged)")
    ap.add_argument("--games", type=int, default=0, help="only the first N game files")
    ap.add_argument("--pro", default="")
    ap.add_argument("--pro-games", type=int, default=200)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.dir, "g*.pkl")), key=lambda f: (len(f), f))
    if a.games:
        files = files[:a.games]
    A = Acc()
    with ProcessPoolExecutor(max(1, min(a.jobs, 6)), max_tasks_per_child=1) as ex:
        for r in ex.map(scan, [(f, a.base, a.free) for f in files]):
            A.merge(r)
        P = Acc()
        if a.pro:
            pf = sorted(glob.glob(os.path.join(a.pro, "*.npz")))[::max(1, len(glob.glob(os.path.join(a.pro, "*.npz"))) // a.pro_games)][:a.pro_games]
            for r in ex.map(pro_scan, [(f, a.base) for f in pf]):
                P.merge(r)
    tm, up, pw, sc = vocab("templates"), vocab("upgrades"), vocab("powers"), vocab("sciences")
    def nm(thing, cls=""):
        if isinstance(thing, tuple) and len(thing) == 2 and isinstance(thing[1], int):
            v = pw if thing[0].startswith("power") else tm if thing[0] in ("queue_unit", "construct") else []
            return f"{thing[0]} {v[thing[1]] if thing[1] < len(v) else thing[1]}"
        if isinstance(thing, int):
            v = pw if "power" in cls else tm if "unit" in cls or "building" in cls else up
            return v[thing] if 0 <= thing < len(v) else thing
        return thing

    def show(cls, thing):
        if isinstance(thing, tuple) and len(thing) == 2 and cls.endswith("template"):
            return f"{thing[0]} {tm[thing[1]] if thing[1] < len(tm) else thing[1]}"
        return str(thing)
    print(f"{len(files)} games; orders drawn {sum(v for (c, _), v in A.n.items() if c == 'drawn_type')}, "
          f"refused {sum(v for (c, _), v in A.n.items() if c == 'refused_type')}, sent {sum(v for (c, _), v in A.n.items() if c == 'sent_type')}")
    print("\n== per order type: offered at a decision / drawn / sent / refused")
    types = sorted({t for (c, t) in A.n if c in ("offered_type", "drawn_type")})
    for t in types:
        print(f"  {t:26s} offered {A.n[('offered_type', t)]:7d}  drawn {A.n[('drawn_type', t)]:6d}  sent {A.n[('sent_type', t)]:6d}  refused {A.n[('refused_type', t)]:5d}")
    print("\n== refused by (type, template/upgrade/power)")
    for (c, t), v in sorted(A.n.items(), key=lambda kv: -kv[1]):
        if c == "refused_by_arg":
            ty, arg = t
            name = (up[arg] if ty in ("queue_upgrade", "cancel_upgrade") and arg < len(up) else tm[arg] if ty in ("queue_unit", "construct", "cancel_unit") and arg < len(tm)
                    else pw[arg] if ty.startswith("power") and arg < len(pw) else sc[arg] if ty == "buy_science" and arg < len(sc) else arg)
            print(f"  {ty:20s} {name!s:48s} {v}")
    print("\n== upgrades: offered (decisions) / drawn / refused")
    for u in sorted({t for (c, t) in A.n if c in ("offered_upgrade", "drawn_upgrade")}):
        print(f"  {nm(u)!s:46s} offered {A.n[('offered_upgrade', u)]:6d} drawn {A.n[('drawn_upgrade', u)]:4d} refused {A.n[('refused_upgrade', u)]:3d}")
    print("\n== powers: offered (decisions) / offered while not ready / drawn by type")
    for p in sorted({t for (c, t) in A.n if c == "offered_power"}):
        drawn = {t[0]: v for (c, t), v in A.n.items() if c == "drawn_power" and t[1] == p}
        print(f"  {pw[p] if p < len(pw) else p!s:52s} offered {A.n[('offered_power', p)]:6d} not ready {A.n[('MENU power offered while not ready', p)]:6d} drawn {drawn}")
    bad = Counter()
    for (c, t), v in A.n.items():
        if c.split(" ")[0] in ("MENU", "DRAW", "SENT", "replay_error", "refused_type", "order") and not c.endswith("[refused]") and not c.startswith("order with some"):
            bad[c] += v
    print("\n== MISMATCHES (class: count), ranked")
    for c, v in bad.most_common():
        print(f"  {v:7d}  {c}")
        top = sorted(((t, n) for (cc, t), n in A.n.items() if cc == c), key=lambda z: -z[1])[:6]
        print("           " + ", ".join(f"{nm(t, c)}:{n}" for t, n in top if t is not None))
        for e in A.ex.get(c, [])[:2]:
            print("           e.g.", e)
    for e in A.ex.get("refused_by_arg", [])[:6]:
        print("  refused e.g.", e)
    for (c, t), v in sorted(((k, v) for k, v in A.n.items() if k[0].startswith("INFO")), key=lambda kv: str(kv[0])):
        print(f"  info {v:7d}  {c} {t if t is not None else ''}")
    if a.pro:
        print("\n== PRO direction (orders our menu would close)")
        ok = {t: v for (c, t), v in P.n.items() if c == "pro_ok"}
        grp = Counter()
        for (c, t), v in P.n.items():
            if c.startswith("PRO"):
                grp[(t[0], t[1])] += v
        for (ty, why), v in grp.most_common():
            print(f"  {v:6d} of {ok.get(ty, '?')} pro {ty}: {why}")
        used = Counter({t: v for (c, t), v in P.n.items() if c == "pro_pair"})
        offered_pairs = Counter({t: v for (c, t), v in A.n.items() if c == "drawn_power"})
        for pair, v in offered_pairs.items():
            if used[pair] == 0 and pair[0].startswith("power"):
                print(f"  pair never used by the pros but drawn by the bot {v}x: {pair[0]} {pw[pair[1]] if pair[1] < len(pw) else pair[1]}")
                bad["pair never used by pros"] += v
        bad.update({f"PRO closed {t}": v for (c, t), v in P.n.items() if c.startswith("PRO")})
    if a.out and a.pro:
        json.dump([[c, t if not isinstance(t, tuple) else list(t), v] for (c, t), v in P.n.items()], open(a.out + ".pro", "w"), default=str)
    if a.out:
        json.dump({"n": [[c, t if not isinstance(t, tuple) else list(t), v] for (c, t), v in A.n.items()], "ex": A.ex}, open(a.out, "w"), default=str)
    print("\nFINISHED; mismatch classes:", len(bad), "total", sum(bad.values()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
