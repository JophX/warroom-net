"""regress3nov analysis (3 Nov 2026, docs/REGRESSION_3NOV.md): every fetched result row and r3 trace (coord_r3.py fetch) -> one table per
arm and the determinism checks. Read only.
  W/L/T: won True / False / time-out (a win needs the engine's own result; a time-out is a loss for RL, user 31 Oct)
  CC, PP, derricks: distinct own objects of the template seen in the bot's view (r3 trace: engine ids), mean per game
  sells: buildings in the bot's sell orders, mean per game; stuck: longest run of the shown next plan entry blocked (s), median
  capture: games whose Upgrade_InfantryCaptureBuilding reached state 2 (done) / games with a cancel_upgrade of it
usage: python analyze_r3.py [--arms A,At,...] [--json out.json]"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

LOCAL = r"C:\WarRoomBot\v10games\regress3nov"
BASE = r"C:\WarRoomBot\v10games\p18\coord\p18.json"
DEMO = r"C:\WarRoomBot\v10games\p18demo\coord\demo.json"
CAPTURE = "Upgrade_InfantryCaptureBuilding"


def load():
    rows, traces = {}, {}
    for p in glob.glob(os.path.join(LOCAL, "hosts", "*", "*", "results.jsonl")):
        for ln in open(p):
            if ln.strip():
                r = json.loads(ln)
                k = (r["item"], r["level_name"], r["game"])
                if k not in rows or r.get("attempt", 1) > rows[k].get("attempt", 1):
                    rows[k] = r
    for p in glob.glob(os.path.join(LOCAL, "hosts", "*", "*", "reps", "*.r3_trace.json")):
        item = os.path.basename(os.path.dirname(os.path.dirname(p)))
        t = json.load(open(p))
        traces[(item, t["level"], t["g"])] = t
    return rows, traces


def res(r):
    return "W" if r.get("won") is True else "L" if r.get("won") is False else "T"


def capture_of(t):
    if not t:
        return None, None
    done = any(u[4] == CAPTURE and u[3] == 2 for u in t.get("up", []))
    names = {}
    for f, k, a, b, nm in t.get("up", []):
        names[k] = nm
    cap_idx = [k for k, nm in names.items() if nm == CAPTURE]
    cancels = sum(v for kk, v in t.get("orders", {}).items() if kk.startswith("cancel_upgrade:") and cap_idx and kk.split(":")[1] == str(cap_idx[0]))
    return done, cancels


def owned_up(t, length_s):
    """Seconds during which the shown next plan entry (the model's z_next) is an upgrade the game already shows as being researched
    or done (state > 0): a pointer that can never move by an order, since the game offers no button for an owned upgrade.
    Returns (seconds, the last next entry's name, whether that entry is such an upgrade at the end, the [from, to) frame intervals)."""
    if not t or not t.get("next"):
        return None, None, None, []
    kind, idx, names = t.get("kind", []), t.get("idx", []), t.get("idx_name", [])
    ups = sorted((u[0], u[1], u[3]) for u in t.get("up", []))
    end_f = int(round((length_s or 0) * 60))
    nxt = t["next"] + [[max(end_f, t["next"][-1][0]), None]]
    state, j, tot, iv = {}, 0, 0.0, []
    for (f0, k), (f1, _) in zip(nxt[:-1], nxt[1:]):
        # walk the upgrade events inside [f0, f1): the entry's upgrade state may change while the pointer stays
        cur = f0
        while j < len(ups) and ups[j][0] <= f0:
            state[ups[j][1]] = ups[j][2]
            j += 1
        jj = j
        while True:
            nxt_f = ups[jj][0] if jj < len(ups) and ups[jj][0] < f1 else f1
            if k is not None and 0 <= k < len(kind) and kind[k] == 2 and state.get(idx[k], 0) > 0 and nxt_f > cur:
                tot += (nxt_f - cur) / 60.0
                if iv and iv[-1][1] == cur:
                    iv[-1][1] = nxt_f
                else:
                    iv.append([cur, nxt_f])
            if nxt_f >= f1:
                break
            state[ups[jj][1]] = ups[jj][2]
            cur = nxt_f
            jj += 1
        j = jj
    k = t["next"][-1][1]
    last_owned = k is not None and 0 <= k < len(kind) and kind[k] == 2 and state.get(idx[k], 0) > 0
    return tot, (names[k] if k is not None and 0 <= k < len(names) else None), last_owned, iv


CC_TMPL = 210        # AmericaCommandCenter in the hosts' templates.json (e1u lean); a trace's orders key "construct:210"


def frozen_split(t, iv, length_s):
    """Command Center construct orders, Command Center construct cancels and sold buildings, inside / outside the frozen intervals of
    owned_up, and the game's frames inside / in all: is the behaviour concentrated where the pointer is frozen?"""
    inside = lambda f: any(a <= f < b for a, b in iv)
    cc_in = cc_all = can_in = can_all = s_in = s_all = 0
    last_cc = None
    for f, typ, tm in t.get("make", []):
        if typ == "construct" and tm == CC_TMPL:
            cc_all += 1
            cc_in += inside(f)
            last_cc = f
        elif typ == "cancel_construct" and last_cc is not None:
            can_all += 1
            can_in += inside(f)
    for s in t.get("sell", []):
        s_all += s["n"]
        s_in += s["n"] * inside(s["f"])
    end_f = max(int(round((length_s or 0) * 60)), 1)
    return dict(cc_in=cc_in, cc_all=cc_all, can_in=can_in, can_all=can_all, s_in=s_in, s_all=s_all,
                f_in=sum(b - a for a, b in iv), f_all=end_f)


def table(rows, traces, arms):
    out = {}
    for arm in arms:
        ks = sorted(k for k in rows if k[0] == arm)
        if not ks:
            continue
        by_level = defaultdict(list)
        for k in ks:
            by_level[k[1]].append(k)
        for level, kk in by_level.items():
            rs = [rows[k] for k in kk]
            ts = [traces.get(k) for k in kk]
            r3 = [r.get("r3") or {} for r in rs]
            cap = [capture_of(t) for t in ts]
            ou = [owned_up(t, r.get("length_s")) for t, r in zip(ts, rs)]
            fz = [frozen_split(t, o[3], r.get("length_s")) for t, o, r in zip(ts, ou, rs) if t]
            fs = {k: sum(x[k] for x in fz) for k in ("cc_in", "cc_all", "can_in", "can_all", "s_in", "s_all", "f_in", "f_all")}
            w = sum(res(r) == "W" for r in rs)
            l_ = sum(res(r) == "L" for r in rs)
            stuck = [x.get("longest_stuck_s") for x in r3 if x.get("longest_stuck_s") is not None]
            out[(arm, level)] = dict(
                games=len(rs), W=w, L=l_, T=len(rs) - w - l_,
                cc=round(float(np.mean([x.get("cc", 0) for x in r3])), 1) if r3 else None,
                cc_max=max([x.get("cc", 0) for x in r3]) if r3 else None,
                pp=round(float(np.mean([x.get("pp", 0) for x in r3])), 1),
                derricks=round(float(np.mean([x.get("derricks", 0) for x in r3])), 1),
                sells=round(float(np.mean([x.get("sells", 0) for x in r3])), 1),
                sells_max=max([x.get("sells", 0) for x in r3]) if r3 else None,
                stuck_med=round(float(np.median(stuck)), 0) if stuck else None,
                stuck_over_p99=round(float(np.mean([x.get("stuck_over_p99", 0) for x in r3])), 2),
                capture_done=sum(1 for c in cap if c[0]), capture_cancel_games=sum(1 for c in cap if c[1]),
                capture_cancels=sum(c[1] or 0 for c in cap),
                owned_up_s=round(float(np.mean([o[0] for o in ou if o[0] is not None])), 0) if any(o[0] is not None for o in ou) else None,
                owned_up_end=sum(1 for o in ou if o[2]),
                end_entry=dict(Counter(o[1] for o in ou if o[1])),
                cc_orders=round(fs["cc_all"] / max(len(fz), 1), 1), cc_orders_max=max([x["cc_all"] for x in fz] or [0]),
                cc_cancels=round(fs["can_all"] / max(len(fz), 1), 1),
                # pooled over the arm's games: share of game time with the pointer frozen on an owned upgrade, and of the CC orders,
                # CC cancels and sold buildings that fell in that time
                frozen=dict(time=round(fs["f_in"] / max(fs["f_all"], 1), 3), cc=f"{fs['cc_in']}/{fs['cc_all']}",
                            cancel=f"{fs['can_in']}/{fs['can_all']}", sold=f"{fs['s_in']}/{fs['s_all']}"),
                seq=" ".join(f"{k[2]}{res(rows[k])}" for k in kk))
    return out


def same(a, b):
    return a is not None and b is not None and a.get("won") == b.get("won") and abs((a.get("length_s") or 0) - (b.get("length_s") or 0)) < 0.05


def checks(rows):
    out = {}
    base = json.load(open(BASE))["rows"]
    demo = json.load(open(DEMO))["rows"]

    def ref_rows(src, names=None):
        d = {}
        for r in (src.values() if isinstance(src, dict) else src):
            if isinstance(r, dict) and "game" in r:
                lv = r.get("level_name") or r.get("level")
                d[((names or {}).get(lv, lv), r["game"])] = r
        return d
    # p18base names its levels by the runner's key: "easy" ran easy_nocheat+oil, "hard" hard_nocheat+oil (runner_p18.LEVEL_ARG)
    b, dm = ref_rows(base, {"easy": "easy_nocheat+oil", "hard": "hard_nocheat+oil"}), ref_rows(demo)
    for arm, ref, name in (("A", b, "A = p18base rows"), ("At", b, "At = p18base rows"), ("Hd", dm, "Hd = demo rows"), ("B", None, None)):
        if ref is None:
            continue
        pairs = [(k, rows[k], ref.get((k[1], k[2]))) for k in rows if k[0] == arm and ref.get((k[1], k[2])) is not None]
        out[name] = (sum(same(x, y) for _, x, y in pairs), len(pairs), [f"{k[2]}:{res(x)}{(x.get('length_s') or 0):.0f}/{res(y)}{(y.get('length_s') or 0):.0f}"
                                                                   for k, x, y in pairs if not same(x, y)])
    # ST/STT: the 4 seeds that draw plan 3986392 (its player has no other game, so no style) must equal H/HT exactly; the others may not
    for a1, a2 in (("At", "A"), ("HNP", "H"), ("BT", "At"), ("BTT", "At"), ("CNT", "H"), ("W0", "H"), ("HT", "H"), ("ST", "H"), ("STT", "HT"),
                   ("UST", "US"), ("HTd", "Hd"), ("HTh", "Hh"), ("USTh", "USh"), ("UUS", "US")):
        pairs = [(k, rows[k], rows.get((a2, k[1], k[2]))) for k in rows if k[0] == a1 and (a2, k[1], k[2]) in rows]
        out[f"{a1} = {a2}"] = (sum(same(x, y) for _, x, y in pairs), len(pairs), [f"{k[2]}:{res(x)}{(x.get('length_s') or 0):.0f}/{res(y)}{(y.get('length_s') or 0):.0f}"
                                                                           for k, x, y in pairs if not same(x, y)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A,At,H,HNP,B,Hd,NR,US,MK,BT,ZK,NP,W0,CNT,HT,BTT,NRT,UST,MKT,ZKT,NPT,W0T,CNTT,ST,STT,HTd,Ah,Hh,HTh,USh,USTh,USd,Ad,"
                                      "UUS,USY,UNL")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows, traces = load()
    tb = table(rows, traces, a.arms.split(","))
    print(f"{'arm':5} {'level':18} {'n':>3} {'W':>3} {'L':>3} {'T':>3} {'CC':>5} {'CCmax':>5} {'PP':>4} {'der':>4} {'sell':>5} {'smax':>4} {'stuck':>6} {'>p99':>5} "
          f"{'capD':>4} {'capC':>4} {'ownUp':>6} {'oEnd':>4}  seq")
    tot = defaultdict(lambda: [0, 0, 0, 0])
    for (arm, level), v in tb.items():
        print(f"{arm:5} {level:18} {v['games']:3} {v['W']:3} {v['L']:3} {v['T']:3} {v['cc']:5} {v['cc_max']:5} {v['pp']:4} {v['derricks']:4} {v['sells']:5} {v['sells_max']:4} "
              f"{v['stuck_med']!s:>6} {v['stuck_over_p99']:5} {v['capture_done']:4} {v['capture_cancel_games']:4} {v['owned_up_s']!s:>6} {v['owned_up_end']:4}  {v['seq']}")
        for i, x in enumerate((v["games"], v["W"], v["L"], v["T"])):
            tot[arm][i] += x
    print("all levels:", " | ".join(f"{a} {n} games {w}W {l_}L {t_}T" for a, (n, w, l_, t_) in tot.items()))
    print("frozen pointer (next entry = an upgrade already started or done): share of game time, and CC orders / CC cancels / sold "
          "buildings in that time, pooled per arm and level")
    for (arm, level), v in tb.items():
        z = v["frozen"]
        print(f"  {arm:5} {level:18} CC orders {v['cc_orders']:5} (max {v['cc_orders_max']:3}) cancels {v['cc_cancels']:5}   frozen time {z['time']:.3f}"
              f"  CC {z['cc']:>8}  cancels {z['cancel']:>8}  sold {z['sold']:>8}")
    for k, v in checks(rows).items():
        print(f"check {k}: {v[0]}/{v[1]} identical (won and length)", v[2][:12])
    if a.json:
        json.dump({f"{k[0]}|{k[1]}": v for k, v in tb.items()}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
