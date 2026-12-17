"""Per-game order statistics from re-simulated npz (bot games on a host, or pro shards on the PC) for tools/issue_check.py.

    # host, after tools/rs_extract_sidecar.py wrote npz/<label>_<slot>.npz:
    python tools/issue_host.py extras --npz DIR --out extras.jsonl [--prefix v6_hard_]
    # PC, the pros' shards (games listed in the audit's pro_facts.jsonl):
    python tools/issue_host.py pro --facts pro_facts.jsonl --out pro_extras.jsonl

One row per player-game: order-type counts, units per order, Chinook share of moved units, rally-point distances from the own CC,
battle-plan (search and destroy) use, money gained. Same definitions for bots and pros (the bot's npz has the pros' format).
Needs only numpy plus tools/pro_push_stats.py (templates, base_of, shard_index); bot.obs_spec for the order/scalar names when importable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pro_push_stats as P  # noqa: E402

try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bot import obs_spec as S
    ORDERS, SCALAR = list(S.ORDERS), list(S.SCALAR)
except Exception:                                   # fixed layout of bot/obs_spec.py (VERSION 4)
    ORDERS = ["noop", "move", "attack_object", "attack_move", "stop", "guard_position", "scatter", "force_attack_ground", "waypoint",
              "force_attack_object", "guard_object", "queue_unit", "rally_point", "construct", "queue_upgrade", "cancel_unit", "sell",
              "cancel_construct", "repair", "enter", "evacuate", "exit", "dock", "power_at_object", "power_at_location", "power"]
    SCALAR = [None] * 19 + ["plan_bombard", "plan_hold", "plan_search"]
SC_PLAN = [SCALAR.index(n) for n in ("plan_bombard", "plan_hold", "plan_search")]
OT = {n: i for i, n in enumerate(ORDERS)}
CHINOOK = P.K[:, 3]


def extras(z, me=None):
    typ = z["type"]; fr = z["frame"].astype(np.float64) / P.FPS
    units = z["units"]; n = z["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
    tm = z["ent_tmpl"].astype(np.int64)
    dur = float(fr[-1]) if len(fr) else 0.0
    out = dict(dur=dur, rows=int(len(typ)))
    cnt = np.bincount(typ, minlength=len(ORDERS))
    out["orders"] = {ORDERS[i]: int(cnt[i]) for i in range(len(ORDERS)) if cnt[i]}
    out["n_orders"] = int(len(typ) - cnt[OT["noop"]])
    upo = {}
    for name in ("move", "attack_object", "attack_move", "enter", "guard_position"):
        rows = np.nonzero(typ == OT[name])[0]
        if len(rows):
            k = (units[rows] >= 0).sum(1)
            upo[name] = [float(k.sum()), int(len(rows))]
    out["units_per_order"] = upo                    # [unit picks, orders]
    mv = np.nonzero(typ == OT["move"])[0]
    nch = nall = 0
    for r in mv:
        u = units[r][units[r] >= 0]
        for j in u:
            if 0 <= off[r] + j < len(tm):
                nall += 1
                nch += bool(CHINOOK[min(tm[off[r] + j], len(CHINOOK) - 1)])
    out["move_picks"] = nall; out["move_picks_chinook"] = nch
    rl = np.nonzero(typ == OT["rally_point"])[0]
    if me is not None and len(rl):
        out["rally_d"] = [float(100 * np.hypot(z["x"][r] - me[0], z["y"][r] - me[1])) for r in rl]
    else:
        out["rally_d"] = []
    sc = z["scalars"]
    dt = np.clip(np.diff(np.append(fr, fr[-1])), 0, 30)
    pl = sc[:, SC_PLAN] > 0
    out["plan_search_share"] = float((dt * pl[:, 2]).sum() / max(dt.sum(), 1e-9))
    out["plan_any_share"] = float((dt * pl.any(1)).sum() / max(dt.sum(), 1e-9))
    out["plan_search_ever"] = bool(pl[:, 2].any()); out["plan_any_ever"] = bool(pl.any())
    out["plan_orders"] = int(cnt[OT["power"]]) if "power" in OT else 0
    m = sc[:, 0].astype(np.float64)
    ok = (m >= 0) & (m <= 30000)
    m = m[ok]
    out["money_gain"] = float(np.clip(np.diff(m), 0, None).sum()) if len(m) > 1 else 0.0
    return out


def cmd_extras(a):
    names = sorted(f for f in os.listdir(a.npz) if f.endswith(".npz") and f.startswith(a.prefix))
    with open(a.out, "w") as fo:
        for f in names:
            lab = f[:-4]
            lab, _, slot = lab.rpartition("_")
            z = np.load(os.path.join(a.npz, f))
            r = extras(z, P.base_of(z))
            r.update(gid=lab, slot=slot)
            fo.write(json.dumps(r) + "\n")
    print(len(names), "games", flush=True)


def cmd_pro(a):
    have = P.shard_index()
    n = 0
    with open(a.out, "w") as fo:
        for l in open(a.facts):
            f = json.loads(l)
            fn = f"{f['gid']}_{f['slot']}.npz"
            if fn not in have:
                continue
            z = np.load(os.path.join(have[fn], fn))
            r = extras(z, P.base_of(z))
            r.update(gid=f["gid"], slot=f["slot"])
            fo.write(json.dumps(r) + "\n"); n += 1
    print(n, "pro player-games", flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extras"); e.add_argument("--npz", required=True); e.add_argument("--out", required=True); e.add_argument("--prefix", default="")
    p = sub.add_parser("pro"); p.add_argument("--facts", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"extras": cmd_extras, "pro": cmd_pro}[a.cmd](a)


if __name__ == "__main__":
    main()
