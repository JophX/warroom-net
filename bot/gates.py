"""Pre-flight gates (standing rule, 28 Oct): nothing trains for hours until these pass and their output is shown.

    python -m bot.gates decisions [--game GID --slot S --start N]   # gate 3: 30 consecutive decisions in plain text

Gate 1 (reachability) and gate 2 (action round trip) run the replay in the engine (bot/gate_engine.py);
gate 4 (overfit one replay, play it live to 3:00) is bot/gate_overfit.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S  # noqa: E402
from bot.imitate import buildable_kind  # noqa: E402

E = S.ENTITY.index
DATA = r"D:\WarRoomEngine\bot\data\all_maps_3600s"
NAMES = None


def name(t: float) -> str:
    global NAMES
    if NAMES is None:
        with open(r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json", encoding="utf-8") as f:
            NAMES = [r[0] for r in json.load(f)]
    t = int(t)
    return NAMES[t] if 0 <= t < len(NAMES) else "?"


def short(n: str) -> str:
    for p in ("AirF_", "SupW_", "Lazr_", "Tank_", "Infa_", "Nuke_", "Chem_", "Demo_", "Slth_"):
        n = n.replace(p, "")
    for f in ("America", "China", "GLA"):
        if n.startswith(f) and len(n) > len(f):
            n = n[len(f):]
    return n


def decisions(args):
    files = sorted(glob.glob(os.path.join(DATA, "*.npz")))
    if args.game:
        f = os.path.join(DATA, f"{args.game}_{args.slot}.npz")
    else:   # a top USA player's game on Vendetta, if one is extracted yet
        idx = json.load(open(r"D:\WarRoomEngine\wrdata\builds\index.json", encoding="utf-8"))["games"]
        cands = [p for p in files if idx.get(os.path.basename(p).split("_")[0], {}).get("map") == "[RANK] Vendetta ZH v1"]
        f = next((p for p in cands if int(np.load(p)["scalars"][0][S.SCALAR.index("faction")]) == 2), cands[0] if cands else files[0])
    d = np.load(f)
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    bk = buildable_kind(d["buildable_by"], d["ent"].astype(np.float32), d["ent_n"])
    print(f"GATE 3 - {os.path.basename(f)}: {len(d['type'])} decisions; showing {args.start}..{args.start + 29}")
    print("Each block: what the bot's observation holds at that moment, then the human's order as the bot encodes it.\n")
    for i in range(args.start, min(args.start + 30, len(d["type"]))):
        e = d["ent"][off[i]:off[i + 1]].astype(np.float32)
        ids = d["ids"][off[i]:off[i + 1]]
        rel = e[:, E("relation")]
        own = Counter(short(name(t)) for t in e[rel == 0, E("template")])
        foe_now = Counter(short(name(t)) for t in e[(rel == 2) & (e[:, E("ghost")] == 0), E("template")])
        foe_mem = int(((rel == 2) & (e[:, E("ghost")] > 0)).sum())
        neu = e[rel == 3]
        sup = [r for r in neu if "Supply" in name(r[E("template")])]
        sup_known = sum(1 for r in sup if r[E("supply")] >= 0)
        sup_money = sum(r[E("supply")] for r in sup if r[E("supply")] > 0) * 1000
        other_neu = Counter(short(name(r[E("template")])) for r in neu if "Supply" not in name(r[E("template")]))
        t = d["frame"][i] / 60
        sc = d["scalars"][i]
        print(f"[{i}] {int(t) // 60}:{int(t) % 60:02d}  money ${sc[0]:,.0f}  power {sc[2]:.0f}/{sc[3]:.0f}")
        print(f"     own ({int((rel == 0).sum())}): " + ", ".join(f"{v} {k}" for k, v in own.most_common(8)))
        print(f"     enemy in view: {dict(foe_now.most_common(5)) or 'none'}; remembered under fog: {foe_mem}")
        print(f"     supply sources: {len(sup)} ({sup_known} with amount visible, ${sup_money:,.0f} in them); "
              f"other neutral: {dict(other_neu.most_common(4)) or 'none'}")
        typ = S.ORDERS[d["type"][i]]
        units = [u for u in d["units"][i] if u >= 0]
        who = Counter(short(name(e[u, E("template")])) for u in units if u < len(e))
        line = f"     ORDER {typ}"
        if d["tmpl"][i] >= 0 and typ in ("construct", "queue_unit"):
            line += f" {short(name(d['tmpl'][i]))}"
            kinds = bk[i][bk[i] > 0]
            line += f" (build list: {int((kinds == 1).sum())} buildings, {int((kinds == 2).sum())} units/upgrades)"
        if typ == "construct":
            line += f" angle {math.degrees(float(d['angle'][i])):.0f} deg"
        if units:
            line += "  units: " + ", ".join(f"{v} {k}" if v > 1 else k for k, v in who.items())
        if d["target"][i] >= 0 and d["target"][i] < len(e):
            r = e[d["target"][i]]
            line += f"  target: {short(name(r[E('template')]))} ({['own', 'ally', 'enemy', 'neutral'][int(r[E('relation')])]})"
        if d["x"][i] >= 0:
            line += f"  at ({d['x'][i]:.3f}, {d['y'][i]:.3f})"
        line += f"  next decision in {d['delay'][i]} frames"
        print(line + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.gates")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g3 = sub.add_parser("decisions")
    g3.add_argument("--game", default="")
    g3.add_argument("--slot", type=int, default=0)
    g3.add_argument("--start", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "decisions":
        decisions(args)


if __name__ == "__main__":
    sys.exit(main())
