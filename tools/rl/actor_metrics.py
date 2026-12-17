"""The RL actors' games (bot/rl_actor.py records, every host's <remote run>/actors.jsonl), by the weights version they started with:
results, the adjudication audit, the plan pseudo-rewards' raw returns and the behaviour the user asked to watch.

    python tools/rl/actor_metrics.py --run rlz0 [--hosts hostc,hostd,hosta,hostb] [--edges 0,1,100,200] [--out FILE]

Behaviour (measurement only: the rewards never name a thing; tools/rl/pseudo_offline.py measures the same on game files):
  capture        the Capture Building upgrade made in the game (and by 2 / 5 min)
  tow            the TOW Missile upgrade made, in games that lasted 8 min or more (and by 16 min)
  sc             a Strategy Center built
  first_barracks the first of Missile Defender / Ranger (or Pathfinder) / the capture upgrade made (a general's copy counts as vanilla)
  guard_per_10m  guard_position orders sent per 10 game minutes
Adjudication audit (games played to the end, adj_audit): a call the rule would have made (adj_would) in a game the bot then won is a
false call; the RL reward of a loss call and of a stalemate call is -1, the same as a loss or a time-out.
Shares carry Wilson 95% intervals. What was made is known only in games with a plan (a PlanTrack; the 10% plan-off games have none),
so the made-thing shares are over those; guard per 10 min is over every game.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from bot import imitate as I  # noqa: E402
from bot import plan_reward as PR  # noqa: E402

RL_HOME = "/scratch/user/rl"
HOSTS = "hostc,hostd,hosta,hostb"


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 3), round(max(0.0, c - h), 3), round(min(1.0, c + h), 3), n]


def fetch(run: str, hosts: list) -> list:
    rows = []
    for h in hosts:
        cmd = ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", f"user@{h}.example.org", f"cat {RL_HOME}/{run}/actors.jsonl 2>/dev/null"]
        out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120).stdout
        for ln in out.splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            r.setdefault("host", h)
            rows.append(r)
    return rows


def vocab():
    T = [t[0] for t in I._vocab_json("templates.json")]
    U = [u[0] for u in I._vocab_json("upgrades.json")]
    van = lambda i: re.sub(r"^(Lazr|SupW|AirF)_", "", T[i]) if 0 <= i < len(T) else ""
    return T, U, van


def game_row(r: dict, U, van) -> dict:
    cap, tow = U.index("Upgrade_InfantryCaptureBuilding"), U.index("Upgrade_AmericaTOWMissile")
    first = {(int(k), int(i)): t for k, i, t in (r.get("made_first") or [])}
    seq = [tuple(x) for x in (r.get("made_seq") or [])]
    fb = next((("cap" if k == 2 else "md" if van(i) == "AmericaInfantryMissileDefender" else "ranger")
               for k, i in seq if (k == 2 and i == cap) or (k == 1 and van(i) in ("AmericaInfantryMissileDefender", "AmericaInfantryRanger",
                                                                                "AmericaInfantryPathfinder"))), None)
    L = float(r.get("length_s") or 0.0)
    types = r.get("types") or {}
    w = np.asarray(PR.W_PG)
    raw = np.asarray(r.get("pseudo_raw") or [0.0] * PR.N_STREAMS, np.float64)
    return {"won": r.get("won"), "len": L, "adj": r.get("adjudicated"), "audit": bool(r.get("adj_audit")), "would": r.get("adj_would"),
            "cap_t": first.get((2, cap)), "tow_t": first.get((2, tow)),
            "sc": any(k == 1 and van(i) == "AmericaStrategyCenter" for (k, i) in first),
            "fb": fb, "guard": float(types.get("guard_position", 0)), "raw": raw, "wsum": float(w @ raw),
            "on": np.asarray(r.get("pseudo_on") or [0] * PR.N_STREAMS, bool), "plan": r.get("made_first") is not None,
            "v0": int(r.get("v0") or 0)}


def summarise(rows: list) -> dict:
    n = len(rows)
    if not n:
        return {"games": 0}
    won = sum(1 for g in rows if g["won"] is True)
    lost = sum(1 for g in rows if g["won"] is False)
    other = n - won - lost
    adj = [g for g in rows if g["adj"]]
    aud = [g for g in rows if g["audit"]]
    aud_called = [g for g in aud if g["would"]]
    false_calls = [g for g in aud_called if g["won"] is True]
    plan = [g for g in rows if g["plan"]]          # the games with a plan (and so a PlanTrack): what was made is known only there
    nb = len(plan)
    long8 = [g for g in plan if g["len"] >= 480]
    long16 = [g for g in plan if g["len"] >= 960]
    fb = [g["fb"] for g in plan if g["fb"]]
    gpm = [g["guard"] / (g["len"] / 600.0) for g in rows if g["len"] > 60]
    out = {"games": n, "won_lost_other": [won, lost, other], "win_rate": wilson(won, n),
           "length_min_mean": round(float(np.mean([g["len"] for g in rows])) / 60.0, 2),
           "adjudicated": {"n": len(adj), "kinds": {k: sum(1 for g in adj if g["adj"] == k) for k in sorted({str(g["adj"]) for g in adj})}},
           "audit": {"games": len(aud), "called": len(aud_called), "false_calls": len(false_calls),
                     "false_call_rate": wilson(len(false_calls), len(aud_called))},
           "behaviour": {"games_with_plan": nb,
                         "capture": wilson(sum(1 for g in plan if g["cap_t"] is not None), nb),
                         "capture_by_2min": wilson(sum(1 for g in plan if g["cap_t"] is not None and g["cap_t"] <= 120), nb),
                         "capture_by_5min": wilson(sum(1 for g in plan if g["cap_t"] is not None and g["cap_t"] <= 300), nb),
                         "tow_games_8min+": wilson(sum(1 for g in long8 if g["tow_t"] is not None), len(long8)),
                         "tow_by_16min_games_16min+": wilson(sum(1 for g in long16 if g["tow_t"] is not None and g["tow_t"] <= 960), len(long16)),
                         "sc": wilson(sum(1 for g in plan if g["sc"]), nb),
                         "first_barracks": {k: wilson(fb.count(k), len(fb)) for k in ("md", "ranger", "cap")},
                         "guard_per_10m": round(float(np.mean(gpm)), 2) if gpm else None},
           "pseudo": {"plan_games": len(plan),
                      "on_share": np.round(np.mean([g["on"] for g in rows], 0), 3).tolist(),
                      "raw_mean": np.round(np.mean([g["raw"] for g in plan], 0), 4).tolist() if plan else None,
                      "weighted_mean_min_max": [round(float(np.mean([g["wsum"] for g in plan])), 4), round(min(g["wsum"] for g in plan), 4),
                                                round(max(g["wsum"] for g in plan), 4)] if plan else None,
                      "weighted_won_lost": [round(float(np.mean([g["wsum"] for g in plan if g["won"] is True])), 4) if any(g["won"] is True for g in plan) else None,
                                            round(float(np.mean([g["wsum"] for g in plan if g["won"] is not True])), 4) if any(g["won"] is not True for g in plan) else None]}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hosts", default=HOSTS)
    ap.add_argument("--edges", default="", help="version buckets by the weights a game started with (v0): edges, e.g. 0,1,200,400")
    ap.add_argument("--g-min", type=int, default=0, help="only games numbered at least this (a run's later actor job)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    recs = [r for r in fetch(a.run, a.hosts.split(",")) if "won" in r and not r.get("error") and int(r.get("g") or 0) >= a.g_min]
    _, U, van = vocab()
    rows = [game_row(r, U, van) for r in recs]
    out = {"run": a.run, "records": len(recs), "all": summarise(rows)}
    if a.edges:
        e = [int(x) for x in a.edges.split(",")] + [10 ** 9]
        out["by_v0"] = {f"v{e[i]}-{e[i + 1] - 1}": summarise([g for g in rows if e[i] <= g["v0"] < e[i + 1]]) for i in range(len(e) - 1)}
    js = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(js)
    print(js)
    return 0


if __name__ == "__main__":
    sys.exit(main())
