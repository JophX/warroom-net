"""Offline proof of the plan pseudo-rewards (bot/plan_reward.py) before any game: their values on pro, v7 and it10 trajectories,
NaN checks, and the scale of their advantages against the win-loss reward.

    python tools/rl/pseudo_offline.py [--out C:\\WarRoomBot\\rl\\pseudo_offline]

Trajectory sets (extracted npz files: one player's decisions, imitate.plan_v7 reads them):
  pro_own       the 63 held-out pro files (base_audit/pro_val_paths.txt), each scored against its OWN plan (hindsight z, as training
                shows it): every potential must end at its maximum, 0
  pro_borrowed  the vanilla-USA pro files among them against each of the bot's 20 plans (the plans pick_plan can hand the bot): a
                pro following another pro's plan (a Laser / Superweapon / Air Force general builds other templates, so is left out)
  v7            the bot's rb_v7ab139_hard_a6 games re-simulated (base_audit/bot/a6/all, one per seed), against the plan each game
                played (refusal_count's pick: pick_plan(rng = default_rng(g)), checked against the game's res row)
  it10a         rb_it10a_hard_a6diag games re-simulated by issue_check (base_audit/bot/it10a_rl), same plan rule
Advantage scale (per decision): the pseudo streams' weighted returns-to-go against the win-loss return-to-go (+1 / -1, a time-out
-1), (a) with V = 0, the critics' start, and (b) against a time-binned mean return (a stand-in for a trained critic).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from bot import imitate as I  # noqa: E402
from bot import plan_reward as PR  # noqa: E402

BA = r"C:\WarRoomBot\base_audit"
MAP_NAME = "!1v1 cxn 3 oils"


def bot_plans():
    z = np.load(I.PLANS_V7)
    ok = (z["map"] == MAP_NAME) & (z["side"] == "USA") & (z["won"] == 1) & (z["general"] == "USA") & (z["opp"] == "USA") & (z["clean"] == 1)
    return [(str(z["gid"][i]), str(z["name"][i]), z["bo"][i], z["cum"][i]) for i in np.nonzero(ok)[0]]


def game_plan(g: int):
    p = I.pick_plan(MAP_NAME, "USA", "USA", rng=np.random.default_rng(g), general="USA", path=I.PLANS_V7)
    return p


def seed_of(path: str) -> int:
    m = re.search(r"_(\d+)_1\.npz$", os.path.basename(path))
    return int(m.group(1))


def returns_to_go(r: np.ndarray) -> np.ndarray:
    """(n, k) per-decision rewards -> (n, k) sum of this and later rewards (gamma 1: the learner's 0.999 per 20 s is ~1 in a game)."""
    return np.flip(np.cumsum(np.flip(r, 0), 0), 0)


def summarise(vals: list) -> dict:
    a = np.asarray(vals, np.float64)
    if not a.size:
        return {}
    return {"n": int(a.shape[0]), "mean": np.round(a.mean(0), 4).tolist(), "median": np.round(np.median(a, 0), 4).tolist(),
            "p5": np.round(np.percentile(a, 5, axis=0), 4).tolist(), "p95": np.round(np.percentile(a, 95, axis=0), 4).tolist(),
            "min": np.round(a.min(0), 4).tolist(), "max": np.round(a.max(0), 4).tolist()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\WarRoomBot\rl\pseudo_offline")
    ap.add_argument("--max-bot", type=int, default=0, help="at most this many bot games per set (0 = all)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from bot import jobs
    nt, nu = I.vocab_sizes()
    plans = bot_plans()
    targets = [PR.Target(bo, cum, nt, nu) for _, _, bo, cum in plans]
    T = [t[0] for t in I._vocab_json("templates.json")]
    U = [u[0] for u in I._vocab_json("upgrades.json")]
    # measurement only (the rewards never name a thing): the user's three items and the first Barracks choice
    cap, tow, sc = (2, U.index("Upgrade_InfantryCaptureBuilding")), (2, U.index("Upgrade_AmericaTOWMissile")), (1, T.index("AmericaStrategyCenter"))
    sets = {"pro_own": [], "pro_borrowed": [], "v7": [], "it10a": []}
    pro_files = [ln.strip() for ln in open(os.path.join(BA, "pro_val_paths.txt")) if ln.strip()]
    v7_files = sorted(glob.glob(os.path.join(BA, "bot", "a6", "all", "*.npz")))
    it_files = sorted(glob.glob(os.path.join(BA, "bot", "it10a_rl", "*", "*.npz")))
    if a.max_bot:
        v7_files, it_files = v7_files[:a.max_bot], it_files[:a.max_bot]
    res = {}
    for ln in open(os.path.join(BA, "bot", "a6", "all", "res.jsonl")):
        r = json.loads(ln)
        res[int(r["game"])] = r
    it_res = {}
    for m in glob.glob(os.path.join(BA, "bot", "it10a_rl", "*", "manifest.json")):
        for k, v in json.load(open(m)).items():
            it_res[int(k.rsplit("_", 1)[1])] = v["res"]
    total = len(pro_files) + len(v7_files) + len(it_files)
    done, t0, plan_checked, plan_bad, nan = 0, time.time(), 0, 0, 0
    adv = {k: {"pseudo_rtg": [], "win_rtg": [], "t": []} for k in sets}
    behav = {k: [] for k in sets}

    def outcome(won) -> float:
        return 1.0 if won is True or won == 1 else -1.0         # a loss and a time-out (no winner) are both -1

    def record(kind, d, tg, won, plan_id):
        nonlocal nan
        out = PR.file_returns(d, tg)
        if not np.all(np.isfinite(out["r"])):
            nan += 1
        on = tg.has().astype(float)
        sets[kind].append({"ret": (out["ret"] * on).tolist(), "ret_raw": (out["ret_raw"] * on).tolist(), "phi_end": out["phi_end"].tolist(),
                           "won": outcome(won), "plan": plan_id, "len_s": float(d["frame"][-1]) / 60.0, "sizes": tg.sizes()})
        rtg = returns_to_go(out["r"] * on)
        adv[kind]["pseudo_rtg"].append(rtg)
        adv[kind]["win_rtg"].append(np.full(len(rtg), outcome(won)))
        adv[kind]["t"].append(d["frame"].astype(np.float64) / 60.0)
        fm = out["track"].first_made()
        seq = out["track"].seq
        van = lambda i: re.sub(r"^(Lazr|SupW|AirF)_", "", T[i])      # a general's copy of a template counts as the vanilla one
        fb = next((("cap" if k == 2 else "md" if van(i) == "AmericaInfantryMissileDefender" else "ranger")
                   for k, i in seq if (k == 2 and i == cap[1]) or (k == 1 and van(i) in ("AmericaInfantryMissileDefender", "AmericaInfantryRanger",
                                                                                        "AmericaInfantryPathfinder"))), None)
        sc_any = min((t for (k, i), t in fm.items() if k == 1 and van(i) == "AmericaStrategyCenter"), default=None)
        behav[kind].append({"cap": fm.get(cap), "tow": fm.get(tow), "sc": sc_any, "first_barracks": fb, "len_s": float(d["frame"][-1]) / 60.0,
                            "plan_tow": bool(tow[1] in tg.upgs), "plan_sc": bool(sc[1] in tg.units)})

    for f in pro_files:
        d = np.load(f)
        pv = I.plan_v7(d, nt, nu)
        record("pro_own", d, PR.Target(pv["bo"], pv["cum"], nt, nu), int(d["won"]), "own")
        tr0, _ = PR.file_track(d)
        vanilla = not any(re.match(r"^(Lazr|SupW|AirF)_", T[i]) for k, i in tr0.seq if k == 1)
        for (gid, name, _, _), tg in zip(plans, targets):
            if not vanilla:          # the bot's plans are vanilla USA: a Laser / Superweapon / Air Force pro builds other templates
                break
            out = PR.file_returns(d, tg)
            on = tg.has().astype(float)
            sets["pro_borrowed"].append({"ret": (out["ret"] * on).tolist(), "ret_raw": (out["ret_raw"] * on).tolist(),
                                         "phi_end": out["phi_end"].tolist(), "won": outcome(int(d["won"])), "plan": gid})
            if not np.all(np.isfinite(out["r"])):
                nan += 1
        done += 1
        if done % 10 == 0:
            jobs.update("pseudo_offline", "pseudo-rewards offline (pro, v7, it10a)", done, total, "files")
    for kind, files, rows in (("v7", v7_files, res), ("it10a", it_files, it_res)):
        for f in files:
            g = seed_of(f)
            d = np.load(f)
            p = game_plan(g)
            if kind == "v7" and g in rows and rows[g].get("plan"):
                plan_checked += 1
                plan_bad += int([p["gid"], p["name"]] != list(rows[g]["plan"]))
            tg = PR.Target(p["bo"], p["cum"], nt, nu)
            won = (rows.get(g) or {}).get("won")
            record(kind, d, tg, won, p["gid"])
            done += 1
            if done % 10 == 0:
                jobs.update("pseudo_offline", "pseudo-rewards offline (pro, v7, it10a)", done, total, "files")
    jobs.finish("pseudo_offline")

    # ---- advantage scale
    w = np.asarray(PR.W_PG)
    scale = {}
    for kind in ("pro_own", "v7", "it10a"):
        P = np.concatenate(adv[kind]["pseudo_rtg"]) if adv[kind]["pseudo_rtg"] else np.zeros((0, 3))
        W = np.concatenate(adv[kind]["win_rtg"]) if adv[kind]["win_rtg"] else np.zeros(0)
        Tt = np.concatenate(adv[kind]["t"]) if adv[kind]["t"] else np.zeros(0)
        if not len(W):
            continue
        bins = np.minimum((Tt // 60).astype(int), 40)
        base_p, base_w = np.zeros_like(P), np.zeros_like(W)
        for b in np.unique(bins):
            m = bins == b
            base_p[m], base_w[m] = P[m].mean(0), W[m].mean()
        wp = P * w               # every stream as if active (a game has each with p 0.25)
        scale[kind] = {"decisions": int(len(W)),
                       "v0_rms": {"win": round(float(np.sqrt((W ** 2).mean())), 4),
                                  **{s: round(float(np.sqrt((wp[:, i] ** 2).mean())), 4) for i, s in enumerate(PR.STREAMS)},
                                  "pseudo_sum_all_active": round(float(np.sqrt((wp.sum(1) ** 2).mean())), 4)},
                       "binned_baseline_rms": {"win": round(float(np.sqrt(((W - base_w) ** 2).mean())), 4),
                                               **{s: round(float(np.sqrt(((wp[:, i] - base_p[:, i] * w[i]) ** 2).mean())), 4) for i, s in enumerate(PR.STREAMS)}}}
    # ---- behaviour summary
    def bsum(rows):
        n = len(rows)
        if not n:
            return {}
        cap_any = np.mean([r["cap"] is not None for r in rows])
        cap_2 = np.mean([r["cap"] is not None and r["cap"] <= 120 for r in rows])
        tow_alive8 = [r for r in rows if r["len_s"] >= 480]
        fb = [r["first_barracks"] for r in rows if r["first_barracks"]]
        return {"games": n, "capture_share": round(float(cap_any), 3), "capture_by_2min": round(float(cap_2), 3),
                "tow_share_games_8min+": round(float(np.mean([r["tow"] is not None for r in tow_alive8])), 3) if tow_alive8 else None,
                "tow_share_when_plan_has_it": round(float(np.mean([r["tow"] is not None for r in tow_alive8 if r["plan_tow"]])), 3) if any(r["plan_tow"] for r in tow_alive8) else None,
                "sc_share": round(float(np.mean([r["sc"] is not None for r in rows])), 3),
                "first_barracks": {k: round(fb.count(k) / max(1, len(fb)), 3) for k in ("md", "ranger", "cap")}}
    out = {"plans": len(plans), "plan_sizes_mean": np.round(np.mean([t.sizes() for t in targets], 0), 2).tolist(),
           "weights": list(PR.W_PG), "p_active": PR.P_ACTIVE, "decay_edges_s": list(PR.DECAY_EDGES_S),
           "plan_check": {"checked": plan_checked, "mismatched": plan_bad}, "nan_files": nan, "seconds": round(time.time() - t0, 1),
           "returns": {k: {"decayed": summarise([r["ret"] for r in v]), "undecayed": summarise([r["ret_raw"] for r in v]),
                           "weighted_all_active": summarise([float(np.dot(w, r["ret"])) for r in v]),
                           "phi_end": summarise([r["phi_end"] for r in v]),
                           "by_outcome": {o: summarise([r["ret"] for r in v if r["won"] == (1.0 if o == "won" else -1.0)]) for o in ("won", "lost")}}
                       for k, v in sets.items()},
           "advantage_scale": scale, "behaviour": {k: bsum(v) for k, v in behav.items()}}
    with open(os.path.join(a.out, "pseudo_offline.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("plans", "plan_sizes_mean", "weights", "plan_check", "nan_files", "seconds")}))
    for k, v in out["returns"].items():
        print(k, "decayed mean", v["decayed"].get("mean"), "median", v["decayed"].get("median"), "min", v["decayed"].get("min"),
              "max", v["decayed"].get("max"), "| undecayed mean", v["undecayed"].get("mean"), "| weighted sum mean/min/max",
              v["weighted_all_active"].get("mean"), v["weighted_all_active"].get("min"), v["weighted_all_active"].get("max"))
        for o in ("won", "lost"):
            bo = v["by_outcome"][o]
            if bo:
                print(f"   {o}: n {bo['n']} mean {bo['mean']}")
    print(json.dumps(out["advantage_scale"], indent=1))
    print(json.dumps(out["behaviour"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
