"""Round-7 diagnostics (Argon's tests 2-4) on a practice checkpoint, without retraining.

    venv\\Scripts\\python -m bot.diag_rl --policy <practice ckpt> --ref <imitation ckpt> --games 8

1. Where practice moved the policy: per head, the mean log-ratio log pi(a) - log pi_ref(a) on the policy's own
   actions (a per-head KL estimate) and how often a head alone moves the ratio past PPO's 0.2 clip.
2. Games that run out the clock: at the last decision, the bot's army value, the opponent's true buildings left,
   how many enemy buildings the bot knows of (seen now or remembered), and how far its army is from them.
3. Build orders: how many the bot gave, and how many the game refused (the bridge's own counters).
"""
from __future__ import annotations

import argparse
import copy
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder, obs_spec as S, rl  # noqa: E402

E = S.ENTITY.index
HEADS = ("type", "delay", "template", "units", "target", "point")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=15)
    args = ap.parse_args(argv)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    ref, _ = rl.load(args.ref, dev)
    ref.eval()
    pol, _ = rl.load(args.ref, dev)
    ck = torch.load(args.policy, map_location=dev, weights_only=False)
    pol.load_state_dict(ck["state"])
    pol.eval()
    ac = rl.ActorCritic(pol).to(dev).eval()
    gen = torch.Generator(device=dev).manual_seed(7)
    traj, results = rl.rollout(ac, ref, "easy", args.games, args.minutes * 60, 998, gen, dev, 0.0, 0.0)

    # 1. per-head drift
    diffs = {h: [] for h in HEADS}
    lens = np.array([s["b"]["valid"].shape[1] for s in traj])
    with torch.no_grad():
        for idx in rl.token_batches(lens, 256, 12000):
            bt = rl.collate([traj[j]["b"] | {"units": traj[j]["act"]["units"]} for j in idx], dev)
            at = {k: torch.cat([traj[j]["act"][k] for j in idx]).to(dev)
                  for k in ("type", "tmpl", "target", "loc", "delay", "useq", "angle") if k in traj[idx[0]]["act"]}
            at["units"] = bt.pop("units")
            pp, pr = {}, {}
            rl.act_dist(pol, bt, at, parts=pp)
            rl.act_dist(ref, bt, at, parts=pr)
            for h in HEADS:
                diffs[h].append((pp[h] - pr[h]).float().cpu().numpy())
    d = {h: np.concatenate(v) for h, v in diffs.items()}
    total = sum(d.values())
    print(f"1. DRIFT FROM IMITATION over {len(total)} decisions: mean log-ratio {total.mean():+.3f}, "
          f"|log-ratio| > 0.2 in {np.mean(np.abs(total) > 0.2):.0%}")
    var_total = total.var()
    for h in HEADS:
        x = d[h]
        print(f"   {h:9s} mean {x.mean():+.4f}  share of variance {x.var() / max(var_total, 1e-12):6.1%}  "
              f"|x| > 0.2 alone in {np.mean(np.abs(x) > 0.2):5.1%}")
    nunits = np.array([float(s["b"]["umask"].sum()) for s in traj])
    print(f"   rows that could take orders per decision: median {np.median(nunits):.0f}, p90 {np.percentile(nunits, 90):.0f}")

    # 2. timeouts
    games, cur = [], []
    for s in traj:
        cur.append(s)
        if s["last"]:
            games.append(cur)
            cur = []
    print(f"\n2. GAMES: {sum(r > 0 for r, _ in results)} won, {sum(r < 0 for r, _ in results)} lost, "
          f"{sum(r == 0 for r, _ in results)} ran out the clock")
    for (r, info), g in zip(results, games):
        if r != 0:
            continue
        ent = g[-1]["b"]["ent"][0].numpy()
        own = ent[:, E("relation")] == 0
        army = own & (ent[:, E("structure")] == 0) & (ent[:, E("worker")] == 0)
        foe_known = (ent[:, E("relation")] == 2) & (ent[:, E("structure")] == 1)
        foe_left = (info["foe"].get("samples") or [[0, 0]])[-1][1]
        dist = float("nan")
        if army.any() and foe_known.any():
            a = ent[army][:, [E("x"), E("y")]].mean(0)
            dist = float(np.sqrt(((ent[foe_known][:, [E("x"), E("y")]] - a) ** 2).sum(1)).min())
        print(f"   army value ${ent[army, E('cost')].sum() * 1000:,.0f} ({int(army.sum())} units); enemy buildings left "
              f"{foe_left}, known to the bot {int(foe_known.sum())}; army centre to nearest known enemy building "
              f"{dist:.2f} of the map width")

    # 3. build orders
    cons = sum(1 for s in traj if int(s["act"]["type"][0]) == S.ORDERS.index("construct"))
    refused = {}
    log = os.path.join(ladder.TRAINER, "UserData", "WarRoom", "bridge.log")
    lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
    for ln in lines[-400:]:
        m = re.match(r"env rl98_\d+ frame \d+: (.*)", ln)
        if m:
            for kv in re.findall(r"([a-z' ]+)=(\d+)", m.group(1)):
                refused[kv[0].strip()] = refused.get(kv[0].strip(), 0) + int(kv[1])
    print(f"\n3. BUILD ORDERS: {cons} construct orders over {len(games)} games; bridge results over these games: {refused}")


if __name__ == "__main__":
    sys.exit(main())
