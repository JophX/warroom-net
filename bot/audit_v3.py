"""The audit before anyone watches the bot (29 Oct): full games against the stock AI, measured against what top players
do on the same map with the same side.

    python -m bot.audit_v3 --model C:\\WarRoomBot\\models\\v3\\best.pt --games 4 --levels easy,medium

Each game: the bot (USA, Vendetta) with a top player's plan (pick_plan) against Easy/Medium GLA, China or USA, run
fast in lockstep. Reported per game and against the pros (top-player USA games on Vendetta, from the training data):
- when its first Power Plant, Supply Center, Barracks, War Factory, Airfield went up (orders given);
- Dozers ordered in the first 30 s (pros: almost always one);
- whether and when it sold its Command Center, and whether a Supply Center was already ordered then (the pros' CC
  sell comes after their Supply Center);
- production buildings sold (waste), win/loss, units lost and destroyed.
Fails (exit 1) when a game breaks a line the pros never cross: more than 3 Dozers in 30 s, a CC sold in the first 10 s,
a War Factory or Barracks sold in the first 5 minutes. (Not a line: a CC sold before any Supply Center. 43% of the
pros' CC sells come first, measured 29 Oct.)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, ladder, obs_spec as S  # noqa: E402
from bot import imitate as I  # noqa: E402
from bot.extract import wpath  # noqa: E402  (Wine: the trainer writes to Z: paths)

OUT = os.environ.get("WARROOM_AUDIT", r"C:\WarRoomBot\audit")
MAP = "[RANK] Vendetta ZH v1"
FIRSTS = ("PowerPlant", "SupplyCenter", "Barracks", "WarFactory", "Airfield")
SIDES = ["FactionGLA", "FactionChina", "FactionAmerica"]
E = S.ENTITY.index


def kind_of(name: str) -> str | None:
    for k in FIRSTS + ("CommandCenter",):
        if name.endswith(k) or ("_America" + k) in name or name == "America" + k:
            return k
    return None


def game_facts(events: list[tuple[float, str, str]]) -> dict:
    """events: (seconds, order type, template or sold building name) -> the audit's numbers for one player-game."""
    f = {"first": {}, "dozers30": 0, "cc_sold": None, "sc_before_cc_sell": None, "factories_sold_5m": 0}
    for t, typ, name in events:
        k = kind_of(name) if name else None
        if typ == "construct" and k in FIRSTS and k not in f["first"]:
            f["first"][k] = t
        if typ == "queue_unit" and "Dozer" in name and t <= 30:
            f["dozers30"] += 1
        if typ == "sell" and k == "CommandCenter" and f["cc_sold"] is None:
            f["cc_sold"] = t
            f["sc_before_cc_sell"] = "SupplyCenter" in f["first"]
        if typ == "sell" and k in ("WarFactory", "Barracks") and t <= 300:
            f["factories_sold_5m"] += 1
    return f


def pro_baseline(data: str) -> dict:
    """The same numbers for top players' USA games on Vendetta (cached beside the data)."""
    cache = os.path.join(data, "_audit_pros.json")
    if os.path.isfile(cache):
        return json.load(open(cache))
    names = [n[0] for n in B.templates()]
    rows = []
    for f in sorted(glob.glob(os.path.join(data, "*.npz"))):
        gid = os.path.basename(f).split("_")[0]
        if I.game_index().get(gid, {}).get("map") != MAP:
            continue
        d = np.load(f)
        if int(d["top"]) != 1 or str(d["side"]) != "USA":
            continue
        off = np.concatenate([[0], np.cumsum(d["ent_n"])])
        tm_col = d["ent_tmpl"] if "ent_tmpl" in d.files else np.rint(d["ent"][:, E("template")].astype(np.float32)).astype(int)
        ev = []
        for r in range(len(d["type"])):
            typ = S.ORDERS[int(d["type"][r])]
            name = ""
            if typ in ("construct", "queue_unit") and d["tmpl"][r] >= 0:
                name = names[int(d["tmpl"][r])]
            elif typ == "sell":
                u = [x for x in d["units"][r] if x >= 0]
                if u:
                    name = names[int(tm_col[off[r] + u[0]])]
            ev.append((d["frame"][r] / 60.0, typ, name))
        rows.append(game_facts(ev))
    out = {"games": len(rows)}
    for k in FIRSTS:
        v = [r["first"][k] for r in rows if k in r["first"]]
        out[f"first_{k}"] = {"median": float(np.median(v)) if v else None, "share": len(v) / max(1, len(rows))}
    d30 = np.array([r["dozers30"] for r in rows])
    out["dozers30"] = {"share_1": float((d30 == 1).mean()), "share_over3": float((d30 > 3).mean()), "max": int(d30.max())}
    sold = [r for r in rows if r["cc_sold"] is not None]
    out["cc_sell"] = {"share": len(sold) / max(1, len(rows)), "median": float(np.median([r["cc_sold"] for r in sold])) if sold else None,
                      "sc_before": float(np.mean([r["sc_before_cc_sell"] for r in sold])) if sold else None}
    out["factories_sold_5m"] = float(np.mean([r["factories_sold_5m"] > 0 for r in rows]))
    json.dump(out, open(cache, "w"), indent=1)
    return out


def play(model: str, level: str, side: str, k: int, out: str, minutes: float, temperature: float, min_p: float,
         tcp: int = 0, exe: str = "WarRoomTrainer.exe", device: str | None = None) -> dict:
    tag = f"aud{k}"
    sess = os.path.join(out, f"{tag}.session.json")
    drill = {"title": "audit", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "max_s": minutes * 60, "seed": 4000 + k, "you_slot": 0, "holograms": False, "steps": [], "session": wpath(sess),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": k % 2, "color": 2}],
             "ais": [{"slot": 2, "level": level, "faction": side, "start": 1 - k % 2, "color": 1}]}
    dp = os.path.join(out, f"{tag}.drill.json")
    json.dump(drill, open(dp, "w"), indent=1)
    rng = np.random.default_rng(k)
    plan = I.pick_plan(MAP, "USA", side[7:].replace("America", "USA"), rng=rng, general="USA",
                       path=I.play_library(model))   # vanilla USA; (v7) a v7 model: plans_v7.npz
    pol = I.Policy(model, device=device, seed=k, temperature=temperature, min_p=min_p, map_name=MAP, plan=plan)
    # (29 Oct) tcp: the game talks to us over a socket (hosta: the trainer under Wine, this bot as Linux Python)
    env = B.TcpEnv(tcp + k) if tcp else None
    from bot.extract import WINE
    cmd = [os.path.join(ladder.TRAINER, exe), "-wrdrill", wpath(dp), "-nologo", "-win", "-xres", "800", "-yres", "600",
           "-wrhidden", "-noaudio", "-wrfast", "-wrgym", tag]
    if WINE:
        cmd = ["nice", "-n", "19", "wine", exe] + cmd[1:]
    proc = subprocess.Popen(cmd, cwd=ladder.TRAINER, env={**os.environ, **I.obs_env(model),
                                                          **({"WARROOM_BRIDGE_TCP": str(tcp + k)} if tcp else {})},
                            **({} if WINE else {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}))
    env = env or B.Env(tag)
    names = [n[0] for n in B.templates()]
    events, log = [], []
    while True:
        obs = env.observe(timeout_s=600, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        orders = pol.act(obs)
        env.act(orders)
        o = orders[0]
        t = obs.header["frame"] / 60.0
        name = ""
        if o.type in ("construct", "queue_unit") and o.tmpl >= 0:
            name = names[o.tmpl]
        elif o.type == "sell" and o.units and o.units[0] < len(obs.entities):
            name = names[int(obs.entities[o.units[0], E("template")])]
        events.append((t, o.type, name))
        log.append(f"{int(t) // 60:2d}:{int(t) % 60:02d} ${obs.scalars[0]:6.0f} {o.type} {name}")
    proc.wait(timeout=120)
    open(os.path.join(out, f"{tag}.decisions.txt"), "w").write("\n".join(log))
    r = ladder.result(sess) or {}
    sides = r.get("sides", [])
    bot = next((i for i, s in enumerate(sides) if s.get("name") == "WarRoom Bot"), None)
    b = sides[bot] if bot is not None else {}
    return {"level": level, "side": side[7:], "plan": f"{plan['name']} {plan['gid']}" if plan else None,
            "won": None if r.get("winner") is None else (r["winner"] == bot), "length_s": r.get("length_s"),
            "units_lost": b.get("units_lost"), "units_destroyed": b.get("units_destroyed"),
            "buildings_lost": b.get("buildings_lost"), "decisions": len(events), **game_facts(events)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.audit_v3")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=r"C:\WarRoomBot\data\all_maps_v3")
    ap.add_argument("--games", type=int, default=4, help="per level")
    ap.add_argument("--levels", default="easy,medium")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--device", default=None, help="cpu to avoid competing with a GPU training run")
    ap.add_argument("--tcp", type=int, default=0, help="talk to the game over TCP from this port (hosta, Wine)")
    ap.add_argument("--exe", default="WarRoomTrainer.exe")
    a = ap.parse_args(argv)
    if ladder.user_playing():
        print("GeneralsOnline is running: close it first.")
        return 1
    out = os.path.join(OUT, time.strftime("audit_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    pros = pro_baseline(a.data)
    print(f"pros (top USA on Vendetta, {pros['games']} games): " + ", ".join(
        f"{k} {pros['first_' + k]['median']:.0f}s" for k in FIRSTS if pros['first_' + k]['median']) +
        f"; one Dozer in 30 s {pros['dozers30']['share_1']:.0%}, more than 3 {pros['dozers30']['share_over3']:.1%}; CC sold "
        f"{pros['cc_sell']['share']:.0%} (median {pros['cc_sell']['median']:.0f}s, Supply Center first {pros['cc_sell']['sc_before']:.0%})", flush=True)
    games, k, bad = [], 0, 0
    for level in a.levels.split(","):
        for i in range(a.games):
            t0 = time.time()
            g = play(a.model, level, SIDES[i % 3], k, out, a.minutes, a.temperature, a.min_p, a.tcp, a.exe, a.device)
            g["wall_s"] = round(time.time() - t0, 1)
            k += 1
            breaks = []
            if g["dozers30"] > 3:
                breaks.append(f"{g['dozers30']} Dozers in 30 s")
            if g["cc_sold"] is not None and g["cc_sold"] < 10:
                breaks.append(f"CC sold at {g['cc_sold']:.0f}s")       # (pros: median 28 s; 43% before any Supply Center)
            if g["factories_sold_5m"]:
                breaks.append("sold a War Factory/Barracks in 5 min")
            g["breaks"] = breaks
            bad += bool(breaks)
            games.append(g)
            result = "won" if g["won"] else "lost" if g["won"] is False else "no result"
            cc = "no" if g["cc_sold"] is None else f"{g['cc_sold']:.0f}s"
            firsts = ", ".join(f"{kk} {v:.0f}s" for kk, v in g["first"].items())
            print(f"{level} vs {g['side']}: {result} ({(g['length_s'] or 0) / 60:.1f} min), lost {g['units_lost']} "
                  f"killed {g['units_destroyed']}; firsts {firsts}; Dozers in 30 s {g['dozers30']}; CC sold {cc}"
                  + (f"  BREAKS: {'; '.join(breaks)}" if breaks else ""), flush=True)
    json.dump({"pros": pros, "games": games}, open(os.path.join(out, "audit.json"), "w"), indent=1, default=str)
    print(f"{bad} of {len(games)} games break a line the pros never cross -> {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
