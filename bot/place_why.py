"""Where the bot's construct orders land and why the game refuses some (31 Oct). Plays games as bot/refusal_count.py does
(same drill, seeds, flags) and records for every construct order: what was asked (template, x, y, angle), whether the
game sent or refused it, the state it was chosen in (buildable plane, structures, builders, money), and every time the
policy left an order type out after refusals (masked_until). With the engine's WARROOM_PLACE_DIAG set the game also
writes, per construct order, the engine's result code, how far its ring search moved the building and how far the
nearest legal spot is (UserData/WarRoom/bridge.log, lines "PLACE ...", under the game's env name).

    python -m bot.place_why --model <checkpoint> --games 16 --levels easy --map <map> --map-name <name> --opponent FactionAmerica \
        --work <dir>/work --out <dir>/games.jsonl [--upgrade-mask --button-rules] [--bridge-log <bridge.log>]
    python -m bot.place_why --summary <games.jsonl>
"""
import argparse
import json
import os
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from bot import d2_video as D2, ladder, obs_spec as S
from bot.eval_games import SIDES, one
from bot.imitate import Policy, map_name_of

E = S.ENTITY.index


def snapshot(obs) -> dict:
    """What the bot could see when it chose: the planes (bits), money, and its own and others' structures and workers."""
    en = obs.entities
    rows = []
    for r in range(len(obs.ids)):
        if not (en[r, E("structure")] or en[r, E("worker")]):
            continue
        rows.append([int(en[r, E("template")]), int(en[r, E("relation")]), round(float(en[r, E("x")]), 5), round(float(en[r, E("y")]), 5),
                     round(float(en[r, E("built")]), 2), int(en[r, E("structure")]), int(en[r, E("worker")]),
                     round(float(en[r, E("sin")]), 4), round(float(en[r, E("cos")]), 4), round(float(en[r, E("hp")]), 2), int(en[r, E("ghost")])])
    pl = lambda name, v=None: np.packbits(obs.planes[S.PLANE_NAMES.index(name)] > 0).tobytes().hex()
    return {"f": obs.header["frame"], "money": float(obs.scalars[S.SCALAR.index("money")]), "buildable": pl("buildable"),
            "passable": pl("passable"), "fog": np.packbits(obs.planes[S.PLANE_NAMES.index("fog")] == 255).tobytes().hex(),
            "height": obs.planes[S.PLANE_NAMES.index("height")].tobytes().hex(), "map": [float(obs.header["map_w"]), float(obs.header["map_h"])], "things": rows}


def game(job: tuple) -> dict:
    a, work, level, g = job
    pol = Policy(a.model, seed=g, temperature=a.temperature, map_name=a.map_name or map_name_of(a.map), upgrade_mask=a.upgrade_mask,
                 power_lock=a.power_lock, button_rules=a.button_rules)
    refused, sent = Counter(), Counter()
    s = {"illegal": 0, "sent": 0, "last": [], "frames": 0, "map_w": None, "pending": None, "constructs": [], "masks": [], "mask_seen": {}}

    def act(obs):
        h = obs.header
        s["frames"] = h["frame"]
        s["map_w"] = h.get("map_w")
        outcome = "refused" if h["illegal"] > s["illegal"] else "sent" if h["sent"] > s["sent"] else "none"
        for t in s["last"]:
            (refused if outcome == "refused" else sent if outcome == "sent" else Counter())[t] += 1
        if s["pending"] is not None:
            s["pending"]["outcome"] = outcome
            s["constructs"].append(s["pending"])
            s["pending"] = None
        s["illegal"], s["sent"] = h["illegal"], h["sent"]
        orders = pol.act(obs)
        s["last"] = [o.type for o in orders if o.type != "noop"]
        real = [o for o in orders if o.type == "construct"]
        if real:
            o = real[0]
            s["pending"] = {"f": h["frame"], "tmpl": int(getattr(o, "tmpl", -1)), "x": round(float(o.x), 5), "y": round(float(o.y), 5),
                            "angle": round(float(o.angle), 4), "snap": snapshot(obs) if a.snap else None}
        return orders

    tag = f"pw{level[0]}{g}_{zlib.crc32(work.encode()):08x}"
    drill = {"title": "place", "map": a.map, "faction": "FactionAmerica", "observer": True, "end_on_win": True, "cash": a.cash,
             "max_s": a.minutes * 60, "seed": 2000 + a.seed_offset + g, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
             "ais": [{"slot": 2, "level": level, "faction": a.opponent or SIDES[g % 3], "start": 1 - g % 2, "color": 1}]}
    r = one(drill, work, tag, act)
    r.update(level=level, game=g, env=tag, frames=s["frames"], sent=s["sent"], illegal=s["illegal"], refused=dict(refused), sent_by_type=dict(sent),
             masks=s["masks"], constructs=s["constructs"], map_w=s["map_w"], n_masks=getattr(pol, "masks", 0))
    return r


def join_place(rows: list, log: str) -> None:
    """Attach the engine's PLACE line to each construct order (the dispatcher logs each order it reaches, in order)."""
    tags, lines, cur = {r["env"] for r in rows}, {}, None
    for line in open(log, encoding="utf-8", errors="replace"):
        if line.startswith("env "):         # "env <tag>_<pid>_<n> seat 0 frame ...": the game's name carries the tag first
            cur = line.split()[1].rsplit("_", 2)[0]
        elif cur in tags and line.startswith("PLACE "):
            lines.setdefault(cur, []).append(line.split())
    for r in rows:
        pl = lines.get(r["env"], [])
        r["place_lines"] = len(pl)
        for c, p in zip([c for c in r["constructs"] if c["outcome"] in ("sent", "refused")], pl):
            c["eng"] = {"name": p[1], "wx": float(p[2]), "wy": float(p[3]), "code": int(p[7]), "moved": float(p[9]), "near": float(p[11]), "res": p[12]}


def summary(path: str) -> None:
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    if not rows:
        print("no games")
        return
    n = len(rows)
    ref, snt, built = Counter(), Counter(), Counter()
    for r in rows:
        ref.update(r["refused"])
        snt.update(r["sent_by_type"])
        built.update(r["built"])
    won = sum(r["won"] is True for r in rows)
    lost = sum(r["won"] is False for r in rows)
    print(f"{n} games: won {won}, lost {lost}, no result {n - won - lost}; mean length {np.mean([r['length_s'] or 0 for r in rows]) / 60:.1f} min")
    print(f"construct: sent {snt['construct']}, refused {ref['construct']} ({100 * ref['construct'] / max(1, snt['construct'] + ref['construct']):.1f}% refused); "
          f"all orders sent {sum(snt.values())}, refused {sum(ref.values())}")
    print(f"built per game {sum(built.values()) / n:.1f}; War Factory {built.get('AmericaWarFactory', 0)} "
          f"(games with one: {sum('AmericaWarFactory' in r['built'] for r in rows)} of {n})")
    mk = Counter(m[1] for r in rows for m in r["masks"])
    print("types left out after refusals (masks):", dict(mk), "; construct masked in",
          sum(any(m[1] == "construct" for m in r["masks"]) for r in rows), "games")
    blocked = [min(m[2], r["frames"]) - m[0] for r in rows for m in r["masks"] if m[1] == "construct"]
    if blocked:
        print(f"construct masks: {len(blocked)}, {sum(blocked) / 60:.0f} s blocked over {sum(r['frames'] for r in rows) / 60:.0f} s of play")
    cause = Counter()
    for r in rows:
        for c in r["constructs"]:
            if c["outcome"] == "refused":
                cause[(c.get("eng") or {}).get("code", "?")] += 1
    print("refused construct by engine code:", dict(cause))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.place_why")
    ap.add_argument("--model", default="")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--levels", default="easy")
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed-offset", type=int, default=500)
    ap.add_argument("--map", default=D2.VENDETTA)
    ap.add_argument("--map-name", default="")
    ap.add_argument("--opponent", default="")
    ap.add_argument("--cash", type=int, default=10500)
    ap.add_argument("--upgrade-mask", action="store_true")
    ap.add_argument("--power-lock", action="store_true")
    ap.add_argument("--button-rules", action="store_true")
    ap.add_argument("--snap", action="store_true", help="keep the state at every construct order (planes, things): large")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--bridge-log", default="", help="UserData/WarRoom/bridge.log: attach the engine's PLACE lines")
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--summary", default="")
    a = ap.parse_args(argv)
    if a.summary:
        summary(a.summary)
        return 0
    work = a.work or os.path.join(ladder.ROOT, "eval", time.strftime("place_%Y%m%d_%H%M%S"))
    os.makedirs(work, exist_ok=True)
    jobs = [(a, work, level, g) for level in a.levels.split(",") for g in range(a.games)]
    rows = []
    with ProcessPoolExecutor(a.parallel) as pool:
        for i, fut in enumerate(as_completed([pool.submit(game, j) for j in jobs])):
            try:
                r = fut.result()
            except (TimeoutError, OSError) as e:
                print(f"[{i + 1}/{len(jobs)}] failed start: {e}", flush=True)
                continue
            rows.append(r)
            print(f"[{i + 1}/{len(jobs)}] {r['level']} {r['game']}: won={r['won']} {r['frames'] / 60:.0f} s, sent {r['sent']}, refused {r['illegal']}", flush=True)
    def save(path):
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    save(a.out + ".raw")                     # before the join: a failure there must not lose the games
    if a.bridge_log and os.path.isfile(a.bridge_log):
        join_place(rows, a.bridge_log)
    save(a.out)
    return 0


if __name__ == "__main__":
    main()
