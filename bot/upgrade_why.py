"""Why the game refused queue_upgrade / cancel_upgrade orders. Plays games with the Policy (upgrade mask, button rules) and, for
every such order, records what the bot could see when it chose it (the upgrade, its rows with template, built, queue size, the
upgrade state, the queue, the money) and whether the game then sent or refused it. Causes are counted offline from the state.

    python -m bot.upgrade_why --model <checkpoint> --map <map> --map-name <name> --games 8 --parallel 8 --work <dir> --out <rows.jsonl>
"""
import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

from bot import obs_spec as S
from bot.eval_games import one
from bot.imitate import Policy, map_name_of

WATCH = {"queue_upgrade", "cancel_upgrade"}
COL = {n: S.ENTITY.index(n) for n in ("template", "built", "relation", "queue_n", "structure")}


def snap(obs, units, tmpl) -> dict:
    ent = obs.entities
    row = lambda r: [int(r), int(ent[r, COL["template"]]), round(float(ent[r, COL["built"]]), 2), int(ent[r, COL["queue_n"]]),
                     int(bool(obs.unit_mask[r])), int(obs.ids[r])] if 0 <= r < len(ent) else [int(r), -2, 0, 0, 0, -1]
    own_templates = {}
    for r in range(len(ent)):
        if int(ent[r, COL["relation"]]) == 0 and ent[r, COL["structure"]]:
            own_templates.setdefault(int(ent[r, COL["template"]]), []).append(row(r))
    return {"f": obs.header["frame"], "money": float(obs.scalars[S.SCALAR.index("money")]), "state": int(obs.upgrades[tmpl]) if tmpl >= 0 else -1,
            "units": [row(u) for u in units], "queue": [[int(v) for v in r[:3]] for r in obs.queue if r[0] > 0],
            "structs": {str(k): v for k, v in own_templates.items()}}


def game(job: tuple) -> list:
    a, g = job
    pol = Policy(a.model, seed=g, temperature=a.temperature, map_name=a.map_name or map_name_of(a.map), upgrade_mask=True,
                 button_rules=a.button_rules)
    rows, s = [], {"illegal": 0, "sent": 0, "last": None}

    def act(obs):
        h = obs.header
        if s["last"]:
            s["last"]["refused"] = int(h["illegal"] > s["illegal"])
            s["last"]["sent_ok"] = int(h["sent"] > s["sent"])
            s["last"]["after"] = snap(obs, s["last"]["units"], s["last"]["tmpl"])
            rows.append(dict(s["last"], game=g))
        s["illegal"], s["sent"] = h["illegal"], h["sent"]
        orders = pol.act(obs)
        real = [o for o in orders if o.type != "noop"]
        s["last"] = None
        if real and real[0].type in WATCH:
            o = real[0]
            u = [int(x) for x in o.units]
            s["last"] = {"type": o.type, "tmpl": int(o.tmpl), "units": u, "before": snap(obs, u, int(o.tmpl))}
        return orders

    work = a.work
    tag = f"uw{g}_{zlib.crc32(work.encode()):08x}"
    drill = {"title": "upgrade_why", "map": a.map, "faction": "FactionAmerica", "observer": True, "end_on_win": True, "cash": a.cash,
             "max_s": a.minutes * 60, "seed": 2000 + a.seed_offset + g, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": "FactionAmerica", "start": 1 - g % 2, "color": 1}]}
    one(drill, work, tag, act)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--map-name", default="")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--cash", type=int, default=10500)
    ap.add_argument("--seed-offset", type=int, default=500)
    ap.add_argument("--button-rules", action="store_true")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    with ProcessPoolExecutor(a.parallel) as pool, open(a.out, "a", encoding="utf-8") as f:
        for fut in as_completed([pool.submit(game, (a, g)) for g in range(a.games)]):
            try:
                for r in fut.result():
                    f.write(json.dumps(r) + "\n")
                f.flush()
            except (TimeoutError, OSError) as e:
                print("failed start:", e, flush=True)


if __name__ == "__main__":
    main()
