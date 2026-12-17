"""Why the game refused an order the masks allowed. Plays games and, at each refused order, records what the bot could see
when it chose it and on the very next look, so each refusal can be put down to a cause from the state, not guessed.

    python -m bot.refusal_why --model <checkpoint> --map <map> --map-name <name> --games 8 --parallel 8 --out <rows.jsonl>
"""
import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

from bot import obs_spec as S
from bot.eval_games import one
from bot.imitate import Policy, map_name_of

WATCH = {"queue_unit", "construct", "queue_upgrade", "guard_position", "rally_point", "cancel_unit", "cancel_upgrade", "stop", "waypoint",
         "cancel_construct", "power", "power_at_object", "power_at_location",
         "enter", "dock", "repair", "guard_object", "resume_construction", "get_repaired", "combat_drop_object"}
POWER_TYPES = {"power", "power_at_object", "power_at_location"}
TARGET_TYPES = {"enter", "dock", "repair", "guard_object", "resume_construction", "get_repaired", "combat_drop_object", "cancel_construct",
                "power_at_object"}


def row_info(obs, r: int) -> dict:
    """What the observation says of one entity row (for the engine-rule check below)."""
    if not 0 <= r < len(obs.ids):
        return {"row": r, "gone": True}
    e = lambda k: float(obs.entities[r, S.ENTITY.index(k)])
    return {"row": r, "id": int(obs.ids[r]), "tpl": int(e("template")), "rel": int(e("relation")), "structure": e("structure"), "built": e("built"),
            "inside": e("inside")}


def engine_reason(rec: dict, sources: dict) -> str:
    """The engine's own tests (WarRoomActions.cpp) applied to the state the bot chose from; their reason names
    (ORDER_NO_UNITS, ORDER_BAD_TARGET, ORDER_CANT_MAKE). Empty-handed: nothing the engine tests was wrong at the choice, so a timing race."""
    t, tg, us = rec["type"], rec.get("target"), rec.get("unit_info", [])
    if t == "cancel_construct":
        if not tg or tg.get("gone") or tg["rel"] != 0 or tg["structure"] < 0.5 or tg["built"] >= 1:
            return "BAD_TARGET: not an own structure under construction"
    elif t in POWER_TYPES:
        src = sources.get(str(rec.get("power", -1)))
        if us and src is not None and src and not any(u["tpl"] in src and u["inside"] == 0 for u in us if not u.get("gone")):
            return "NO_UNITS: none of the named units owns the power module (or all inside)"
        if t == "power_at_object" and (not tg or tg.get("gone")):
            return "BAD_TARGET: power target row gone"
    elif t in TARGET_TYPES:
        if not tg or tg.get("gone"):
            return "BAD_TARGET: target row names no object"
    return "none of the engine's tests failed at the choice (timing)"


def snap(obs) -> dict:
    return {"f": obs.header["frame"], "money": float(obs.scalars[S.SCALAR.index("money")]), "buildable": [int(x) for x in obs.buildable],
            "queue": [[int(v) for v in r[:3]] for r in obs.queue if r[0] > 0], "n": int(obs.header.get("n_entities", len(obs.ids)))}


def game(job: tuple) -> list:
    a, g = job
    pol = Policy(a.model, seed=g, temperature=a.temperature, map_name=a.map_name or map_name_of(a.map), upgrade_mask=True, button_rules=True, legal_menu=a.legal_menu)
    rows, s = [], {"illegal": 0, "last": None, "sent_n": {}}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "upgrade_rules.json"), encoding="utf-8") as fr:
        sources = json.load(fr).get("power_sources", {})

    def act(obs):
        h = obs.header
        if s["last"] and h["illegal"] > s["illegal"]:
            rows.append(dict(s["last"], game=g, after=snap(obs), why=engine_reason(s["last"], sources)))
        s["illegal"] = h["illegal"]
        orders = pol.act(obs)
        real = [o for o in orders if o.type != "noop"]
        for o in real:
            if o.type in WATCH:
                s["sent_n"][o.type] = s["sent_n"].get(o.type, 0) + 1
        s["last"] = None
        if real and real[0].type in WATCH:
            o = real[0]
            s["last"] = {"type": o.type, "tmpl": int(getattr(o, "tmpl", -1)), "x": getattr(o, "x", None), "y": getattr(o, "y", None),
                         "units": [int(u) for u in getattr(o, "units", [])][:6], "delay": int(getattr(o, "delay_frames", 0) or 0), "before": snap(obs),
                         "power": int(getattr(o, "power", -1)), "target": row_info(obs, o.target_row) if o.target_kind == "entity" else None,
                         "unit_info": [row_info(obs, int(u)) for u in getattr(o, "units", [])][:6]}
        return orders

    work = a.work
    tag = f"rw{g}_{zlib.crc32(work.encode()):08x}"
    drill = {"title": "why", "map": a.map, "faction": "FactionAmerica", "observer": True, "end_on_win": True, "cash": a.cash,
             "max_s": a.minutes * 60, "seed": 2500 + g, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": "FactionAmerica", "start": 1 - g % 2, "color": 1}]}
    one(drill, work, tag, act)
    rows.append({"game": g, "orders_given": s["sent_n"]})      # orders the bot gave per watched type (refused or not)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--map", default="")
    ap.add_argument("--map-name", default="")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--cash", type=int, default=10500)
    ap.add_argument("--legal-menu", action="store_true")
    ap.add_argument("--summary", default="", help="rows.jsonl: refusals per type with the engine's reason, vs orders given")
    ap.add_argument("--work", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.summary:
        from collections import Counter
        recs = [json.loads(x) for x in open(a.summary, encoding="utf-8") if x.strip()]
        given = Counter()
        for r in recs:
            given.update(r.get("orders_given", {}))
        bad = Counter((r["type"], r.get("why", "")) for r in recs if "type" in r)
        for (t, w), n in sorted(bad.items()):
            print(f"{t:20s} refused {n:3d} of {given[t]:6d} given   {w}")
        print(f"{sum(bad.values())} refused of {sum(given.values())} watched orders")
        return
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
