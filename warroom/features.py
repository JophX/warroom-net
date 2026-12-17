"""The numbers War Room compares between you and top players, measured the same way for both.

Everything here comes from a finished replay's orders: when each building and unit was ordered,
how much money went out, how power stood after each building, and so on. Measuring your games
and the pros' games with the same code is what makes "pros: 1:35, you: 2:40" a fair comparison.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------- maps
_DECOR = {"rank", "ranked", "go", "zh", "official", "edit", "edited", "fixed", "final_fix", "remake", "remastered",
          "map", "by", "the"}


def map_family(name: str | None) -> str:
    """One name for every version and spelling of a map; different maps keep different names.

    "[RANK] Snowy Drought ZH v5" and "Snowy Drought v3" are one map; "!1v1 cxn", "! 1v1 cxn" and
    "! 1v 1 cxn" are one map; "!1v1 cxn 3 oils" and "!1v1 cxn ap" stay their own maps, because the
    words that tell them apart are kept. Only decoration (tags, "!", case, versions, "ZH") goes.
    """
    n = (name or "").lower()
    n = n.replace("no money", "nomoney").replace("no-money", "nomoney")
    n = re.sub(r"[\[\](){}!_\-.,:;'\"`´|/\\+*#@~^]", " ", n)
    n = re.sub(r"(\d)\s*v\s*(\d)", r"\1v\2", n)                     # "1 v 1", "1v 1" -> "1v1"
    words = []
    for w in n.split():
        if w in _DECOR or re.fullmatch(r"v\d+[a-z]?|ver\d*|version\d+|\d{3,4}|\(\d+\)", w):
            continue
        words.append(w)
    return " ".join(words) or (name or "unknown").strip().lower()


# ---------------------------------------------------------------------- per player
def _kinds(table, oid) -> set:
    """What a building is. A GLA decoy counts as the building it imitates: in the GeneralsOnline
    community patch decoys become the real thing with an upgrade, and many GLA players (top players
    included) open with a decoy barracks or supply stash and convert it."""
    o = table.obj(oid) if oid is not None else None
    if not o:
        return set()
    kinds = set(o["kind"])
    if "FS_FAKE" in kinds and "Fake" in o["name"]:
        real = table.by_name.get(o["name"].replace("Fake", "", 1))
        if real is not None and table.obj(real):
            return set(table.obj(real)["kind"])
    return kinds


def _first(times: list[float], n: int = 1) -> float | None:
    times = sorted(times)
    return round(times[n - 1], 1) if len(times) >= n else None


def _count_by(times: list[float], t: float) -> int:
    return sum(1 for x in times if x <= t)


def outcomes(details: dict | None, pid: int | None = None, name: str | None = None) -> dict:
    """A player's end-of-match numbers (from the match's page on GeneralsOnline's records) as features.

    Replays hold orders; these say what the orders achieved: supplies collected per minute, units lost
    per minute, units destroyed per unit lost. Old pages show "—" for losses nobody counted; when every
    player shows no losses but someone destroyed units, losses are treated as unknown."""
    if not details or not details.get("players"):
        return {}
    ps = details["players"]
    me = next((p for p in ps if pid is not None and p.get("id") == pid), None) or \
        next((p for p in ps if name and p.get("name", "").casefold() == name.casefold()), None)
    secs = details.get("duration_s") or 0
    if not me or secs < 60:
        return {}
    mins = secs / 60
    losses_known = any(p.get("lost") for p in ps) or not any(p.get("killed") for p in ps)
    out = {"income": round(me.get("supplies", 0) / mins), "units_made_pm": round(me.get("created", 0) / mins, 2),
           "bld_lost": me.get("bld_lost"), "rating": me.get("rating_before")}
    if losses_known:
        out["lost_pm"] = round(me.get("lost", 0) / mins, 2)
        out["kd"] = round(me.get("killed", 0) / max(1, me.get("lost", 0)), 2)
    return out


def game_features(a: dict, table) -> dict:
    """Features of every player in an analyzed game, with their opponent and result."""
    out = {}
    for p in a["players"]:
        if p["observer"] or p["kind"] != "human":
            continue
        opp = [o for o in a["players"] if o is not p and not o["observer"] and (o["team"] == -1 or o["team"] != p["team"])]
        f = player_features(a, p, table)
        f.update(opp_general=opp[0]["general"] if opp else None, opp_side=opp[0]["base_side"] if opp else None,
                 result=p.get("result"))
        out[str(p["slot"])] = f
    return out


def player_features(a: dict, p: dict, table) -> dict:
    """A compact summary of one player's game, comparable across games and players."""
    fps_minutes = a.get("duration_s") or 0
    structures = p.get("structures", [])
    production = [x for x in p.get("production", []) if not x.get("cancelled")]
    kinds = {s["id"]: _kinds(table, s.get("id")) for s in structures}

    def times(pred):
        return [s["t"] for s in structures if pred(kinds.get(s["id"], set()))]
    supply = times(lambda k: "FS_SUPPLY_CENTER" in k)
    dropzone = times(lambda k: "FS_SUPPLY_DROPZONE" in k)
    power = times(lambda k: "FS_POWER" in k)
    rax = times(lambda k: "FS_BARRACKS" in k)
    fac = times(lambda k: "FS_WARFACTORY" in k)
    air = times(lambda k: "FS_AIRFIELD" in k)
    tech = times(lambda k: "FS_ADVANCED_TECH" in k)
    sw = times(lambda k: "FS_SUPERWEAPON" in k)
    defense = times(lambda k: "FS_BASE_DEFENSE" in k)
    cash_gen = times(lambda k: k & {"FS_BLACK_MARKET", "FS_INTERNET_CENTER"})
    prod_all = sorted(rax + fac + air)
    workers = [x["t"] for x in production if x.get("cat") == "workers"]
    army = [x for x in production if x.get("cat") == "army"]
    army_t = [x["t"] for x in army]

    spend = p.get("spend_series") or []
    played = min(fps_minutes, p.get("active_s") or fps_minutes)

    def by(ts, sec):
        """How many by `sec`, or nothing if the player was gone by then."""
        return _count_by(ts, sec) if played >= sec else None

    def spent_by(sec):
        if not spend:
            return None
        i = int(sec // 30) - 1
        if i < 0:
            return 0
        if sec > played + 1:
            return None                     # the game (or this player) was over by then
        return spend[min(i, len(spend) - 1)]

    def units_between(t0, t1):
        out = {}
        for x in army:
            if t0 <= x["t"] < t1:
                out[x["name"]] = out.get(x["name"], 0) + 1
        return sorted(out.items(), key=lambda kv: -kv[1])[:6]

    active = p.get("active_s") or fps_minutes or 1
    opening = [[b["name"], b["t"]] for b in p.get("build_order", []) if b["kind"] in ("unit", "building")][:12]
    return {
        "general": p.get("general"), "side": p.get("base_side"), "dur": round(fps_minutes),
        "cash": a.get("start_cash"),
        "apm": p.get("apm"), "eapm": p.get("eapm"),
        "hk": (p.get("hotkeys") or {}).get("share"), "grp_min": (p.get("hotkeys") or {}).get("select_per_min"),
        "t_supply1": _first(supply), "t_supply2": _first(supply, 2), "t_supply3": _first(supply, 3),
        "t_dropzone": _first(dropzone), "t_power1": _first(power), "t_power2": _first(power, 2),
        "t_rax": _first(rax), "t_fac": _first(fac), "t_fac2": _first(fac, 2), "t_air": _first(air),
        "t_prod2": _first(prod_all, 2), "t_tech": _first(tech), "t_sw": _first(sw), "t_cashgen": _first(cash_gen),
        "t_unit1": _first(army_t), "t_promo1": _first([s["t"] for s in p.get("sciences", [])]),
        "t_upg1": _first([u["t"] for u in p.get("upgrades", [])]),
        "w_2": by(workers, 120), "w_3": by(workers, 180), "w_5": by(workers, 300), "w_8": by(workers, 480),
        "supply_5": by(supply, 300), "supply_8": by(supply, 480), "supply_10": by(supply, 600),
        "prod_5": by(prod_all, 300), "prod_8": by(prod_all, 480),
        "rax_5": by(rax, 300), "rax_10": by(rax, 600), "fac_5": by(fac, 300), "fac_10": by(fac, 600),
        "air_10": by(air, 600), "power_5": by(power, 300),
        "promos_5": by([s["t"] for s in p.get("sciences", [])], 300),
        "promos_10": by([s["t"] for s in p.get("sciences", [])], 600),
        "army_5": by(army_t, 300), "army_10": by(army_t, 600),
        "def_8": by(defense, 480),
        "spent_3": spent_by(180), "spent_5": spent_by(300), "spent_8": spent_by(480), "spent_10": spent_by(600),
        "spent_15": spent_by(900),
        "gap_pct": round((p.get("gap_total") or 0) / max(active, 60), 3), "idle": p.get("factory_idle_s"),
        "power_short": p.get("power_short_10"),
        "upgrades": [[u["name"], u["t"]] for u in p.get("upgrades", [])][:10],
        "promos": [[s["name"], s["t"]] for s in p.get("sciences", [])][:6],
        "opening": opening,
        "army_early": units_between(0, 300), "army_mid": units_between(300, 600), "army_late": units_between(600, 10 ** 6),
    }
