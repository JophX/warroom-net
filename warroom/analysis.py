"""Turn a replay's command stream into coaching numbers.

Everything here comes from the commands each player issued, so it works for any game version and
never needs to re-simulate the match. Money totals are estimates built from what players paid for;
the live coach adds real on-screen cash readings for games played with War Room running.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .replay import (ADD_TEAM, CONSTRUCT, CREATE_TEAM, LOGIC_FPS, NON_ACTIONS, ORDERS_WITH_LOCATION, POWERS,
                     PRODUCE, SELECT_TEAM, SELECTION, Replay, frame_to_clock)
from .versions import Table

M32 = 0xFFFFFFFF
BIN_S = 30


# ---------------------------------------------------------------------------------------------
# The engine's logic random number generator (RandomValue.cpp), used to resolve "Random" generals.
# ---------------------------------------------------------------------------------------------
class LogicRandom:
    CONSTS = (0xF22D0E56, 0x883126E9, 0xC624DD2F, 0x0702C49C, 0x9E353F7D, 0x6FDF3B64)

    def __init__(self, seed: int):
        ax = seed & M32
        ax = (ax + self.CONSTS[0]) & M32
        s = [ax]
        for i in range(1, 6):
            ax = (ax + self.CONSTS[i] - self.CONSTS[i - 1]) & M32
            s.append(ax)
        self.s = s

    def _next(self) -> int:
        s = self.s
        ax = (s[5] + s[4]) & M32
        c = 1 if (ax < s[5] or ax < s[4]) else 0
        s[4] = ax
        # In the original macro SUM and A are the same variable, so only the B comparison counts.
        ax = (ax + s[3] + c) & M32
        c = 1 if ax < s[3] else 0
        s[3] = ax
        ax = (ax + s[2] + c) & M32
        c = 1 if ax < s[2] else 0
        s[2] = ax
        ax = (ax + s[1] + c) & M32
        c = 1 if ax < s[1] else 0
        s[1] = ax
        ax = (ax + s[0] + c) & M32
        s[0] = ax
        s[5] = (s[5] + 1) & M32
        if s[5] == 0:
            s[4] = (s[4] + 1) & M32
            if s[4] == 0:
                s[3] = (s[3] + 1) & M32
                if s[3] == 0:
                    s[2] = (s[2] + 1) & M32
                    if s[2] == 0:
                        s[1] = (s[1] + 1) & M32
                        if s[1] == 0:
                            s[0] = (s[0] + 1) & M32
                            ax = (ax + 1) & M32
        return ax

    def value(self, lo: int, hi: int) -> int:
        if lo >= hi:
            return hi
        delta = (hi - lo + 1) & M32
        return (self._next() % delta) + lo


def resolve_random(rep: Replay, table: Table) -> dict[int, tuple[int, int]]:
    """Replicate populateRandomSideAndColor: slot index -> (template index, color index)."""
    rng = LogicRandom(rep.seed)
    base_seed = rep.seed & M32
    pool = table.random_pool(rep.old_factions)
    ntemplates = len(table.templates)
    ncolors = len(table.colors) or 8
    state = {s.index: [s.template, s.color] for s in rep.slots if s.occupied}
    colors_now = {s.index: s.color for s in rep.slots}
    if not pool:
        return {k: (v[0], v[1]) for k, v in state.items()}
    for idx in sorted(state):
        tmpl, color = state[idx]
        guard = 0
        while tmpl != -2 and (tmpl < 0 or tmpl >= ntemplates) and guard < 64:
            guard += 1
            for _ in range(base_seed % 7):
                rng.value(0, 1)
            tmpl = pool[rng.value(0, 1000) % len(pool)]
            t = table.template(tmpl)
            if not t or not t["starting_building"]:
                tmpl = -1
        if color < 0 or color >= ncolors:
            guard = 0
            while color == -1 and guard < 256:
                guard += 1
                color = rng.value(0, ncolors - 1)
                if any(c == color for c in colors_now.values()):
                    color = -1
            colors_now[idx] = color
        state[idx] = [tmpl, color]
    return {k: (v[0], v[1]) for k, v in state.items()}


# ---------------------------------------------------------------------------------------------
# Name-key calibration for promotions (sciences) and upgrades
# ---------------------------------------------------------------------------------------------
def calibrate_offset(observations: list[tuple[int, set]], order: list[str]) -> tuple[int | None, float]:
    """observations: (name key, allowed names for that player). Returns (offset, confidence)."""
    if not observations or not order:
        return None, 0.0
    index = {n: i for i, n in enumerate(order)}
    cands = Counter()
    for key, allowed in observations:
        for name in allowed:
            i = index.get(name)
            if i is not None:
                cands[key - i] += 1
    if not cands:
        return None, 0.0
    ranked = cands.most_common(3)
    best_b, hits = ranked[0]
    total = len(observations)
    conf = hits / total
    second = ranked[1][1] if len(ranked) > 1 else 0
    if total >= 2 and conf >= 0.85 and hits > second:
        return best_b, conf
    # A clear winner explaining most observations (captured enemy buildings can research foreign upgrades).
    if hits >= 4 and conf >= 0.7 and hits >= 2 * max(second, 1):
        return best_b, conf
    if total == 1 and len(ranked) == 1:
        return best_b, 0.5
    return None, conf


# ---------------------------------------------------------------------------------------------
# Spend categories
# ---------------------------------------------------------------------------------------------
def category(obj: dict | None) -> str:
    if not obj:
        return "other"
    k = set(obj["kind"])
    if "STRUCTURE" in k:
        if k & {"CASH_GENERATOR", "FS_SUPPLY_CENTER", "FS_SUPPLY_DROPZONE", "FS_BLACK_MARKET", "FS_INTERNET_CENTER"}:
            return "economy"
        if "FS_POWER" in k:
            return "power"
        if "FS_BASE_DEFENSE" in k:
            return "defense"
        if k & {"FS_SUPERWEAPON", "FS_ADVANCED_TECH", "FS_STRATEGY_CENTER", "FS_TECHNOLOGY"}:
            return "tech"
        if "FS_FACTORY" in k or "COMMANDCENTER" in k:
            return "production"
        return "structures"
    if k & {"HARVESTER", "DOZER"}:
        return "workers"
    return "army"


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------------------------
def map_players(rep: Replay) -> dict[int, int]:
    """Engine player index -> slot index. Slot players follow the map's own players (usually 2)."""
    occupied = [s for s in rep.slots if s.occupied]
    commanders = sorted({c.player for c in rep.commands if c.type not in NON_ACTIONS or c.type == 1095})
    humans = [i for i, s in enumerate(occupied) if s.kind == "human"]
    for offset in range(1, 24):
        ok = True
        for p in commanders:
            k = p - offset
            if k < 0 or k >= len(occupied) or occupied[k].kind != "human":
                ok = False
                break
        if ok and commanders:
            return {offset + i: s.index for i, s in enumerate(occupied)}
    # Fallback: assume two map players precede the slots.
    del humans
    return {2 + i: s.index for i, s in enumerate(occupied)}


def analyze(rep: Replay, table: Table, quality: float, calib: dict | None = None,
            known: dict | None = None) -> dict:
    """Read a finished replay. `known` maps a player's name (casefolded) to the general the
    GeneralsOnline server recorded for them, which beats anything the replay can tell."""
    calib = calib or {}
    known = known or {}
    fps = rep.logic_fps
    duration = rep.duration_s or (rep.commands[-1].frame / fps if rep.commands else 0)
    end_frame = rep.frames or (rep.commands[-1].frame if rep.commands else 0)
    pmap = map_players(rep)
    slot_to_engine = {v: k for k, v in pmap.items()}
    resolved = resolve_random(rep, table)

    # Per-player command buckets
    per = defaultdict(list)
    for c in rep.commands:
        per[c.player].append(c)

    # What each player built, by faction (checks the random-faction prediction)
    observed_side = {}
    for p, cmds in per.items():
        sides = Counter()
        for c in cmds:
            if c.type in PRODUCE or c.type in CONSTRUCT:
                ints = c.ints()
                o = table.obj(ints[0]) if ints else None
                if o and o["side"] and o["side"] not in ("Civilian", ""):
                    sides[o["side"]] += 1
        if sides:
            observed_side[p] = sides

    players = []
    for slot in rep.slots:
        if not slot.occupied:
            continue
        eng = slot_to_engine.get(slot.index)
        tmpl_idx, color_idx = resolved.get(slot.index, (slot.template, slot.color))
        source = "lobby" if slot.template >= 0 else ("observer" if slot.template == -2 else "random")
        t = table.template(tmpl_idx) if tmpl_idx is not None and tmpl_idx >= 0 else None
        built = observed_side.get(eng)
        if built:
            top = built.most_common(1)[0][0]
            share = built.get(t["side"], 0) / sum(built.values()) if t else 0.0
            if not t or (t["side"] != top and share < 0.1):
                # Almost nothing of the expected faction was built: the prediction is wrong.
                # (A player who captures a factory, or takes over a teammate who left, builds some
                # of another faction too; that alone doesn't overrule the prediction.)
                tt = table.template_for_side(top)
                if tt:
                    t = tt
                    tmpl_idx = tt["index"]
                    source = "observed" if slot.template < 0 else "lobby*"
            elif t and slot.template < 0 and share > 0:
                source = "random (verified)"
        read = t["general"] if t else None
        want = known.get(slot.name.casefold())
        if want and (not t or t["general"] != want):
            tt = next((x for x in table.templates if x["general"] == want and x["playable"]), None)
            if tt:
                t = tt
                tmpl_idx = tt["index"]
                source = "server"
        color = table.colors[color_idx][1] if table.colors and 0 <= (color_idx or -1) < len(table.colors) else "#9aa0a6"
        players.append({
            "slot": slot.index, "engine": eng, "name": slot.name, "kind": slot.kind, "ai_level": slot.ai_level,
            "team": slot.team, "observer": slot.observer, "is_local": slot.index == rep.local_slot_index,
            "template": tmpl_idx, "general": t["general"] if t else ("Observer" if slot.observer else "Unknown"),
            "general_read": read,
            "general_short": t["short"] if t else ("Obs" if slot.observer else "?"),
            "side": t["side"] if t else "", "base_side": t["base_side"] if t else "",
            "random": slot.template == -1, "faction_source": source, "color": color,
        })

    # -------------------------------------------------------------- per-player metrics
    sci_b = calib.get("science")
    upg = calib.get("upgrade") or {}
    for pl in players:
        cmds = per.get(pl["engine"], []) if pl["engine"] is not None else []
        t = table.template(pl["template"]) if pl["template"] is not None and pl["template"] >= 0 else None
        allowed = set(t["upgrades"]) if t else set()
        offsets = [upg.get(pl["base_side"])] + [v for k, v in upg.items() if k != pl["base_side"]] if isinstance(upg, dict) else []
        pl.update(_player_metrics(pl, cmds, table, duration, end_frame, sci_b, [o for o in offsets if o is not None],
                                  allowed, rep.start_cash, fps, rep.speed))

    _results(players, rep)

    mode = _mode(rep, players)
    local = next((p for p in players if p["is_local"]), None)
    opponents = [p for p in players if local and p is not local and not p["observer"]
                 and (p["team"] == -1 or p["team"] != local["team"])]
    return {
        "file": rep.path, "size": rep.size, "duration_s": round(duration, 1), "end_frame": end_frame,
        # real time on the recording PC's clock; longer than the game time when lag slowed the game
        "wall_s": (rep.end_time - rep.start_time) if rep.end_time and rep.start_time else None,
        "played_at": rep.played_at.isoformat() if rep.played_at else None, "map": rep.map_name,
        "map_path": rep.map_path, "version": rep.version, "build_date": rep.build_date,
        "version_key": rep.version_key, "table": table.fingerprint, "table_label": table.label, "logic_fps": fps,
        "speed": rep.speed,
        "names_quality": round(quality, 3), "start_cash": rep.start_cash, "seed": rep.seed,
        "local_slot": rep.local_slot_index, "mode": mode, "desync": rep.desync, "quit_early": rep.quit_early,
        "truncated": rep.truncated, "players": players,
        "local_name": local["name"] if local else None,
        "result": local["result"] if local else "unknown",
        "opponent_names": [p["name"] for p in opponents if p is not local],
        "calibrated": {"science": sci_b is not None, "upgrade": bool(upg)},
    }


def _mode(rep: Replay, players: list[dict]) -> str:
    active = [p for p in players if not p["observer"]]
    humans = [p for p in active if p["kind"] == "human"]
    ais = [p for p in active if p["kind"] == "ai"]
    if ais and len(humans) <= 1:
        return f"Skirmish vs {len(ais)} AI"
    teams = defaultdict(int)
    solo = 0
    for p in active:
        if p["team"] >= 0:
            teams[p["team"]] += 1
        else:
            solo += 1
    if len(active) == 2:
        return "1v1"
    if teams and not solo and len(teams) == 2:
        a, b = sorted(teams.values())
        return f"{b}v{a}"
    return f"FFA ({len(active)})"


def _upgrade_name(table: Table, key, offsets: list, allowed: set):
    if key is None:
        return None
    first = None
    for b in offsets:
        i = key - b
        if 0 <= i < len(table.upgrade_order):
            n = table.upgrade_order[i]
            if first is None:
                first = n
            if not allowed or n in allowed:
                return n
    return first if not allowed else None


def _builder_ids(cmds) -> set:
    """Object ids that placed buildings (dozers, workers). Their "upgrades" are menu toggles."""
    sel: list[int] = []
    teams: dict[int, list[int]] = {}
    out = set()
    for c in cmds:
        typ = c.type
        if typ in (1001, 1002):
            ids = [v for at, v in c.args if at == 3]
            sel = ids if bool(c.first(2)) else sel + ids
        elif typ == 1003:
            sel = []
        elif typ == 1004:
            rm = {v for at, v in c.args if at == 3}
            sel = [i for i in sel if i not in rm]
        elif typ in CREATE_TEAM:
            teams[typ - 1006] = list(sel)
        elif typ in SELECT_TEAM:
            sel = list(teams.get(typ - 1016, []))
        elif typ in ADD_TEAM:
            sel = sel + [i for i in teams.get(typ - 1026, []) if i not in sel]
        elif typ in CONSTRUCT:
            out.update(sel)
    return out


def _player_metrics(pl, cmds, table: Table, duration, end_frame, sci_b, upg_offsets, allowed_upgrades, start_cash,
                    fps: int = LOGIC_FPS, speed: float = 1.0) -> dict:
    builders = _builder_ids(cmds)
    toggles = 0
    nbins = max(1, int(math.ceil(max(duration, 1) / BIN_S)))
    apm_bins = [0] * nbins
    eapm_bins = [0] * nbins
    spend_bins = [0.0] * nbins
    actions = eff = 0
    last_sig = None
    last_t = -10.0
    last_sel_t = -10.0
    hot = Counter()
    groups_used = set()
    selection: list[int] = []
    teams: dict[int, list[int]] = {}
    production = []
    structures = []
    upgrades = []
    sciences = []
    powers = []
    surrender_t = None
    pending = {}
    producers = defaultdict(list)        # object id -> [(t, build_time, template)]
    producer_types = defaultdict(Counter)
    last_located = None
    jumps = 0
    located = 0
    last_action_t = 0.0
    spend = Counter()
    cash_out = 0.0

    for c in cmds:
        t = c.frame / fps
        b = min(nbins - 1, int(t // BIN_S))
        typ = c.type
        if typ == 1093:
            surrender_t = t if surrender_t is None else surrender_t
            continue
        if typ in NON_ACTIONS or typ < 1000:
            continue
        actions += 1
        apm_bins[b] += 1
        last_action_t = t
        sig = (typ, tuple(v for _, v in c.args))
        effective = True
        if sig == last_sig and t - last_t < 0.34:
            effective = False
        if typ in SELECTION and t - last_sel_t < 0.25:
            effective = False
        if effective:
            eff += 1
            eapm_bins[b] += 1
        last_sig, last_t = sig, t
        if typ in SELECTION:
            last_sel_t = t

        # selection tracking (to know which building produced what)
        if typ in (1001, 1002):
            ids = [v for at, v in c.args if at == 3]
            new = bool(c.first(2))
            selection = ids if new else selection + ids
        elif typ == 1003:
            selection = []
        elif typ == 1004:
            rm = {v for at, v in c.args if at == 3}
            selection = [i for i in selection if i not in rm]
        elif typ in CREATE_TEAM:
            g = typ - 1006
            teams[g] = list(selection)
            hot["assign"] += 1
            groups_used.add(g)
        elif typ in SELECT_TEAM:
            g = typ - 1016
            selection = list(teams.get(g, []))
            hot["select"] += 1
            groups_used.add(g)
        elif typ in ADD_TEAM:
            g = typ - 1026
            selection = selection + [i for i in teams.get(g, []) if i not in selection]
            hot["add"] += 1
            groups_used.add(g)
        if typ in (1001, 1002):
            hot["mouse_select"] += 1

        # attention proxy: where orders land
        loc = c.first(6)
        if loc is not None and typ in ORDERS_WITH_LOCATION:
            located += 1
            if last_located is not None and _dist(loc, last_located) > 420:
                jumps += 1
            last_located = loc

        if typ in PRODUCE:
            ints = c.ints()
            tid = ints[0] if ints else -1
            o = table.obj(tid)
            cost = o["cost"] if o else 0
            item = {"t": round(t, 1), "id": tid, "name": _oname(o, tid), "cost": cost, "cat": category(o),
                    "cancelled": False}
            production.append(item)
            if len(ints) > 1:
                pending[ints[1]] = item
            spend_bins[b] += cost
            spend[item["cat"]] += cost
            cash_out += cost
            if selection:
                prod = selection[0]
                producers[prod].append((t, (o["time"] if o else 10.0), tid))
                producer_types[prod][item["cat"]] += 1
        elif typ == 1048:
            ints = c.ints()
            it = pending.get(ints[0]) if ints else None
            if it and not it["cancelled"]:
                it["cancelled"] = True
                spend_bins[b] -= it["cost"]
                spend[it["cat"]] -= it["cost"]
                cash_out -= it["cost"]
        elif typ in CONSTRUCT:
            ints = c.ints()
            tid = ints[0] if ints else -1
            o = table.obj(tid)
            cost = o["cost"] if o else 0
            loc = c.first(6)
            item = {"t": round(t, 1), "id": tid, "name": _oname(o, tid), "cost": cost, "cat": category(o),
                    "x": round(loc[0]) if loc else None, "y": round(loc[1]) if loc else None}
            structures.append(item)
            spend_bins[b] += cost
            spend[item["cat"]] += cost
            cash_out += cost
        elif typ == 1045 and c.first(3) in builders:
            toggles += 1      # GLA worker switching between real and fake building menus
        elif typ == 1045:
            ints = c.ints()
            key = ints[0] if ints else None
            name, cost, disp = None, 0, None
            if key is not None and upg_offsets:
                name = _upgrade_name(table, key, upg_offsets, allowed_upgrades)
                if name and "CommandSet" in name:
                    toggles += 1      # a menu switch, not research
                    continue
                if name:
                    meta = table.upgrades.get(name, {})
                    cost = meta.get("cost", 0)
                    disp = meta.get("display")
            upgrades.append({"t": round(t, 1), "key": key, "name": disp or (_pretty_upgrade(name) if name else "Upgrade"),
                             "internal": name, "cost": cost})
            spend_bins[b] += cost
            spend["upgrades"] += cost
            cash_out += cost
        elif typ == 1044:
            ints = c.ints()
            key = ints[0] if ints else None
            name = None
            if key is not None and sci_b is not None:
                i = key - sci_b
                if 0 <= i < len(table.science_order):
                    name = table.science_order[i]
            disp = (table.sciences.get(name, {}) or {}).get("display") if name else None
            sciences.append({"t": round(t, 1), "key": key, "internal": name,
                             "name": disp or (_pretty_science(name) if name else "General promotion")})
        elif typ in POWERS:
            ints = c.ints()
            sp = table.special_powers.get(ints[0]) if ints else None
            powers.append({"t": round(t, 1), "id": ints[0] if ints else None,
                           "name": _pretty_power(sp["name"]) if sp else "Special power"})

    active_end = min(duration, (surrender_t if surrender_t is not None else duration))
    active_min = max(active_end, 30.0) / 60.0
    hk_total = hot["select"] + hot["add"] + hot["mouse_select"]
    # APM is about your hands, so it is per real minute (a sped-up skirmish packs more game time into it)
    apm = actions / active_min * speed if actions else 0.0
    eapm = eff / active_min * speed if eff else 0.0

    # cumulative spend series
    cum, run = [], 0.0
    for v in spend_bins:
        run += v
        cum.append(round(run))

    # production gaps: 45s+ windows without paying for anything while still in the game
    paid_times = sorted([p["t"] for p in production if not p["cancelled"]] + [s["t"] for s in structures] +
                        [u["t"] for u in upgrades])
    gaps = []
    prev = 0.0
    for tt in paid_times + [active_end]:
        if tt - prev >= 45 and prev >= 60:
            gaps.append({"from": round(prev, 1), "to": round(tt, 1), "len": round(tt - prev, 1)})
        prev = max(prev, tt)
    gap_total = sum(g["len"] for g in gaps)

    # main factory idle estimate: busiest army producer
    idle_s = None
    main = None
    if producers:
        army_prod = [(k, v) for k, v in producers.items() if producer_types[k]["army"] >= 3]
        if army_prod:
            main, items = max(army_prod, key=lambda kv: len(kv[1]))
            busy_until = None
            idle = 0.0
            for (tq, bt, _) in sorted(items):
                if busy_until is not None and tq > busy_until:
                    idle += tq - busy_until
                start = max(tq, busy_until or tq)
                busy_until = start + bt
            last_use = sorted(items)[-1][0]
            idle_s = round(idle, 1)
            del last_use

    first = {}

    def mark(key, cond_list):
        for it in cond_list:
            first.setdefault(key, it["t"])
            break
    mark("unit", [p for p in production if p["cat"] == "army"])
    mark("worker", [p for p in production if p["cat"] == "workers"])
    mark("economy", [s for s in structures if s["cat"] == "economy"])
    mark("production", [s for s in structures if s["cat"] == "production"])
    mark("power", [s for s in structures if s["cat"] == "power"])
    mark("tech", [s for s in structures if s["cat"] == "tech"])
    mark("defense", [s for s in structures if s["cat"] == "defense"])
    workers_3 = sum(1 for p in production if p["cat"] == "workers" and p["t"] <= 180 and not p["cancelled"])
    workers_6 = sum(1 for p in production if p["cat"] == "workers" and p["t"] <= 360 and not p["cancelled"])

    build_order = sorted(
        [{"t": p["t"], "kind": "unit", "name": p["name"], "cost": p["cost"], "cat": p["cat"], "id": p["id"]}
         for p in production if not p["cancelled"]] +
        [{"t": s["t"], "kind": "building", "name": s["name"], "cost": s["cost"], "cat": s["cat"], "id": s["id"]}
         for s in structures] +
        [{"t": u["t"], "kind": "upgrade", "name": u["name"], "cost": u["cost"], "cat": "upgrades"} for u in upgrades] +
        [{"t": s["t"], "kind": "promotion", "name": s["name"], "cost": 0, "cat": "promotion"} for s in sciences],
        key=lambda x: x["t"])

    army = Counter(p["name"] for p in production if p["cat"] == "army" and not p["cancelled"])
    power_short = _power_short(structures, table, pl, min(600.0, active_end))
    return {
        "actions": actions, "apm": round(apm, 1), "eapm": round(eapm, 1),
        "apm_series": [round(v * 60 / BIN_S * speed) for v in apm_bins],
        "eapm_series": [round(v * 60 / BIN_S * speed) for v in eapm_bins],
        "spend_series": cum, "spend_total": round(cash_out), "spend_rate": round(cash_out / active_min),
        "spend": {k: round(v) for k, v in spend.items() if v},
        "hotkeys": {"assign": hot["assign"], "select": hot["select"], "add": hot["add"], "mouse": hot["mouse_select"],
                    "groups": sorted(groups_used), "select_per_min": round(hot["select"] / active_min, 1),
                    "share": round((hot["select"] + hot["add"]) / hk_total, 3) if hk_total else 0.0},
        "attention": {"jumps_per_min": round(jumps / active_min, 1), "located": located},
        "production": production[:600], "structures": structures[:300], "upgrades": upgrades, "sciences": sciences,
        "powers": powers, "build_order": build_order[:40], "army": army.most_common(12),
        "units_built": sum(1 for p in production if not p["cancelled"]),
        "workers_3min": workers_3, "workers_6min": workers_6, "first": first,
        "gaps": gaps[:12], "gap_total": round(gap_total), "factory_idle_s": idle_s,
        "menu_toggles": toggles, "power_short_10": power_short,
        "surrender_t": round(surrender_t, 1) if surrender_t is not None else None,
        "last_action_t": round(last_action_t, 1), "active_s": round(active_end, 1),
    }


def _power_short(structures: list, table: Table, pl: dict, horizon: float) -> float | None:
    """Seconds without enough power before `horizon`, worked out from the build order.

    Every plant adds its power and every other building takes its share once it stands (order time
    plus build time). A replay doesn't record buildings lost in fights, so this is trustworthy for
    the opening and early middle game, which is where it's measured (the first ten minutes).
    None when this game version's data has no power figures.
    """
    if not any("energy" in o for o in list(table.objects.values())[:50]):
        return None
    start = 0.0
    t = table.template(pl["template"]) if pl.get("template") is not None and pl["template"] >= 0 else None
    if t and t.get("starting_building") in table.by_name:
        start = (table.obj(table.by_name[t["starting_building"]]) or {}).get("energy") or 0.0
    events = []
    for s in structures:
        o = table.obj(s["id"])
        e = (o or {}).get("energy") or 0
        if e:
            events.append((s["t"] + ((o or {}).get("time") or 0.0), e))
    events.sort()
    bal, prev, short = start, 0.0, 0.0
    for when, e in events:
        when = min(when, horizon)
        if bal < 0:
            short += when - prev
        bal += e
        prev = when
    if bal < 0 and horizon > prev:
        short += horizon - prev
    return round(short, 1)


def _results(players: list[dict], rep: Replay):
    """Who won. Quitting sends a self-destruct; newer builds send it for the winner too, on leaving.

    The first side to leave lost. If everyone left, the side that left last won, unless it had
    stopped giving orders well before the others (it was already wiped out and stayed to watch).
    """
    end = rep.duration_s
    for p in players:
        p["result"] = "unknown"
        disc = 0 <= p["slot"] < len(rep.discons) and rep.discons[p["slot"]]
        p["left_t"] = p.get("surrender_t") if p.get("surrender_t") is not None else (end if disc else None)
    active = [p for p in players if not p["observer"]]
    teams = defaultdict(list)
    for p in active:
        teams[p["team"] if p["team"] >= 0 else 100 + p["slot"]].append(p)
    if len(teams) < 2:
        return
    out_t, last_act = {}, {}
    for k, ps in teams.items():
        humans = [q for q in ps if q["kind"] == "human"]
        last_act[k] = max([q.get("last_action_t") or 0 for q in humans] or [end])
        if humans and all(q["left_t"] is not None for q in humans):
            out_t[k] = max(q["left_t"] for q in humans)
    if not out_t:
        return
    remaining = [k for k in teams if k not in out_t]
    winner = None
    if len(remaining) == 1:
        winner = remaining[0]
    elif not remaining:
        order = sorted(out_t, key=lambda k: out_t[k])
        cand = order[-1]
        others_last = max(last_act[k] for k in teams if k != cand)
        if last_act[cand] < others_last - 10:
            cand = max((k for k in teams if k != cand), key=lambda k: last_act[k])
        # Leaving within a second of each other says nothing about who won (checked against
        # GeneralsOnline's records), so the replay gives no answer then.
        if out_t[order[-1]] - out_t[order[-2]] >= 1.0 or cand != order[-1]:
            winner = cand
    for k, ps in teams.items():
        for q in ps:
            if winner is not None:
                q["result"] = "win" if k == winner else "loss"
            elif k in out_t:
                q["result"] = "loss"


def _oname(o: dict | None, tid: int) -> str:
    if not o:
        return f"Unit #{tid}"
    return o["display"] or _pretty(o["name"])


def _pretty(name: str) -> str:
    from .gamedata import prettify
    return prettify(name)


def _pretty_upgrade(name: str) -> str:
    n = name
    for p in ("Upgrade_", "SupW_", "Lazr_", "AirF_", "Tank_", "Infa_", "Nuke_", "Chem_", "Demo_", "Slth_", "Boss_"):
        n = n.replace(p, "")
    for side in ("America", "China", "GLA"):
        if n.startswith(side):
            n = n[len(side):]
    return _pretty(n)


def _pretty_science(name: str) -> str:
    n = name
    for p in ("Early_SCIENCE_", "SCIENCE_", "AirF_", "Lazr_", "SupW_", "Tank_", "Infa_", "Nuke_", "Chem_", "Demo_", "Slth_"):
        n = n.replace(p, "")
    n = n.rstrip("0123456789")
    return _pretty(n) or name


def _pretty_power(name: str) -> str:
    n = name
    for p in ("Superweapon", "SpecialPower", "SpecialAbility", "Early_", "AirF_", "Lazr_", "SupW_", "Tank_", "Infa_",
              "Nuke_", "Chem_", "Demo_", "Slth_", "Boss_"):
        n = n.replace(p, "")
    return _pretty(n) or name


def clock(t: float) -> str:
    return frame_to_clock(int(t * LOGIC_FPS))
