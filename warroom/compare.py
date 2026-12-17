"""Turn top players' numbers into advice: what they do on this map with this general, and where you
differ most. Every comparison names who it compares you with ("top Nuke General players on this
map, 34 games") and falls back to broader groups only when the narrow one has too few games.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .features import map_family

MIN_N = 12                  # games in a group before it says anything about a number
MIN_PLAYERS = 4             # and from this many different players: one player's habit isn't "top players agree"

# key: (label, kind, better, weight, theme, scope)
# scope "map": strategy and economy depend on the map and its starting money, so these are only ever
# compared with top players on the same map with the same money. scope "any": your hands (speed,
# control groups); compared on the same map when there's data, otherwise with top players anywhere.
# better "info": shown for context, never turned into an order (saving general points is a choice).
METRICS = {
    "spent_3": ("Money spent by 3:00", "money", "high", 2.0, "Faster opening", "map"),
    "spent_5": ("Money spent by 5:00", "money", "high", 3.0, "Spend faster", "map"),
    "spent_8": ("Money spent by 8:00", "money", "high", 3.0, "Spend faster", "map"),
    "spent_10": ("Money spent by 10:00", "money", "high", 2.0, "Spend faster", "map"),
    "t_supply2": ("Second supply building", "time", "low", 3.0, "Expand earlier", "map"),
    "t_supply3": ("Third supply building", "time", "low", 1.5, "Expand earlier", "map"),
    "supply_5": ("Supply buildings by 5:00", "count", "high", 2.0, "Expand earlier", "map"),
    "supply_10": ("Supply buildings by 10:00", "count", "high", 1.5, "Expand earlier", "map"),
    "w_3": ("Gatherers built by 3:00", "count", "high", 2.0, "More gatherers", "map"),
    "w_5": ("Gatherers built by 5:00", "count", "high", 2.5, "More gatherers", "map"),
    "t_rax": ("First barracks", "time", "low", 1.0, "Barracks timing", "map"),
    "rax_5": ("Barracks by 5:00", "count", "high", 1.5, "More barracks", "map"),
    "rax_10": ("Barracks by 10:00", "count", "high", 1.0, "More barracks", "map"),
    "t_fac": ("First war factory / arms dealer", "time", "low", 1.5, "Faster factory", "map"),
    "fac_5": ("War factories / arms dealers by 5:00", "count", "high", 1.5, "More factories", "map"),
    "fac_10": ("War factories / arms dealers by 10:00", "count", "high", 1.0, "More factories", "map"),
    "t_air": ("First airfield", "time", "low", 0.8, "Airfield timing", "map"),
    "air_10": ("Airfields by 10:00", "count", "high", 0.8, "More airfields", "map"),
    "t_prod2": ("Second production building", "time", "low", 1.5, "More production", "map"),
    "prod_5": ("Production buildings by 5:00", "count", "high", 2.0, "More production", "map"),
    "t_power1": ("First power plant", "time", "low", 1.0, "Power earlier", "map"),
    "power_5": ("Power plants by 5:00", "count", "high", 1.0, "More power", "map"),
    "power_short": ("Time short of power, first 10 minutes", "time", "low", 2.0, "Never run short of power", "map"),
    "t_unit1": ("First army unit", "time", "low", 1.0, "Army earlier", "map"),
    "army_5": ("Army units by 5:00", "count", "high", 1.5, "More army", "map"),
    "army_10": ("Army units by 10:00", "count", "high", 1.5, "More army", "map"),
    "t_tech": ("First advanced tech building", "time", "low", 0.8, "Tech timing", "map"),
    "t_upg1": ("First upgrade", "time", "low", 0.8, "Upgrades earlier", "map"),
    "t_promo1": ("First general point spent", "time", "low", 1.0, "General points", "map"),
    "promos_5": ("General points spent by 5:00", "count", "info", 0.0, "General points", "map"),
    "promos_10": ("General points spent by 10:00", "count", "info", 0.0, "General points", "map"),
    "gap_pct": ("Share of the game with nothing bought", "pct", "low", 2.0, "Never stop producing", "map"),
    "idle": ("Main factory standing idle", "time", "low", 1.5, "Keep your factory busy", "map"),
    # outcomes, from GeneralsOnline's end-of-match numbers (what the orders achieved)
    "income": ("Supplies collected per minute", "money", "high", 3.0, "Grow your income", "map"),
    "units_made_pm": ("Units made per minute", "num1", "high", 1.5, "More army", "map"),
    "lost_pm": ("Units lost per minute", "num1", "info", 0.0, "Trades", "map"),
    "kd": ("Units destroyed per unit lost", "num1", "info", 0.0, "Trades", "map"),
    "apm": ("Actions per minute", "num", "high", 1.0, "Faster hands", "any"),
    "hk": ("Selections made with control groups", "pct", "high", 1.0, "Use control groups", "any"),
}
ELITE = 1800                # the ranked ladder's best; preferred as the comparison for your ranked games
# A step counts as standard on a map only when top players there agree on it: most of them do it,
# within a window around their typical time. When they split (half save their general points, half
# don't), it's a choice, and nobody gets told to change it.
FIRM = 0.75


def _pct(vals: list, p: float):
    if not vals:
        return None
    k = (len(vals) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return round(vals[f] + (vals[c] - vals[f]) * (k - f), 2)


def build(games: dict) -> dict:
    """Benchmarks from top players' samples, grouped from narrow (map + general) to broad (faction)."""
    groups = defaultdict(list)
    names = defaultdict(Counter)
    for g in games.values():
        fam = g.get("family") or map_family(g.get("map"))
        for p in g.get("players", []):
            if not p.get("top"):
                continue
            f = p["f"]
            keys = _keys(fam, f.get("cash"), f.get("general"), f.get("side"), f.get("opp_side"))
            keys += _vs_keys(fam, f.get("cash"), f.get("general"), f.get("opp_general"))
            if (p.get("rating") or f.get("rating") or 0) >= ELITE:
                keys += ["E|" + k for k in keys]      # the same groups, ladder's best only
            for key in keys:
                groups[key].append(f)
                names[key][p["name"]] += 1
    out = {}
    for key, fs in groups.items():
        stats = {}
        for m, (_l, kind, better, *_rest) in METRICS.items():
            vals = [f.get(m) for f in fs]
            have = sorted(v for v in vals if isinstance(v, (int, float)))
            if not have:
                continue
            st = {"p10": _pct(have, 10), "p25": _pct(have, 25), "p50": _pct(have, 50), "p75": _pct(have, 75),
                  "p90": _pct(have, 90), "n": len(have), "present": round(len(have) / len(fs), 2)}
            if kind == "time" and better == "low":
                # how many of all their games did it by a little after the typical time
                window = st["p50"] + max(30.0, st["p50"] * 0.5)
                st["firm"] = round(sum(1 for v in have if v <= window) / len(fs), 2)
            stats[m] = st
        openings = Counter()
        for f in fs:
            seq = [n for n, _ in (f.get("opening") or [])[:6]]
            if seq:
                openings[" > ".join(seq)] += 1
        army = {ph: Counter() for ph in ("army_early", "army_mid", "army_late")}
        for f in fs:
            for ph in army:
                for unit, n in f.get(ph) or []:
                    army[ph][unit] += n
        upg_t = defaultdict(list)
        promo_order = Counter()
        for f in fs:
            first = {}
            for name, t in f.get("upgrades") or []:      # once per game: some upgrades are bought per unit
                if name and name != "Upgrade" and name not in first:
                    first[name] = t
            for name, t in first.items():
                upg_t[name].append(t)
            seq = [n for n, _ in (f.get("promos") or [])[:3] if n and n != "General promotion"]
            if seq:
                promo_order[" > ".join(seq)] += 1
        upgrades = sorted(((n, round(sorted(ts)[len(ts) // 2]), round(len(ts) / len(fs), 2)) for n, ts in upg_t.items()
                           if len(ts) >= max(3, len(fs) * 0.25)), key=lambda x: x[1])[:10]
        wins = sum(1 for f in fs if f.get("result") == "win")
        firsts = [f.get("t_promo1") for f in fs if (f.get("dur") or 0) >= 300]
        points = None
        if firsts:
            n = len(firsts)
            points = {"n": n, "right_away": round(sum(1 for t in firsts if t is not None and t <= 30) / n, 2),
                      "held": round(sum(1 for t in firsts if t is None or t > 180) / n, 2),
                      "by5": _pct(sorted(f.get("promos_5") for f in fs if f.get("promos_5") is not None), 50),
                      "by10": _pct(sorted(f.get("promos_10") for f in fs if f.get("promos_10") is not None), 50)}
        out[key] = {"n": len(fs), "wins": wins, "stats": stats, "np": len(names[key]),
                    "openings": openings.most_common(5), "army": {ph: c.most_common(8) for ph, c in army.items()},
                    "upgrades": upgrades, "promos": promo_order.most_common(3), "points": points,
                    "players": names[key].most_common(8),
                    "example": _example_opening(fs)}
    return out


def _example_opening(fs: list) -> list:
    """The typical timing of each early step, from the most common opening."""
    seqs = Counter(tuple(n for n, _ in (f.get("opening") or [])[:6]) for f in fs if f.get("opening"))
    if not seqs:
        return []
    best = seqs.most_common(1)[0][0]
    times = defaultdict(list)
    for f in fs:
        op = f.get("opening") or []
        if tuple(n for n, _ in op[:6]) == best:
            for i, (n, t) in enumerate(op[:8]):
                times[i].append((n, t))
    out = []
    for i in sorted(times):
        steps = times[i]
        name = Counter(n for n, _ in steps).most_common(1)[0][0]
        ts = sorted(t for n, t in steps if n == name)
        out.append([name, round(ts[len(ts) // 2])])
    return out


def _keys(fam, cash, general, side, opp_side) -> list[str]:
    """Groups a sample belongs to, narrowest first. Map groups include the starting money."""
    return [f"m|{fam}|{cash}|g|{general}|o|{opp_side}", f"m|{fam}|{cash}|g|{general}", f"m|{fam}|{cash}|s|{side}",
            f"g|{general}", f"s|{side}"]


def _vs_keys(fam, cash, general, opp_general) -> list[str]:
    """Matchup groups: a general against one opposing general on a map (for the matchup playbook)."""
    return [f"m|{fam}|{cash}|g|{general}|vg|{opp_general}"] if opp_general else []


def group_label(key: str, fam_names: dict) -> str:
    elite = key.startswith("E|")
    parts = key[2:].split("|") if elite else key.split("|")
    who = "top-rated (1,800+)" if elite else "top"
    if parts[0] == "m":
        fam = fam_names.get(parts[1], parts[1])
        if parts[3] == "g" and len(parts) > 5:
            return f"{who} {parts[4]} players on {fam} against {parts[6]}"
        return f"{who} {parts[4]} players on {fam}"
    return f"{who} {parts[1]} players (all maps)"


def choose(bench: dict, family: str, cash, general: str | None, side: str | None, opp_side: str | None, metric: str,
           elite: bool = False):
    """The narrowest group with enough games for this number. Map-dependent numbers are only ever
    compared on the same map with the same starting money. With `elite` (your ranked games), the
    ladder's 1,800+ players are tried first at each level."""
    keys = _keys(family, cash, general, side, opp_side)
    if METRICS[metric][5] == "map":
        keys = keys[:3]
    order = [k2 for k in keys for k2 in (("E|" + k, k) if elite else (k,))]
    for key in order:
        b = bench.get(key)
        if b and metric in b["stats"] and b["stats"][metric]["n"] >= MIN_N and b.get("np", 0) >= MIN_PLAYERS:
            return key, b
    return None, None


def fmt(kind: str, v) -> str:
    if v is None:
        return "–"
    if kind == "num1":
        return f"{v:.1f}"
    if kind == "time":
        v = int(round(v))
        return f"{v // 60}:{v % 60:02d}"
    if kind == "money":
        return f"${int(round(v)):,}"
    if kind == "pct":
        return f"{round(v * 100)}%"
    if kind == "count":
        return f"{v:g}" if isinstance(v, float) else str(v)
    return f"{round(v)}"


def compare(f: dict, family: str, bench: dict, fam_names: dict, dur: float | None = None, elite: bool = False) -> dict:
    """Your numbers against top players', worst gaps first."""
    if dur is not None and dur < 240:
        return {"rows": [], "insights": [], "short": True}      # nothing to learn from a game this short
    rows, insights = [], []
    general, side, opp = f.get("general"), f.get("side"), f.get("opp_side")
    for m, (label, kind, better, weight, short, _scope) in METRICS.items():
        key, b = choose(bench, family, f.get("cash"), general, side, opp, m, elite)
        if not b:
            continue
        s = b["stats"][m]
        v = f.get(m)
        row = {"metric": m, "label": label, "kind": kind, "you": v, "you_txt": fmt(kind, v), "p25": s["p25"], "p50": s["p50"],
               "p75": s["p75"], "p10": s.get("p10"), "p90": s.get("p90"),
               "txt": f"{fmt(kind, s['p50'])}", "range": f"{fmt(kind, s['p25'])}–{fmt(kind, s['p75'])}",
               "group": group_label(key, fam_names), "n": s["n"], "verdict": "ok", "info": better == "info"}
        sev = 0.0
        p10, p90 = s.get("p10", s["p25"]), s.get("p90", s["p75"])
        spread = max((p90 or 0) - (p10 or 0), {"time": 20, "money": 500, "count": 1, "pct": 0.07, "num": 15, "num1": 0.3}[kind])
        if better == "info":
            pass
        elif kind == "time" and better == "low":
            firm = s.get("firm", 1.0) >= FIRM            # do top players here agree on this step?
            if v is None:
                # never did it: only a gap when nearly all top players here do, the game lasted long enough, and
                # War Room read this game's replay (a match known only from the server says nothing about it)
                if (firm and s["present"] >= 0.85 and dur and dur > (p90 or 0) + 30 and m not in ("power_short", "idle")
                        and "opening" in f):
                    sev = 1.5
                    row["verdict"] = "missing"
            elif v > p90 and firm:
                sev = (v - s["p50"]) / spread
                row["verdict"] = "behind"            # slower than 9 in 10 of their games
            elif v > p90:
                row["verdict"] = "varies"            # they split on this one: your choice, not a gap
            elif v > s["p75"] and firm:
                row["verdict"] = "slower"            # slower than 3 in 4: room to grow, not an order
            elif v < s["p25"]:
                row["verdict"] = "ahead"
        elif v is not None:
            if better == "high" and v < p10:
                sev = (s["p50"] - v) / spread
                row["verdict"] = "behind"            # less than 9 in 10 of their games
            elif better == "low" and v > p90:
                sev = (v - s["p50"]) / spread
                row["verdict"] = "behind"
            elif (better == "high" and v < s["p25"]) or (better == "low" and v > s["p75"]):
                row["verdict"] = "slower"
            elif (better == "high" and v > s["p75"]) or (better == "low" and v < s["p25"]):
                row["verdict"] = "ahead"
        if row["verdict"] in ("behind", "ahead", "slower") and v is not None and not _matters(kind, v, s["p50"]):
            sev = 0.0                       # a real but small difference isn't worth an order
            row["verdict"] = "ok"
        row["severity"] = round(sev * weight, 2)
        rows.append(row)
        if sev >= 0.5:
            insights.append(_say(row, short))
    insights.sort(key=lambda x: -x["severity"])
    # one insight per theme ("Spend faster" once, the worst of its numbers)
    seen, top = set(), []
    for it in insights:
        if it["theme"] in seen:
            continue
        seen.add(it["theme"])
        top.append(it)
    return {"rows": rows, "insights": top[:6]}


def _matters(kind: str, v, ref) -> bool:
    """Is the difference big enough to act on? (15 s and a quarter of the time, 10% of the money,
    a whole building or unit, 7 points, 15% of the speed)"""
    if ref is None:
        return True
    d = abs(v - ref)
    return {"time": d >= max(15, abs(ref) * 0.25), "money": d >= max(500, abs(ref) * 0.10), "count": d >= 1,
            "pct": d >= 0.07, "num": d >= max(15, abs(ref) * 0.15), "num1": d >= max(0.3, abs(ref) * 0.15)}.get(kind, True)


def _say(row: dict, theme: str) -> dict:
    who = row["group"]
    k, m = row["kind"], row["metric"]
    p50 = fmt(k, row["p50"])
    you = row["you_txt"]
    label = row["label"]
    if row["verdict"] == "missing":
        text = f"{label}: 9 in 10 {who} have one by {fmt(k, row['p90'])}; you never built one."
    elif k == "time":
        text = f"{label}: {who} {p50}, and 9 in 10 by {fmt(k, row['p90'])}; you {you}."
    elif k in ("count", "money", "num", "num1") and row.get("p10") is not None:
        text = f"{label}: {who} {p50}, and 9 in 10 at least {fmt(k, row['p10'])}; you {you}."
    else:
        text = f"{label}: {who} {p50} (most of them {row['range']}); you {you}."
    advice = {
        "spent_3": "Your opening is slow. Keep your first builder busy and queue gatherers non-stop.",
        "spent_5": "Money in the bank does nothing. Add production and keep every factory queued.",
        "spent_8": "You fall behind in the middle game. More production buildings and fewer pauses between orders.",
        "spent_10": "By ten minutes the gap is big. Spend every time your money passes $1,000.",
        "t_supply2": "Take your second supply source earlier; it pays for itself within two minutes.",
        "t_supply3": "Take your third supply source earlier.",
        "supply_5": "Claim more supply sources in the first five minutes.",
        "supply_10": "Keep expanding: claim more supply sources by ten minutes.",
        "rax_5": "Add barracks: on this map top players run more than one.",
        "rax_10": "Add barracks: on this map top players run more than one.",
        "fac_5": "Add a second factory sooner on this map.",
        "fac_10": "Add factories: one can't spend what this map pays.",
        "air_10": "More airfields, if you play air.",
        "power_5": "More power plants early on this map.",
        "w_3": "Queue gatherers continuously from the start.",
        "w_5": "Keep adding gatherers until every supply source is saturated.",
        "prod_5": "Add a second production building sooner; one factory can't spend your income.",
        "t_prod2": "Add a second production building sooner.",
        "t_fac": "Get your vehicle factory up sooner.",
        "t_rax": "Barracks earlier, for early infantry and capturing.",
        "t_air": "Airfield earlier, if your general relies on air.",
        "t_power1": "Power plant earlier, before buildings that need it.",
        "power_short": "Build the next power plant before the building that needs it; low power slows everything.",
        "t_unit1": "Start your army earlier.",
        "army_5": "More units early to hold the map.",
        "army_10": "More units by ten minutes.",
        "t_tech": "Tech up a little earlier.",
        "t_promo1": "On this map top players spend the first general point right away.",
        "t_upg1": "Start your key upgrades earlier.",
        "income": "Your economy is the gap: more gatherers and supply sources early, and keep them collecting.",
        "units_made_pm": "Turn income into units continuously: more production buildings, always queued.",
        "gap_pct": "Avoid long stretches without buying anything; queue the next thing before the last finishes.",
        "idle": "Your main factory sat idle; queue several units at once.",
        "apm": "More actions per minute, mostly by using hotkeys for building and producing.",
        "hk": "Put your army and factories on number keys and select with the keys.",
    }.get(m, "")
    return {"theme": theme, "metric": m, "title": theme, "label": label, "text": text, "advice": advice,
            "severity": row["severity"], "you": row["you_txt"], "pros": p50, "group": who}


GAP_SHARE = 0.25           # behind 9 in 10 top players in at least 1 of 4 games: work on it
ROOM_SHARE = 0.2           # slower than 3 in 4 of them in 1 of 5 games: room to grow (information, not an order)
STRENGTH_SHARE = 0.4       # ahead of them this often: something you already do better


def habits(user_feats: list[tuple[str, dict]], bench: dict, fam_names: dict, strengths: bool = False):
    """Your typical game against top players on the same map: clear gaps that repeat, softer room to
    grow, and (on request) what you already do better than them."""
    tally = defaultdict(lambda: {"n": 0, "behind": 0, "slower": 0, "ahead": 0, "sev": 0.0,
                                 "examples": [], "soft": [], "good": []})
    for item in user_feats:
        fam, f = item[0], item[1]
        elite = bool(item[2]) if len(item) > 2 else False
        res = compare(f, fam, bench, fam_names, f.get("dur"), elite)
        for r in res["rows"]:
            if r.get("info"):
                continue
            t = tally[r["metric"]]
            t["n"] += 1
            ex = {"map": fam_names.get(fam, fam), "general": f.get("general"),
                  "you": "never" if r["verdict"] == "missing" else r["you_txt"], "pros": r["txt"], "group": r["group"]}
            if r["verdict"] in ("behind", "missing"):
                t["behind"] += 1
                t["sev"] += r["severity"]
                if len(t["examples"]) < 3:
                    t["examples"].append(ex)
            if r["verdict"] in ("behind", "missing", "slower"):
                t["slower"] += 1
                if len(t["soft"]) < 3:
                    t["soft"].append(ex)
            elif r["verdict"] == "ahead":
                t["ahead"] += 1
                if len(t["good"]) < 2:
                    t["good"].append(ex)
    gaps, room, good = [], [], []
    for m, t in tally.items():
        if t["n"] < 5:
            continue
        label, kind, better, weight, theme, _scope = METRICS[m]
        row = {"metric": m, "label": label, "theme": theme, "games": t["n"]}
        if t["behind"] / t["n"] >= GAP_SHARE:
            gaps.append(row | {"share": round(t["behind"] / t["n"], 2), "weight": round(t["sev"] / max(1, t["behind"]), 2),
                               "examples": t["examples"]})
        elif t["slower"] / t["n"] >= ROOM_SHARE:
            room.append(row | {"share": round(t["slower"] / t["n"], 2), "examples": t["soft"]})
        if t["ahead"] / t["n"] >= STRENGTH_SHARE:
            good.append(row | {"share": round(t["ahead"] / t["n"], 2), "examples": t["good"]})
    gaps.sort(key=lambda x: -(x["share"] * min(x["weight"], 4)))
    room.sort(key=lambda x: -x["share"])
    good.sort(key=lambda x: -x["share"])
    return (gaps[:8], room[:6], good[:6]) if strengths else gaps[:8]
