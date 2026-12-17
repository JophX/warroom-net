"""Why you lose, and how your ranked play is going: patterns across your games, each backed by its own
numbers and sample size.

Rows come from two places: games War Room has the replay for (every measurement in features.py) and
GeneralsOnline matches it only knows from the server (result, generals, map, and the end-of-match
numbers: income, units made and lost). Ranked 1v1 games are the default focus.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .compare import METRICS, _matters, fmt
from .features import map_family
from .online import GENERAL_INFO, general_name

SHORT_GAME_S = 480
# things decided in the first five minutes: different here between wins and losses points at a cause,
# not a consequence (after a lost fight everything shrinks)
# Counts and money by a point in the game, not the time of one building: when a single building
# comes is part of a build order (see the Build orders page), not a number to chase on its own.
EARLY = ["w_3", "w_5", "spent_3", "spent_5", "prod_5", "rax_5", "fac_5", "army_5", "supply_5", "apm", "hk"]
OUTCOME = ["income", "units_made_pm", "lost_pm", "kd"]


def game_rows(library, online, scope: str = "ranked") -> list[dict]:
    """Your games as rows for the analyses below, newest first."""
    rows, linked = [], set()
    for s in library.list(with_results_only=False):
        if not s.get("me") or s.get("result") not in ("win", "loss"):
            continue
        mid = s.get("match_id")
        if mid:
            linked.add(int(mid))
        if scope == "ranked" and not s.get("ranked"):
            continue
        if scope in ("ranked", "1v1") and s.get("mode") != "1v1":
            continue
        f = dict(s.get("feat") or {})
        if mid and online:
            f.update(online.outcome_for(mid))
        opp = (s.get("opponents") or [{}])[0]
        rows.append({"match_id": mid, "played_at": s.get("played_at"), "map": s.get("map"), "family": s.get("family"),
                     "general": s["me"].get("general"), "side": s["me"].get("side"), "opp_general": opp.get("general"),
                     "opp_side": opp.get("side"), "result": s["result"], "dur": s.get("duration_s") or 0,
                     "ranked": bool(s.get("ranked")), "f": f, "replay": True, "id": s.get("id")})
    if online:
        ids = set(online.account_ids())
        for mid, m in list(online.matches.items()):
            if int(mid) in linked:
                continue
            if scope == "ranked" and not m.get("ranked"):
                continue
            if scope in ("ranked", "1v1") and (m.get("type") or "").strip() != "1v1":
                continue
            me = next((p for p in m.get("players", []) if p["id"] in ids), None)
            opp = next((p for p in m.get("players", []) if p["id"] not in ids and p.get("team") != (me or {}).get("team")), None)
            if not me or me.get("won") is None:
                continue
            g = general_name(me.get("general"))
            og = general_name(opp.get("general")) if opp else None
            f = online.outcome_for(mid, pid=me["id"])
            d = m.get("details") or {}
            f.update(general=g, side=GENERAL_INFO.get(g, ("", ""))[1] or None, cash=d.get("start_cash") or 10000,
                     opp_general=og, opp_side=GENERAL_INFO.get(og, ("", ""))[1] or None, dur=m.get("duration_s"))
            rows.append({"match_id": int(mid), "played_at": m.get("end_utc"), "map": m.get("map"),
                         "family": map_family(m.get("map")), "general": g or me.get("general"), "side": f["side"],
                         "opp_general": og or (opp or {}).get("general"), "opp_side": f["opp_side"],
                         "result": "win" if me["won"] else "loss", "dur": m.get("duration_s") or 0,
                         "ranked": bool(m.get("ranked")), "f": f, "replay": False, "id": None})
    rows.sort(key=lambda r: r.get("played_at") or "", reverse=True)
    return rows


def _rate(w: int, n: int) -> tuple[float, float, float]:
    """Win rate with a 90% Wilson interval, so small samples aren't read as patterns."""
    if not n:
        return 0.0, 0.0, 1.0
    p, z = w / n, 1.645
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, mid - half), min(1.0, mid + half)


def _record(rows, key) -> list[dict]:
    c = defaultdict(lambda: [0, 0])
    for r in rows:
        k = r.get(key)
        if k:
            c[k][0 if r["result"] == "win" else 1] += 1
    out = []
    for k, (w, l) in c.items():
        p, lo, hi = _rate(w, w + l)
        out.append({"name": k, "wins": w, "losses": l, "games": w + l, "rate": round(p, 3), "low": round(lo, 3), "high": round(hi, 3)})
    return sorted(out, key=lambda x: -x["games"])


def _median(vals):
    vals = sorted(vals)
    return vals[len(vals) // 2] if vals else None


def why_you_lose(rows: list[dict]) -> dict:
    """What separates your wins from your losses, strongest patterns first."""
    wins = [r for r in rows if r["result"] == "win"]
    losses = [r for r in rows if r["result"] == "loss"]
    n = len(wins) + len(losses)
    out = {"games": n, "wins": len(wins), "losses": len(losses), "findings": []}
    if n < 20:
        return out
    base, _, _ = _rate(len(wins), n)
    F = out["findings"]

    # 1. who you play and who you play against: groups clearly below your usual rate
    for key, what in (("side", "as {}"), ("general", "as {}"), ("opp_side", "against {}"), ("opp_general", "against {}"),
                      ("map", "on {}")):
        for g in _record(rows, key):
            if g["games"] >= 15 and g["high"] < base - 0.02:
                F.append({"kind": "record", "weight": (base - g["rate"]) * math.sqrt(g["games"]),
                          "title": f"You win {round(g['rate'] * 100)}% {what.format(g['name'])}",
                          "text": f"{g['wins']} won, {g['losses']} lost, against {round(base * 100)}% in all your ranked games.",
                          "group": key, "name": g["name"]})

    # 2. games that end early: rushes you don't survive
    short_l = [r for r in losses if 0 < r["dur"] < SHORT_GAME_S]
    short_w = [r for r in wins if 0 < r["dur"] < SHORT_GAME_S]
    if len(losses) >= 15:
        by_opp = Counter(r["opp_general"] for r in short_l if r["opp_general"])
        all_opp = Counter(r["opp_general"] for r in losses if r["opp_general"])
        worst = [(o, k) for o, k in by_opp.items() if k >= 6 and k / all_opp[o] >= 0.6]
        share_l = len(short_l) / len(losses)
        share_w = len(short_w) / max(1, len(wins))
        if share_l - share_w >= 0.1:
            F.append({"kind": "early", "weight": (share_l - share_w) * math.sqrt(len(losses)) * 2,
                      "title": f"{round(share_l * 100)}% of your losses are over before 8:00",
                      "text": f"Only {round(share_w * 100)}% of your wins end that early, so early attacks beat you more than "
                              f"you beat others with them." + (" Mostly against " + ", ".join(f"{o} ({k} of {all_opp[o]} losses)" for o, k in sorted(worst, key=lambda x: -x[1])[:3]) + "." if worst else "")})

    # 3. what's different in the first five minutes of games you lose (same faction, so economies compare)
    for side in ("USA", "China", "GLA"):
        w = [r for r in wins if r["side"] == side and r["replay"]]
        l = [r for r in losses if r["side"] == side and r["replay"]]
        if len(w) < 10 or len(l) < 10:
            continue
        diffs = []
        for m in EARLY:
            label, kind, better, *_ = METRICS[m]
            vw = [r["f"].get(m) for r in w if isinstance(r["f"].get(m), (int, float))]
            vl = [r["f"].get(m) for r in l if isinstance(r["f"].get(m), (int, float))]
            if len(vw) < 8 or len(vl) < 8 or better == "info":
                continue
            allv = sorted(vw + vl)
            spread = (allv[3 * len(allv) // 4] - allv[len(allv) // 4]) or (abs(_median(allv) or 0) * 0.2) or 1
            mw, ml = _median(vw), _median(vl)
            effect = (mw - ml) / spread if better == "high" else (ml - mw) / spread
            if effect >= 0.35 and _matters(kind, ml, mw):
                diffs.append((effect, m, label, kind, mw, ml))
        diffs.sort(reverse=True)
        if diffs:
            parts = [f"{label.lower()}: {fmt(kind, ml)} instead of {fmt(kind, mw)}" for _, m, label, kind, mw, ml in diffs[:3]]
            F.append({"kind": "early_diff", "weight": diffs[0][0] * math.sqrt(min(len(w), len(l))),
                      "title": f"As {side}, your losses start differently",
                      "text": f"In the {len(l)} {side} games you lost compared with the {len(w)} you won: " + "; ".join(parts) + ".",
                      "side": side, "metrics": [d[1] for d in diffs[:3]]})

    # 4. what the games look like when they're lost (consequences as much as causes; context only)
    iw = [r["f"]["income"] for r in wins if r["f"].get("income")]
    il = [r["f"]["income"] for r in losses if r["f"].get("income")]
    if len(iw) >= 10 and len(il) >= 10:
        mw, ml = _median(iw), _median(il)
        if mw and (mw - ml) / mw >= 0.12:
            F.append({"kind": "income", "weight": 0.5,
                      "title": f"Your income is {round((mw - ml) / mw * 100)}% lower in games you lose",
                      "text": f"${ml:,.0f} a minute in losses against ${mw:,.0f} in wins (GeneralsOnline's end-of-match numbers, "
                              f"{len(il)} losses, {len(iw)} wins)."})
    F.sort(key=lambda x: -x["weight"])
    out["findings"] = F[:8]
    return out


def ranked_overview(rows: list[dict], online) -> dict:
    """Record by map, general and opponent, and your rating over time."""
    trend = []
    if online:
        ids = set(online.account_ids())
        for m in online.matches.values():
            if not m.get("ranked"):
                continue
            d = m.get("details") or {}
            mine = next((p for p in d.get("players", []) if p.get("id") in ids), None)
            r_after = (mine or {}).get("rating_after")
            if r_after is None:
                me = next((p for p in m.get("players", []) if p["id"] in ids), None)
                if me and me.get("rating") is not None and me.get("elo") is not None:
                    r_after = me["rating"] + me["elo"]
            if r_after:
                trend.append([m.get("end_utc"), r_after])
    trend.sort()
    wins = sum(1 for r in rows if r["result"] == "win")
    short = [r for r in rows if 0 < r["dur"] < SHORT_GAME_S]
    return {"games": len(rows), "wins": wins, "losses": len(rows) - wins,
            "rate": round(wins / len(rows), 3) if rows else None,
            "short_share": round(len(short) / len(rows), 3) if rows else None,
            "by_map": _record(rows, "map")[:15], "by_general": _record(rows, "general"), "by_side": _record(rows, "side"),
            "by_opp": _record(rows, "opp_general"), "trend": trend[-400:],
            "rating": trend[-1][1] if trend else None}
