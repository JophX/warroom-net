"""The extraction index of the USA v USA CXN games (bot.fetch_uvu), and who counts as a good player.

    python -m bot.uvu_index

A player is `top` when in the top 22% of all players by TrueSkill mu - 3 sigma (AlphaStar's share; ratings from every
stored 1v1 result, because CXN games are unranked), or rated Good by the user; rated Bad takes them out. Run after the
user changes ratings: `tops` in index.json is what training uses. Games of other game data (ini) are left out.
"""
import collections
import glob
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from warroom.replay import read_header  # noqa: E402

DATA = r"C:\WarRoomBot\data\uvu_cxn"
INI = "81fb5632"
TOP_SHARE = 0.22
SOURCES = [r"C:\WarRoomBot\wrdata\pros\maps\*.json", r"C:\WarRoomBot\wrdata\builds\lists\*.json", r"C:\WarRoomBot\data\strata_3oils.json"]


def skill():
    import trueskill
    rows = {}
    for pat in SOURCES:
        for f in glob.glob(pat):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for r in d.get("rows", []) if isinstance(d, dict) else d if isinstance(d, list) else []:
                if isinstance(r, dict) and r.get("id"):
                    rows.setdefault(r["id"], r)
    games = [r for r in rows.values() if r.get("type") == "1v1" and not r.get("invalid") and (r.get("duration_s") or 0) >= 180
             and len(r.get("players") or []) == 2 and bool(r["players"][0].get("won")) != bool(r["players"][1].get("won"))]
    games.sort(key=lambda r: r.get("end_utc") or "")
    env, s, n, name = trueskill.TrueSkill(draw_probability=0), {}, collections.Counter(), {}
    for r in games:
        a, b = r["players"] if r["players"][0].get("won") else r["players"][::-1]
        s[a["id"]], s[b["id"]] = env.rate_1vs1(s.get(a["id"], env.create_rating()), s.get(b["id"], env.create_rating()))
        for p in (a, b):
            n[p["id"]] += 1
            name[p["id"]] = p["name"]
    out = {str(i): {"name": name[i], "mu": round(v.mu, 2), "sigma": round(v.sigma, 2), "low": round(v.mu - 3 * v.sigma, 2), "games": n[i]}
           for i, v in s.items()}
    json.dump(out, open(os.path.join(DATA, "skill.json"), "w", encoding="utf-8"))
    return out


def main():
    k = skill()
    lows = sorted((v["low"] for v in k.values()), reverse=True)
    cut = lows[int(len(lows) * TOP_SHARE)]
    try:
        user = json.load(open(os.path.join(DATA, "ratings.json"), encoding="utf-8"))
    except (OSError, ValueError):
        user = {}

    def top(pid):
        r = user.get(str(pid), {}).get("rating")
        return r == "good" or (r != "bad" and k.get(str(pid), {}).get("low", -99) >= cut)

    games, tops, skipped = {}, [], collections.Counter()
    for r in json.load(open(os.path.join(DATA, "manifest.json"), encoding="utf-8")):
        f = os.path.join(DATA, "replays", f"{r['id']}.rep.gz")
        if not os.path.isfile(f):
            skipped["no replay"] += 1
            continue
        h = read_header(f, gzip.open(f, "rb").read())
        if not h.version_key.endswith(INI):
            skipped["other game data"] += 1
            continue
        if h.start_cash != 10000:       # the bot plays and is tested at the default start money
            skipped["other start money"] += 1
            continue
        slots = {s.name.casefold(): s.index for s in h.slots if s.occupied}
        ps = []
        for p in r["players"]:
            slot = slots.get(p["name"].casefold())
            if slot is None:
                break
            ps.append({"id": p["id"], "name": p["name"], "slot": slot, "side": "USA", "general": p.get("general"),
                       "won": p.get("won"), "top": top(p["id"])})
            if ps[-1]["top"]:
                tops.append(f"{r['id']}_{slot}")
        if len(ps) != 2:
            skipped["name not in the replay"] += 1
            continue
        games[str(r["id"])] = {"id": r["id"], "map": r["map"], "date": r.get("end_utc"), "dur": r.get("duration_s"),
                               "version": h.version_key, "cash": h.start_cash, "players": ps}
    json.dump({"games": games, "tops": tops}, open(os.path.join(DATA, "index.json"), "w", encoding="utf-8"))
    print(f"{len(games)} games, skipped {dict(skipped)}, by map {dict(collections.Counter(g['map'] for g in games.values()))}, "
          f"top entries {len(tops)} of {2 * len(games)}, cash {dict(collections.Counter(g['cash'] for g in games.values()))}, "
          f"by build {dict(collections.Counter(g['version'][:8] for g in games.values()))}, skill cut {cut}", flush=True)


if __name__ == "__main__":
    main()
