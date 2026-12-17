"""Watch a player's USA v USA games and rate the player, on this PC only.

    python -m bot.rate_players

Opens a page on 127.0.0.1 listing the players with 3 or more games. Watch opens that game in War Room's own trainer
(never GeneralsOnline: it refuses while GeneralsOnline runs). Ratings save to C:\\WarRoomBot\\data\\uvu_cxn\\ratings.json.
"""
import collections
import gzip
import html
import json
import os
import subprocess
import sys
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder  # noqa: E402
from warroom.replay import read_header  # noqa: E402

DATA = r"C:\WarRoomBot\data\uvu_cxn"
RATINGS = os.path.join(DATA, "ratings.json")
EXE = os.environ.get("WARROOM_TRAINER_EXE", "WarRoomTrainer_new.exe")    # the build the demo film replayed pros with
PORT = 8765
THREE_OILS = "!1v1 cxn 3 oils"
CURRENT_INI = 2180732466    # the game data of every replay since 28 Aug
TOP_SHARE = 0.22            # AlphaStar's cut: the top 22% of players (here by TrueSkill mu - 3 sigma, skill.json)
open_game = None


def load():
    rows = json.load(open(os.path.join(DATA, "manifest.json"), encoding="utf-8"))
    try:
        auto = {p["id"] for p in json.load(open(os.path.join(DATA, "auto_good.json"), encoding="utf-8"))}
    except OSError:
        auto = set()
    skill = json.load(open(os.path.join(DATA, "skill.json"), encoding="utf-8"))
    lows = sorted((v["low"] for v in skill.values()), reverse=True)
    cut = lows[int(len(lows) * TOP_SHARE)]
    games, names, kept = collections.defaultdict(list), {}, {}
    for r in rows:
        f = os.path.join(DATA, "replays", f"{r['id']}.rep.gz")
        if not os.path.isfile(f) or read_header("x", gzip.open(f, "rb").read()).ini_crc != CURRENT_INI:
            continue        # other game data: the trainer reports a mismatch on these
        for p in r["players"]:
            other = next(o for o in r["players"] if o is not p)
            games[p["id"]].append({"mid": r["id"], "map": r["map"], "s": r.get("duration_s") or 0, "won": p.get("won"),
                                   "opp": other["name"], "general": p.get("general"), "date": (r.get("end_utc") or "")[:10]})
            names[p["id"]] = p["name"]
    for g in games.values():
        g.sort(key=lambda x: (x["map"] != THREE_OILS, -x["s"]))
    players = [{"id": i, "name": names[i], "games": g, "skill": skill[str(i)]["low"], "in": skill[str(i)]["low"] >= cut,
                "mu": skill[str(i)]["mu"], "all": skill[str(i)]["games"]}
               for i, g in sorted(games.items(), key=lambda kv: -len(kv[1])) if i not in auto]
    players = [p for p in players if len(p["games"]) >= 3 or not p["in"]]       # everyone left out, for the user to check
    players.sort(key=lambda p: (p["in"], -len(p["games"])))
    return {r["id"]: r for r in rows}, players


ROWS, PLAYERS = load()


def ratings():
    try:
        return json.load(open(RATINGS, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def rate(pid, value):
    d = ratings()
    name = next(p["name"] for p in PLAYERS if p["id"] == pid)
    if value:
        d[str(pid)] = {"rating": value, "name": name}
    else:
        d.pop(str(pid), None)
    tmp = RATINGS + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, RATINGS)


def watch(mid):
    """Open one game in the trainer, closing the one this page opened before."""
    global open_game
    if ladder.user_playing():
        return "GeneralsOnline is open, so nothing was started. Close it first."
    src = os.path.join(DATA, "replays", f"{mid}.rep.gz")
    if os.path.isfile(src):
        with gzip.open(src, "rb") as f:
            data = f.read()
    else:
        q = urllib.request.Request(ROWS[mid]["replay_url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(q, timeout=60) as s:
            data = s.read()
    if open_game and open_game.poll() is None:
        open_game.terminate()
        open_game.wait(timeout=10)
    folder = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "rate.rep"), "wb") as f:
        f.write(data)
    open_game = subprocess.Popen([os.path.join(ladder.TRAINER, EXE), "-nologo", "-win", "-xres", "1280", "-yres", "720",
                                  "-replay", "warroom\\rate.rep"], cwd=ladder.TRAINER)
    return "Opening the game in the trainer."


def page():
    done = ratings()
    tot = sum(len(p["games"]) for p in PLAYERS)
    cov = sum(len(p["games"]) for p in PLAYERS if str(p["id"]) in done)
    out = []
    for p in PLAYERS:
        cur = done.get(str(p["id"]), {}).get("rating")
        won = sum(bool(g["won"]) for g in p["games"])
        btn = "".join(f'<button class="{v}" aria-pressed="{"true" if cur == v else "false"}" onclick="rate({p["id"]},\'{v}\',this)">{t}</button>'
                      for v, t in (("good", "Good"), ("okay", "Okay"), ("bad", "Bad")))
        gs = "".join(
            f'<tr><td><button onclick="watch({g["mid"]})">Watch</button></td><td>{"Won" if g["won"] else "Lost"}</td>'
            f'<td>{g["s"] // 60}:{g["s"] % 60:02d}</td><td>vs {html.escape(g["opp"])}</td><td>{html.escape(g["general"] or "")}</td>'
            f'<td>{html.escape(g["map"])}</td><td>{g["date"]}</td></tr>' for g in p["games"])
        out.append(f'<details data-rated="{"1" if cur else "0"}"><summary><span class="name">{html.escape(p["name"])}</span>'
                   f'<span class="meta">{"auto: in" if p["in"] else "auto: out"}, {"best guess " + format(p["mu"], ".0f") + ", " if not p["in"] else ""}{len(p["games"])} USA games, {won} won, {len({g["opp"] for g in p["games"]})} opponents, {p["all"]} games in all</span><span class="btns">{btn}</span></summary>'
                   f'<div class="scroll"><table>{gs}</table></div></details>')
    return HTML.replace("__LIST__", "".join(out)).replace("__DONE__", str(len(done))).replace("__N__", str(len(PLAYERS))) \
        .replace("__COV__", str(round(100 * cov / max(tot, 1))))


HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rate Players</title><style>
:root{--bg:#15161a;--panel:#1d1f24;--ink:#e9e8e3;--mute:#a2a4aa;--line:#34363d;--good:#2f8a52;--okay:#a97c14;--bad:#c2483c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:20px 16px 60px}h1{font-size:24px;margin:0 0 4px}p{margin:4px 0;color:var(--mute)}
.bar{position:sticky;top:0;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);z-index:2}#status{min-height:22px;font-weight:600}
details{border-bottom:1px solid var(--line)}summary{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:9px 0;cursor:pointer}
.name{font-weight:600;flex:1;min-width:160px;overflow-wrap:anywhere}.meta{color:var(--mute);font-size:14px}.btns{display:flex;gap:6px}
button{font:inherit;font-size:14px;padding:6px 10px;min-height:36px;background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:6px;cursor:pointer}
button[aria-pressed="true"].good{background:var(--good)}button[aria-pressed="true"].okay{background:var(--okay)}button[aria-pressed="true"].bad{background:var(--bad)}
.scroll{overflow-x:auto}table{border-collapse:collapse;margin:0 0 10px;font-size:14px}td{padding:3px 12px 3px 0;white-space:nowrap}
</style></head><body><main><h1>Rate the players</h1><p>Every player is marked in or out from who they beat, which cannot see how they play. The players left out come first, then the ones let in. Rate only to overrule: Good puts a player in, Bad takes them out. Open a player and press Watch: the game opens by itself, 3 oils first, longest first. Only games on the current game data are listed.</p>
<div class="bar"><span id="count">__DONE__ of __N__ players rated, __COV__% of these games</span><div id="status"></div></div>__LIST__</main><script>
async function rate(id,v,b){event.preventDefault();const on=b.getAttribute("aria-pressed")==="true";
 const r=await fetch("/rate?id="+id+"&v="+(on?"":v),{method:"POST"});if(!r.ok){status_("Not saved: "+await r.text());return;}
 b.parentNode.querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed","false"));if(!on)b.setAttribute("aria-pressed","true");
 const j=await r.json();document.getElementById("count").textContent=j.count;status_("");}
async function watch(m){status_("Opening...");const r=await fetch("/watch?mid="+m,{method:"POST"});status_(await r.text());}
function status_(t){document.getElementById("status").textContent=t;}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind="text/plain; charset=utf-8"):
        b = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, page(), "text/html; charset=utf-8")

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query, keep_blank_values=True)
        try:
            if u.path == "/watch":
                self._send(200, watch(int(q["mid"][0])))
            elif u.path == "/rate":
                rate(int(q["id"][0]), q["v"][0])
                d = ratings()
                tot = sum(len(p["games"]) for p in PLAYERS)
                cov = sum(len(p["games"]) for p in PLAYERS if str(p["id"]) in d)
                self._send(200, json.dumps({"count": f"{len(d)} of {len(PLAYERS)} players rated, {round(100 * cov / max(tot, 1))}% of these games"}))
            else:
                self._send(404, "unknown")
        except Exception as e:      # shown on the page, so a failed save is never silent
            self._send(500, repr(e))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(url, flush=True)
    if "--no-open" not in sys.argv:
        webbrowser.open(url)
    srv.serve_forever()
