"""Top players' build orders, game by game, on every map they play.

War Room downloads the public replays of top players' 1v1 games (GeneralsOnline uploads every match),
turns each one into both players' build orders with buildorder.py, keeps those and deletes the replay.
Games come from two places: the match lists of players you follow (Marakar, ExCaL^ and the ladder's
best by default, read from GameReplays' Strata site) and the top-player games already found on your
maps by the top-players study. Strata being down only stops new lists; saved lists keep working.

From the stored games it answers "how do top players open on this map with this general against
that faction": the openings they use (by the order of their first buildings), how often each step
shows up and when, where workers and first units go, which promotions they take, and which player
and game each comes from, so one real game can be opened, watched and practiced.

Nothing here touches the game; it runs in the background at low priority and waits while you play.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import statistics
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from . import buildorder, cognition, paths
from .analysis import analyze
from .features import map_family
from .online import REPLAY_HOST, UA, Strata, StrataChanged, _lower_thread_priority, general_name
from .replay import read_replay

VERSION = 5                # bump to read every stored game again (kept replays are read without downloading)
# 4: pressure features (cognition), start cash, placement angles, no unit names from the future
# 5: economy per player (money spent by 3/5/8 min, workers made by each minute to 5); upgrades count as spent;
#    player names decoded from UTF-8
FOLLOW_DEFAULT = [{"id": 143, "name": "[OoE]Marakar"}, {"id": 193, "name": "[OoE]ExCaL^"}]
LADDER_TOP = 24             # the ladder's best players whose match lists are read
LIST_PAGES = 4              # newest ~325 matches per player
TOP_RATING = 1700           # a player rated this high (GeneralsOnline rating) counts as a top player
MIN_GAME_S = 180
PER_RUN = 1500              # games read per run (more each run, never all at once)
BATCH = 45
KEEP_REPLAYS = 12000        # top-player replays kept on disk (about 20 KB each, compressed): lobby maps need room too
YOURS_MIN = 10              # your 1v1 games on a map before its top players' games are read ahead of other maps'
YOURS_SHARE = 3             # of every four games read, this many come from the maps you play


def _side_of(general: str | None) -> str:
    g = general or ""
    if g in ("USA", "Superweapon General", "Laser General", "Air Force General"):
        return "USA"
    if g in ("China", "Tank General", "Infantry General", "Nuke General"):
        return "China"
    if g in ("GLA", "Toxin General", "Demolition General", "Stealth General"):
        return "GLA"
    return g or "?"


class BuildLibrary:
    def __init__(self, library, online, pros, maps, busy=None, settings_fn=None):
        self.library = library
        self.online = online
        self.pros = pros
        self.maps = maps
        self.busy = busy or (lambda: False)
        self.settings_fn = settings_fn or (lambda: {})
        self.dir = os.path.join(paths.DATA_DIR, "builds")
        self.games_dir = os.path.join(self.dir, "games")
        self.lists_dir = os.path.join(self.dir, "players")
        self.tmp = os.path.join(self.dir, "tmp")
        self.rep_dir = os.path.join(self.dir, "replays")     # kept (compressed): read again when this code improves
        for d in (self.dir, self.games_dir, self.lists_dir, self.tmp, self.rep_dir):
            os.makedirs(d, exist_ok=True)
        self.index_file = os.path.join(self.dir, "index.json")
        data = self._load(self.index_file, {})
        self.games: dict[str, dict] = data.get("games", {}) if data.get("version") == VERSION else {}
        self.failed: dict[str, int] = data.get("failed", {}) if data.get("version") == VERSION else {}
        self.meta: dict = data.get("meta", {}) if data.get("version") == VERSION else {}
        self.state = {"running": False, "phase": "idle", "message": "", "done": 0, "total": 0, "error": None}
        self.listeners = []
        self.lock = threading.RLock()
        self._stop = False
        self._agg_cache: dict = {}

    # ------------------------------------------------------------------ storage
    @staticmethod
    def _load(p, default):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    @staticmethod
    def _dump(p, data):
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, p)

    def _save(self):
        with self.lock:
            self._dump(self.index_file, {"version": VERSION, "games": self.games, "failed": self.failed, "meta": self.meta})
        self._agg_cache = {}

    def emit(self):
        for cb in list(self.listeners):
            try:
                cb("builds", self.status())
            except Exception:
                pass

    def status(self) -> dict:
        players = {p["id"] for g in self.games.values() for p in g["players"] if p.get("top")}
        return {**self.state, "games": len(self.games), "players": len(players),
                "maps": len({g["fam"] for g in self.games.values()}), "updated": self.meta.get("updated"),
                "strata": self.meta.get("strata"), "follow": self.follow()}

    # ------------------------------------------------------------------ who
    def follow(self) -> list[dict]:
        f = (self.settings_fn().get("builds") or {}).get("follow")
        return f if isinstance(f, list) else list(FOLLOW_DEFAULT)

    def _ratings(self) -> dict:
        """Best known GeneralsOnline rating per player id (ladder sample of the top-players study)."""
        out = {}
        qm = (getattr(self.pros, "meta", None) or {}).get("qm", {}) if self.pros else {}
        for pid, v in qm.items():
            try:
                out[int(pid)] = v.get("rating") or 0
            except (TypeError, ValueError):
                pass
        return out

    def _map_tops(self) -> set:
        maps = (getattr(self.pros, "meta", None) or {}).get("maps", {}) if self.pros else {}
        return {t["id"] for m in maps.values() for t in m.get("top", [])}

    # ------------------------------------------------------------------ sync
    def sync(self) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.state = {"running": True, "phase": "lists", "message": "Starting", "done": 0, "total": 0, "error": None}
            self._stop = False
        threading.Thread(target=self._run, name="builds", daemon=True).start()
        return True

    def stop(self):
        self._stop = True

    def _wait_while_busy(self):
        said = False
        while self.busy() and not self._stop:
            if not said:
                self.state["message"] = "Paused while you play"
                self.emit()
                said = True
            time.sleep(3)

    def _run(self):
        _lower_thread_priority()
        try:
            self._again()
            self._lists()
            todo = self._candidates()[:PER_RUN]
            self._read(todo)
            self.meta["updated"] = time.time()
            self._save()
            self._prune()
            self.state["message"] = f"Up to date: {len(self.games)} top-player games"
        except Exception as e:
            self.state["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            self.state["running"] = False
            self.state["phase"] = "idle"
            self.emit()

    def _lists(self):
        """Newest matches of the players you follow and of the ladder's best (from Strata)."""
        ratings = self._ratings()
        want = [(int(f["id"]), f.get("name")) for f in self.follow()]
        ladder = sorted(((r, pid) for pid, r in ratings.items() if r >= 1900), reverse=True)[:LADDER_TOP]
        want += [(pid, None) for _, pid in ladder if pid not in {w[0] for w in want}]
        client = Strata()
        lists = self.meta.setdefault("lists", {})
        for i, (pid, name) in enumerate(want):
            if self._stop:
                return
            last = lists.get(str(pid), 0)
            if time.time() - last < 20 * 3600:
                continue
            self._wait_while_busy()
            self.state.update(phase="lists", message=f"Reading match lists ({i + 1} of {len(want)})")
            self.emit()
            store = os.path.join(self.lists_dir, f"{pid}.json")
            known = {r["id"]: r for r in self._load(store, {"rows": []}).get("rows", [])}
            try:
                for n, page in client.match_pages(pid):
                    new = 0
                    for r in page:
                        if r["id"] not in known:
                            new += 1
                        known[r["id"]] = r
                    if self._stop or n >= LIST_PAGES or (n >= 1 and new == 0):
                        break
                    if not any(r.get("replay_url") for r in page) and n >= 1:
                        break                       # older matches have no replays left
                self.meta["strata"] = {"ok": True, "at": time.time()}
            except (urllib.error.HTTPError, urllib.error.URLError, StrataChanged, OSError) as e:
                self.meta["strata"] = {"ok": False, "at": time.time(),
                                       "why": "Strata is down for maintenance" if "503" in str(e) else str(e)[:120]}
                return                              # try again next run; saved lists still work
            rows = sorted(known.values(), key=lambda r: r.get("end_utc") or "")[-1500:]
            self._dump(store, {"pid": pid, "rows": rows})
            lists[str(pid)] = time.time()
            time.sleep(1.0)

    def _rows(self) -> list[dict]:
        rows = {}
        for f in glob.glob(os.path.join(paths.DATA_DIR, "pros", "maps", "*.json")) + glob.glob(os.path.join(self.lists_dir, "*.json")):
            for r in self._load(f, {}).get("rows", []):
                rows[r["id"]] = r
        return list(rows.values())

    def _candidates(self) -> list[tuple]:
        ratings = self._ratings()
        tops = self._map_tops()
        follow = {int(f["id"]) for f in self.follow()}
        mine = set(self.online.account_ids()) if self.online else set()
        out = []
        for r in self._rows():
            mid = str(r["id"])
            if mid in self.games or self.failed.get(mid, 0) >= 2:
                continue
            if not (r.get("replay_url") or "").startswith(REPLAY_HOST) or r.get("invalid") or r.get("type") != "1v1":
                continue
            if (r.get("duration_s") or 0) < MIN_GAME_S:
                continue
            ps = r.get("players") or []
            if any(p["id"] in mine for p in ps):
                continue                            # your own games are read from your replays
            score = max((max(p.get("rating") or 0, ratings.get(p["id"], 0)) for p in ps), default=0)
            followed = any(p["id"] in follow for p in ps)
            top = followed or score >= TOP_RATING or any(p["id"] in tops for p in ps)
            if not top:
                continue
            out.append((not followed, -score, -(time.mktime(time.strptime(r["end_utc"], "%Y-%m-%d %H:%M:%S")) if r.get("end_utc") else 0), r))
        out.sort(key=lambda x: x[:3])
        return self._your_maps_first([x[3] for x in out])

    def _your_maps(self) -> Counter:
        c = Counter()
        try:
            for s in self.library.list(with_results_only=False):
                if s.get("mode") == "1v1":
                    c[map_family(s.get("map"))] += 1
        except Exception:
            pass
        return c

    def _your_maps_first(self, ordered: list[dict]) -> list[dict]:
        """The maps you play get most turns (YOURS_SHARE of every four), and among them the map with the
        fewest top-player games read so far goes next, so a map nobody rated plays on (a lobby map, where
        top players are rated by that map's own games) catches up instead of waiting behind the ladder."""
        yours = self._your_maps()
        have = Counter(g["fam"] for g in self.games.values())
        mine, rest = defaultdict(deque), deque()
        for r in ordered:
            f = map_family(r.get("map"))
            if yours.get(f, 0) >= YOURS_MIN:
                mine[f].append(r)
            else:
                rest.append(r)
        res = []
        while mine or rest:
            for _ in range(YOURS_SHARE):
                if not mine:
                    break
                f = min(mine, key=lambda k: have[k])
                res.append(mine[f].popleft())
                have[f] += 1
                if not mine[f]:
                    del mine[f]
            if rest:
                res.append(rest.popleft())
        return res

    # ------------------------------------------------------------------ reading
    def _read(self, todo: list[dict]):
        self.state.update(phase="read", done=0, total=len(todo), message=f"Reading {len(todo)} top-player games")
        self.emit()
        for i in range(0, len(todo), BATCH):
            if self._stop:
                break
            self._wait_while_busy()
            batch = todo[i:i + BATCH]
            with ThreadPoolExecutor(max_workers=3) as pool:
                files = list(pool.map(self._fetch, batch))
            for r, path in zip(batch, files):
                mid = str(r["id"])
                if self._stop:
                    break
                self._wait_while_busy()
                if not path:
                    self.failed[mid] = self.failed.get(mid, 0) + 1
                else:
                    try:
                        g = self.read_game(r, path)
                        if g:
                            with self.lock:
                                self.games[mid] = g
                            self._keep(mid, path)
                        else:
                            self.failed[mid] = self.failed.get(mid, 0) + 1
                    except Exception:
                        self.failed[mid] = self.failed.get(mid, 0) + 1
                    finally:
                        try:
                            os.remove(path)
                        except OSError:
                            pass
                self.state["done"] += 1
            self.state["message"] = f"Read {self.state['done']} of {len(todo)} top-player games"
            self.emit()
            self._save()

    def _keep(self, mid: str, path: str):
        """Keep the replay, compressed, so games can be read again without downloading (the server
        drops replays after about three months). The oldest go first past KEEP_REPLAYS."""
        try:
            with open(path, "rb") as src, gzip.open(os.path.join(self.rep_dir, f"{mid}.rep.gz"), "wb", compresslevel=6) as dst:
                dst.write(src.read())
        except OSError:
            pass

    def _prune(self):
        try:
            files = sorted((os.path.join(self.rep_dir, f) for f in os.listdir(self.rep_dir)), key=os.path.getmtime)
        except OSError:
            return
        for f in files[:max(0, len(files) - KEEP_REPLAYS)]:
            try:
                os.remove(f)
            except OSError:
                pass

    def _again(self):
        """After an update to how builds are read: read the kept replays again (no downloads)."""
        try:
            kept = [f[:-7] for f in os.listdir(self.rep_dir) if f.endswith(".rep.gz")]
        except OSError:
            return
        todo = [mid for mid in kept if mid not in self.games]
        if not todo:
            return
        rows = {str(r["id"]): r for r in self._rows()}
        # its own phase: until it ends the library is partial (a profile made now would compare with part of it)
        self.state.update(phase="reread", done=0, total=len(todo), message=f"Reading {len(todo)} kept games again")
        self.emit()
        for i, mid in enumerate(todo):
            if self._stop:
                break
            self._wait_while_busy()
            row = rows.get(mid)
            if row is None:
                try:
                    with gzip.open(os.path.join(self.games_dir, f"{mid}.json.gz"), "rt", encoding="utf-8") as f:
                        row = json.load(f).get("row")
                except Exception:
                    row = None
            if not row:
                continue
            tmp = os.path.join(self.tmp, f"{mid}.rep")
            try:
                with gzip.open(os.path.join(self.rep_dir, f"{mid}.rep.gz"), "rb") as src, open(tmp, "wb") as dst:
                    dst.write(src.read())
                g = self.read_game(row, tmp)
                if g:
                    with self.lock:
                        self.games[mid] = g
            except Exception:
                pass
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            self.state["done"] = i + 1
            if (i + 1) % 50 == 0:
                self.state["message"] = f"Read {i + 1} of {len(todo)} kept games again"
                self.emit()
                self._save()
        self._save()

    def _fetch(self, r: dict) -> str | None:
        url = r.get("replay_url") or ""
        if not url.startswith(REPLAY_HOST) or self._stop:
            return None
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as resp:
                data = resp.read()
            if data[:6] != b"GENREP":
                return None
            p = os.path.join(self.tmp, f"{r['id']}.rep")
            with open(p, "wb") as f:
                f.write(data)
            return p
        except Exception:
            return None

    def read_game(self, r: dict, path: str) -> dict | None:
        """Both players' build orders from one downloaded match; stores them and returns the index entry."""
        rep = read_replay(path)
        if not rep.commands:
            return None
        lib = self.library
        table, q = lib.versions.choose(rep)
        if not table or q < 0.95:
            return None
        acc = {"sci": set(), "upg": set(), "table": None}
        with lib.lock:
            lib._observe(rep, acc)
            lib._calibrate(rep.version_key, acc)
            cal = dict(lib.calibration.get(rep.version_key, {}))
        known = {p["name"].casefold(): general_name(p.get("general")) for p in r.get("players", []) if general_name(p.get("general"))}
        a = analyze(rep, table, q, {"science": cal.get("science"), "upgrade": cal.get("upgrade")}, known)
        mi = self.maps.get(rep.map_path) if self.maps else None
        builds = buildorder.game_builds(rep, a, table, mi, ref=lib.versions.current())
        cog = cognition.game(rep, a, table, mi, cognition.aa_names(None))
        by_name = {b["name"].casefold(): b for b in builds.values()}
        ratings = self._ratings()
        tops = self._map_tops()
        follow = {int(f["id"]) for f in self.follow()}
        players, full = [], []
        for sp in r.get("players", []):
            b = by_name.get(sp["name"].casefold())
            if not b:
                continue
            rating = max(sp.get("rating") or 0, ratings.get(sp["id"], 0)) or None
            gen = b.get("general") or general_name(sp.get("general"))
            entry = {"id": sp["id"], "name": sp["name"], "rating": rating, "general": gen, "side": _side_of(gen),
                     "won": sp.get("won"), "slot": b["slot"],
                     "top": sp["id"] in follow or (rating or 0) >= TOP_RATING or sp["id"] in tops,
                     "sum": b["summary"], "cog": cog.get(str(b["slot"])), "eco": buildorder.economy(b["events"], a["duration_s"])}
            players.append(entry)
            full.append({**entry, "build": {k: b[k] for k in ("events", "start", "base", "enemy_base")}})
        if len(players) != 2:
            return None
        g = {"id": r["id"], "map": r.get("map") or a["map"], "fam": map_family(r.get("map") or a["map"]),
             "map_path": rep.map_path, "map_key": (mi or {}).get("key"), "date": r.get("end_utc"),
             "dur": round(a["duration_s"]), "ranked": bool(r.get("ranked")), "cash": rep.start_cash, "version": rep.version_key,
             "url": r.get("replay_url"), "players": players}
        row = {k: r.get(k) for k in ("id", "players", "map", "map_id", "type", "duration_s", "end_utc", "replay_url",
                                     "invalid", "ranked")}
        with gzip.open(os.path.join(self.games_dir, f"{r['id']}.json.gz"), "wt", encoding="utf-8") as f:
            json.dump({**g, "players": full, "row": row}, f)
        return g

    def export_replay(self, mid, dest_dir: str) -> dict:
        """Put a top player's replay in your Replays folder, to watch in Zero Hour's replay viewer."""
        import re
        from .replay import read_header
        g = self.game(mid)
        if not g:
            return {"error": "Game not found."}
        kept = os.path.join(self.rep_dir, f"{mid}.rep.gz")
        data = None
        if os.path.isfile(kept):
            with gzip.open(kept, "rb") as f:
                data = f.read()
        elif (g.get("url") or "").startswith(REPLAY_HOST):
            try:
                with urllib.request.urlopen(urllib.request.Request(g["url"], headers={"User-Agent": UA}), timeout=60) as r:
                    data = r.read()
            except Exception:
                data = None
        if not data or data[:6] != b"GENREP":
            return {"error": "The replay isn't available any more (GeneralsOnline keeps them about three months)."}
        names = " vs ".join(p["name"] for p in g["players"])
        safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", f"WarRoom {names} - {g['map']}")[:90].strip()
        os.makedirs(dest_dir, exist_ok=True)
        path = os.path.join(dest_dir, safe + ".rep")
        with open(path, "wb") as f:
            f.write(data)
        same = None
        try:
            last = read_header(os.path.join(dest_dir, "00000000.rep"))
            same = last.version_key == read_header(path).version_key
        except Exception:
            pass
        return {"path": path, "name": safe, "same_version": same}

    def game(self, mid) -> dict | None:
        p = os.path.join(self.games_dir, f"{mid}.json.gz")
        try:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    # ------------------------------------------------------------------ questions
    def maps_list(self) -> list[dict]:
        c = Counter()
        names = {}
        for g in self.games.values():
            c[g["fam"]] += 1
            names.setdefault(g["fam"], Counter())[g["map"]] += 1
        return [{"fam": f, "name": names[f].most_common(1)[0][0], "games": n} for f, n in c.most_common()]

    def players_list(self) -> list[dict]:
        per = {}
        for g in self.games.values():
            for p in g["players"]:
                if not p.get("top"):
                    continue
                e = per.setdefault(p["id"], {"id": p["id"], "name": p["name"], "rating": 0, "games": 0,
                                             "generals": Counter(), "last": ""})
                e["games"] += 1
                e["rating"] = max(e["rating"], p.get("rating") or 0)
                e["generals"][p.get("general")] += 1
                if (g.get("date") or "") > e["last"]:
                    e["last"], e["name"] = g.get("date") or "", p["name"]
        follow = {int(f["id"]) for f in self.follow()}
        out = sorted(per.values(), key=lambda e: (-(e["id"] in follow), -e["rating"], -e["games"]))
        for e in out:
            e["generals"] = [g for g, _ in e["generals"].most_common(3)]
            e["followed"] = e["id"] in follow
        return out

    def matches(self, fam: str = "", general: str = "", side: str = "", vs: str = "", vs_side: str = "",
                player: int | None = None, result: str = "", top_only: bool = True) -> list[tuple]:
        """(game, player, opponent) for every stored player-game that fits the filters."""
        out = []
        for g in self.games.values():
            if fam and g["fam"] != fam:
                continue
            for p in g["players"]:
                o = next(x for x in g["players"] if x is not p)
                if player is not None and p["id"] != player:
                    continue
                if player is None and top_only and not p.get("top"):
                    continue
                if general and p.get("general") != general:
                    continue
                if side and p.get("side") != side:
                    continue
                if vs and o.get("general") != vs:
                    continue
                if vs_side and o.get("side") != vs_side:
                    continue
                if result == "win" and not p.get("won"):
                    continue
                out.append((g, p, o))
        return out

    def openings(self, **f) -> dict:
        """How top players open here: groups by the order of their first three buildings, each with
        how common its steps are, when, where workers and first units go, and the promotions taken."""
        key = json.dumps(f, sort_keys=True)
        if key in self._agg_cache:
            return self._agg_cache[key]
        rows = self.matches(**f)
        groups = defaultdict(list)
        for g, p, o in rows:
            op = [n for n, _ in (p["sum"].get("opening") or [])]
            if len(op) < 2:
                continue
            groups[tuple(op[:3])].append((g, p, o))
        out = []
        for k, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            if len(items) < 2 and len(out) >= 3:
                continue
            out.append(_group(k, items))
            if len(out) >= 8:
                break
        res = {"filters": f, "n": len(rows), "groups": out,
               "games": [_row(g, p, o) for g, p, o in sorted(rows, key=lambda x: (-(x[1].get("rating") or 0), x[0].get("date") or ""))[:400]],
               "generals": Counter(p.get("general") for _, p, _ in rows).most_common()}
        self._agg_cache[key] = res
        return res

    def closest(self, fam: str, general: str, side: str, vs_side: str, opening: list[str]) -> dict | None:
        """The top players' opening that best fits a game of yours: the same map and general (or
        faction) against the same faction, the same first buildings if they use them, else their
        most common one."""
        for flt in ({"fam": fam, "general": general, "vs_side": vs_side}, {"fam": fam, "side": side, "vs_side": vs_side},
                    {"fam": fam, "general": general}, {"fam": fam, "side": side}):
            res = self.openings(**flt)
            if not res["groups"] or res["n"] < 3:
                continue
            same = next((gr for gr in res["groups"] if list(gr["key"]) == opening[:3]), None)
            pick = same or res["groups"][0]
            return {"group": pick, "same": same is not None, "filters": flt, "n": res["n"],
                    "others": [gr for gr in res["groups"] if gr is not pick][:3]}
        return None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def _middle_half(xs) -> list:
    """The range most games fall in (the middle half), so one odd game doesn't stretch it."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return [None, None]
    return [xs[(len(xs) - 1) // 4], xs[(3 * (len(xs) - 1)) // 4]]


def _row(g, p, o) -> dict:
    s = p["sum"]
    return {"mid": g["id"], "slot": p["slot"], "date": g.get("date"), "map": g["map"], "fam": g["fam"], "dur": g["dur"],
            "ranked": g.get("ranked"), "player": p["name"], "pid": p["id"], "rating": p.get("rating"),
            "general": p.get("general"), "won": p.get("won"), "opp": o["name"], "opp_general": o.get("general"),
            "opp_rating": o.get("rating"), "opening": s.get("opening", [])[:6], "workers_first": s.get("workers_first"),
            "first_moves": s.get("first_moves", [])[:1], "promos": s.get("promos", [])[:2]}


def _gatherers(w: dict) -> int:
    return sum(v for k, v in (w or {}).items() if "Dozer" not in k)


def _group(key: tuple, items: list) -> dict:
    """One opening, measured over every game that uses it."""
    n = len(items)
    wins = sum(1 for _, p, _ in items if p.get("won"))
    # steps: the first buildings in order, with how many of these games have each and when
    seqs = [[x[0] for x in p["sum"].get("opening") or []] for _, p, _ in items]
    times = [[x[1] for x in p["sum"].get("opening") or []] for _, p, _ in items]
    steps = []
    for i in range(6):
        names = Counter(s[i] for s in seqs if len(s) > i)
        if not names:
            break
        nm, c = names.most_common(1)[0]
        ts = [t[i] for s, t in zip(seqs, times) if len(s) > i and s[i] == nm]
        steps.append({"what": nm, "share": round(c / n, 2), "t": _median(ts)})
    first_units = Counter(p["sum"]["first_unit"][0] for _, p, _ in items if p["sum"].get("first_unit"))
    fu = first_units.most_common(1)[0][0] if first_units else None
    moves = Counter((p["sum"]["first_moves"][0][2] or "?") for _, p, _ in items if p["sum"].get("first_moves"))
    promos = Counter(p["sum"]["promos"][0][0] for _, p, _ in items if p["sum"].get("promos"))
    pr = promos.most_common(1)[0][0] if promos else None
    caps = Counter(p["sum"]["captures"][0][0] for _, p, _ in items if p["sum"].get("captures"))
    cap = caps.most_common(1)[0][0] if caps else None
    exps = Counter(f"{e[0]} at {e[2]}" for _, p, _ in items for e in (p["sum"].get("expansions") or [])[:1])
    gath = Counter(p["sum"].get("gather") for _, p, _ in items if p["sum"].get("gather"))
    med = {s["what"] + str(i): s["t"] for i, s in enumerate(steps)}

    def dist(p):
        op = p["sum"].get("opening") or []
        return sum(abs((op[i][1] if len(op) > i and op[i][0] == s["what"] else (s["t"] or 0) + 60) - (s["t"] or 0))
                   for i, s in enumerate(steps[:4]))
    best = min(items, key=lambda x: (not x[1].get("won"), dist(x[1]), -(x[1].get("rating") or 0)))
    players = Counter(p["name"] for _, p, _ in items)
    del med
    return {
        "key": list(key), "n": n, "wins": wins, "rate": round(wins / n, 2) if n else None,
        "rating": round(statistics.mean([p.get("rating") or 0 for _, p, _ in items if p.get("rating")] or [0])),
        "players": players.most_common(6),
        "steps": steps,
        "workers_first": _median([p["sum"].get("workers_first") for _, p, _ in items]),
        "workers_first_range": _middle_half([p["sum"].get("workers_first") for _, p, _ in items]),
        "gatherers_2": _median([_gatherers(p["sum"].get("workers_2")) for _, p, _ in items]),
        "gather": gath.most_common(1)[0] if gath else None,
        "first_unit": [fu, _median([p["sum"]["first_unit"][1] for _, p, _ in items
                                    if p["sum"].get("first_unit") and p["sum"]["first_unit"][0] == fu]), first_units[fu] if fu else 0] if fu else None,
        "first_move": [moves.most_common(1)[0][0], moves.most_common(1)[0][1]] if moves else None,
        "first_promo": [pr, _median([p["sum"]["promos"][0][1] for _, p, _ in items
                                     if p["sum"].get("promos") and p["sum"]["promos"][0][0] == pr]), promos[pr]] if pr else None,
        "promos_any": promos.most_common(4),
        "capture": [cap, _median([p["sum"]["captures"][0][1] for _, p, _ in items
                                  if p["sum"].get("captures") and p["sum"]["captures"][0][0] == cap]), caps[cap]] if cap else None,
        "expansion": exps.most_common(1)[0] if exps else None,
        "example": {"mid": best[0]["id"], "slot": best[1]["slot"], "player": best[1]["name"], "rating": best[1].get("rating"),
                    "won": best[1].get("won"), "opp": best[2]["name"], "opp_general": best[2].get("general"),
                    "date": best[0].get("date")},
    }
