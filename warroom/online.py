"""Your GeneralsOnline match history, so War Room has every game you played, not only the ones you saved.

Zero Hour keeps one "last replay" and overwrites it every game. GeneralsOnline, however, uploads the
replay of every online match to its own storage, and GameReplays' Strata site (the "Matches" link on
playgenerals.online) lists each account's matches with the official result, the generals and a link
to that replay. War Room reads that list the way the site's own page does, 100 matches per request,
downloads the replays it doesn't have yet and keeps the official facts next to each game. That gives
a report for games you never saved, and a way to check every report against the server's record.

Nothing here touches the game: it reads a public website, files GeneralsOnline already uploaded, and
the names of GeneralsOnline's own settings files (they carry your account id).
"""

from __future__ import annotations

import base64
import datetime as _dt
import gzip
import html as _html
import http.cookiejar
import json
import os
import re
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import __version__, paths, settings as settings_mod
from .replay import read_header

STRATA = "https://strata.gamereplays.org"
REPLAY_HOST = "https://matchdata.playgenerals.online/"
UA = f"WarRoom/{__version__} (Zero Hour coach; reads one player's own match list)"
PAGE_SIZE = 100
BATCH = 150            # replays downloaded before the library reads them, so games appear as they arrive
DETAILS_PER_RUN = 700  # match pages read per sync (two a second)

# Strata's names for the generals -> War Room's
GENERALS = {
    "usa": "USA", "usa airforce": "Air Force General", "usa air force": "Air Force General",
    "usa laser": "Laser General", "usa super weapon": "Superweapon General", "usa superweapon": "Superweapon General",
    "china": "China", "china infantry": "Infantry General", "china nuke": "Nuke General", "china tank": "Tank General",
    "gla": "GLA", "gla demo": "Demolition General", "gla demolition": "Demolition General",
    "gla stealth": "Stealth General", "gla toxin": "Toxin General",
}


class StrataChanged(RuntimeError):
    """Strata's page no longer looks the way War Room expects."""


# ---------------------------------------------------------------------- your accounts
def detect_accounts() -> list[dict]:
    """GeneralsOnline account ids used on this PC, the logged-in one first.

    GeneralsOnline names some of its settings files after the account (QMPref4721.ini) and its log
    asks the server for the logged-in account's stats right after login.
    """
    d = paths.go_user_data_dir()
    if not d:
        return []
    seen: dict[int, float] = {}
    try:
        names = os.listdir(d)
    except OSError:
        names = []
    for fn in names:
        m = re.match(r"(?:QMPref|CustomPref)(\d+)\.ini$", fn, re.I)
        if m:
            try:
                seen[int(m.group(1))] = max(seen.get(int(m.group(1)), 0.0), os.path.getmtime(os.path.join(d, fn)))
            except OSError:
                pass
    current = None
    try:
        with open(os.path.join(d, "GeneralsOnline.log"), "r", encoding="utf-8", errors="replace") as f:
            head = f.read(262144)
        m = re.search(r"/PlayerStats/(\d+)\|", head)
        if m:
            current = int(m.group(1))
            seen.setdefault(current, time.time())
    except OSError:
        pass
    ids = sorted(seen, key=lambda i: (i != current, -seen[i]))
    return [{"id": i, "current": i == current} for i in ids]


def general_name(label: str | None) -> str | None:
    """War Room's name for a general as Strata writes it ("China Nuke" -> "Nuke General")."""
    return GENERALS.get(re.sub(r"\s+", " ", (label or "").strip().lower()))


# ---------------------------------------------------------------------- Strata
class Strata:
    """A small client for the two Strata pages War Room needs: a player's profile and match list."""

    def __init__(self):
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))

    def _open(self, req: urllib.request.Request, timeout: float = 45.0) -> bytes:
        req.add_header("Accept-Encoding", "gzip")       # the match table is ~7x smaller compressed
        for attempt in range(4):
            try:
                with self.opener.open(req, timeout=timeout) as r:
                    data = r.read()
                    if (r.headers.get("Content-Encoding") or "").lower() == "gzip":
                        data = gzip.decompress(data)
                    return data
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(6 * (attempt + 1))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                if attempt < 3:
                    time.sleep(4 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("unreachable")

    def get(self, url: str) -> str:
        return self._open(urllib.request.Request(url, headers={"User-Agent": UA})).decode("utf-8", "replace")

    def profile(self, pid: int) -> dict:
        page = self.get(f"{STRATA}/zh/player/{pid}")
        title = re.search(r"<title>\s*(.*?)\s*\|\s*Strata\s*</title>", page, re.S)
        known = []
        i = page.find("Known Names")
        if i >= 0:
            j = page.find("Overview", i)
            block = page[i:j if j > i else i + 20000]
            for name, n in re.findall(r"<span[^>]*>\s*([^<]+?)\s*</span>\s*<span[^>]*>\s*([\d,]+)\s*</span>", block):
                known.append([_html.unescape(name), int(n.replace(",", ""))])
        return {"id": pid, "name": _html.unescape(title.group(1)).strip() if title else None, "known": known}

    def match_pages(self, pid: int):
        """Yield (page number, rows) of a player's match list, newest first.

        Page 0 is the newest 25 matches the page shows first, which is all a routine check needs;
        after it the list is read 100 matches at a time (page 1 repeats those 25).
        """
        ref = f"{STRATA}/zh/player/{pid}?tab=matches"
        page = self.get(ref)
        csrf = re.search(r'data-csrf="([^"]+)"', page)
        uri = re.search(r'data-update-uri="([^"]+)"', page)
        snap = None
        for m in re.finditer(r'wire:snapshot="([^"]+)"', page):
            s = _html.unescape(m.group(1))
            if '"player.tabs.player-matches-tab"' in s:
                snap = s
        lazy = re.search(r"__lazyLoad\('([^']+)'\)", _html.unescape(page))
        if not (csrf and uri and snap and lazy):
            raise StrataChanged("Strata's match list page changed, so War Room can't read it right now.")
        call = lambda s, updates, calls: self._call(uri.group(1), csrf.group(1), ref, s, updates, calls)
        snap, body = call(snap, {}, [{"path": "", "method": "__lazyLoad", "params": [lazy.group(1)]}])
        rows = parse_rows(body)
        if not rows and re.search(r'wire:key="match-\d+"', body):
            raise StrataChanged("Strata's match list came back in a format War Room doesn't know.")
        yield 0, rows
        if not rows:
            return
        time.sleep(0.6)
        snap, body = call(snap, {"amount": PAGE_SIZE}, [])
        n = 1
        while True:
            rows = parse_rows(body)
            listed = len(re.findall(r'wire:key="match-\d+"', body))
            if n == 1 and listed and not rows:
                raise StrataChanged("Strata's match list came back in a format War Room doesn't know.")
            yield n, rows
            if listed < PAGE_SIZE:
                return
            n += 1
            time.sleep(0.6)     # one page a second or so: about what a person clicking "next" does
            snap, body = call(snap, {}, [{"path": "", "method": "gotoPage", "params": [n, "page"]}])

    def filtered_pages(self, path: str, component: str, updates: dict):
        """Yield (page number, rows) of any Strata match list with filters set, 100 rows a page,
        e.g. the global list with {"filters.mapIds": [7], "filters.minElo": 1700}."""
        ref = f"{STRATA}{path}"
        page = self.get(ref)
        csrf = re.search(r'data-csrf="([^"]+)"', page)
        uri = re.search(r'data-update-uri="([^"]+)"', page)
        snap = None
        for m in re.finditer(r'wire:snapshot="([^"]+)"', page):
            s = _html.unescape(m.group(1))
            if f'"name":"{component}"' in s:
                snap = s
        lazy = None
        for m in re.finditer(r"__lazyLoad\('([^']+)'\)", _html.unescape(page)):
            raw = m.group(1)
            try:
                if component in base64.b64decode(raw + "=" * (-len(raw) % 4)).decode("utf-8", "replace"):
                    lazy = raw
            except ValueError:
                continue
        if not (csrf and uri and snap):
            raise StrataChanged(f"Strata's page {path} changed, so War Room can't read it right now.")
        call = lambda s, upd, calls: self._call(uri.group(1), csrf.group(1), ref, s, upd, calls)
        if lazy:
            snap, _ = call(snap, {}, [{"path": "", "method": "__lazyLoad", "params": [lazy]}])
        snap, body = call(snap, {**updates, "amount": PAGE_SIZE}, [])
        n = 1
        while True:
            rows = parse_rows(body)
            listed = len(re.findall(r'wire:key="match-\d+"', body))
            yield n, rows
            if listed < PAGE_SIZE:
                return
            n += 1
            time.sleep(0.6)
            snap, body = call(snap, {}, [{"path": "", "method": "gotoPage", "params": [n, "page"]}])

    def match_details(self, mid: int) -> dict:
        """What each player ended the match with, from the match's page on Strata: units created, lost and
        destroyed, buildings, supplies collected, and their rating before and after. A replay records
        orders, not outcomes; this is the score screen GeneralsOnline keeps for every match."""
        return parse_match_page(self.get(f"{STRATA}/zh/match/{mid}"))

    def _call(self, uri, csrf, ref, snapshot, updates, calls):
        body = json.dumps({"_token": csrf, "components": [{"snapshot": snapshot, "updates": updates,
                                                           "calls": calls}]}).encode("utf-8")
        req = urllib.request.Request(uri, data=body, headers={
            "User-Agent": UA, "Content-Type": "application/json", "Accept": "application/json",
            "X-Livewire": "", "Referer": ref})
        d = json.loads(self._open(req).decode("utf-8", "replace"))
        c = d["components"][0]
        return c["snapshot"], (c.get("effects") or {}).get("html", "")


_ROW = re.compile(r'<tr[^>]*wire:key="match-\d+"[^>]*>(.*?)</tr>', re.S)
_TOK = re.compile(r'alt="(?P<gen>[^"]*)"'
                  r'|href="https://strata\.gamereplays\.org/zh/player/(?P<pid>\d+)"[^>]*>\s*(?P<name>[^<]*?)\s*</a>'
                  r'|>\s*(?P<elo>[+-]\d+)\s*<'
                  r'|Overall:(?:\s|<[^>]+>)*(?P<ovr>\d{2,5})'
                  r'|(?P<win>text-lime-\d+)|(?P<lose>text-red-\d+)'
                  r'|>\s*(?P<vs>VS)\s*<')


_STAT = re.compile(r"<span[^>]*>\s*(Units Created|Units Lost|Units Destroyed|Buildings Built|Buildings Lost|"
                   r"Buildings Destroyed|Supplies)\s*</span>\s*<span[^>]*>\s*([^<]*?)\s*</span>")
_STAT_KEYS = {"Units Created": "created", "Units Lost": "lost", "Units Destroyed": "killed", "Buildings Built": "bld_built",
              "Buildings Lost": "bld_lost", "Buildings Destroyed": "bld_killed", "Supplies": "supplies"}


def parse_match_page(page: str) -> dict:
    """Per-player end-of-match numbers from a Strata match page."""
    def num(s):
        s = (s or "").replace(",", "").strip()
        return int(s) if s.isdigit() else 0          # "—" means none
    dur = re.search(r">\s*Duration\s*<.*?>\s*(?:(\d+)h\s*)?(\d+)m\s*(\d+)s\s*<", page, re.S)
    secs = (int(dur.group(1) or 0) * 3600 + int(dur.group(2)) * 60 + int(dur.group(3))) if dur else None
    cash = re.search(r">\s*Starting Cash\s*<.*?\$([\d,]+)", page, re.S)
    version = re.search(r"Game Version:\s*</[^>]+>\s*(?:<[^>]+>\s*)*([0-9A-Fa-f]{8})", page)
    links = [m for m in re.finditer(r'href="https://strata\.gamereplays\.org/zh/player/(\d+)"[^>]*>\s*([^<]*?)\s*</a>', page)]
    players = []
    for i, m in enumerate(links):
        end = links[i + 1].start() if i + 1 < len(links) else len(page)
        block = page[m.start():end]
        stats = {_STAT_KEYS[k]: num(v) for k, v in _STAT.findall(block)}
        if "created" not in stats:
            continue                                  # a link outside the players table
        ovr = re.search(r"Overall:\s*(?:<[^>]+>\s*)*(\d{2,5})\s*(?:<[^>]+>\s*)*→\s*(?:<[^>]+>\s*)*(\d{2,5})", block)
        res = re.search(r">\s*(Won|Lost|Draw)\s*<", block)
        players.append({"id": int(m.group(1)), "name": _html.unescape(m.group(2)).strip(), **stats,
                        "result": res.group(1).lower() if res else None,
                        "rating_before": int(ovr.group(1)) if ovr else None, "rating_after": int(ovr.group(2)) if ovr else None})
    if not players and "Units Created" in page:
        raise StrataChanged("Strata's match page changed, so War Room can't read the end-of-match numbers.")
    return {"duration_s": secs, "start_cash": int(cash.group(1).replace(",", "")) if cash else None,
            "version": version.group(1).lower() if version else None, "players": players, "fetched": time.time()}


def parse_rows(body: str) -> list[dict]:
    """Matches from one page of Strata's match table."""
    out = []
    for m in _ROW.finditer(body):
        r = m.group(1)
        mid = re.search(r'/zh/match/(\d+)"', r)
        cells = re.split(r"<td\b", r)[1:]
        if not mid or len(cells) < 5:
            continue
        players, group, cur, gen = [], 0, None, None
        for t in _TOK.finditer(cells[1]):
            k = t.lastgroup
            if k == "gen":
                gen = _html.unescape(t.group("gen")).strip()
            elif k == "name":
                cur = {"id": int(t.group("pid")), "name": _html.unescape(t.group("name")).strip(),
                       "general": gen, "won": None, "elo": None, "rating": None, "team": group}
                players.append(cur)
                gen = None
            elif k == "elo" and cur is not None and cur["elo"] is None:
                cur["elo"] = int(t.group("elo"))
            elif k == "ovr" and cur is not None and cur["rating"] is None:
                cur["rating"] = int(t.group("ovr"))         # overall rating going into the match
            elif k == "win" and cur is not None:
                cur["won"] = True
            elif k == "lose" and cur is not None and cur["won"] is None:
                cur["won"] = False
            elif k == "vs":
                group += 1
                cur = None
        if any(p["won"] for p in players):
            for p in players:
                if p["won"] is None:
                    p["won"] = False
        mp = re.search(r'<a[^>]*/zh/map/(\d+)"[^>]*>', cells[2])
        title = re.search(r'title="([^"]*)"', mp.group(0)) if mp else None
        typ = re.search(r"<span[^>]*>\s*([^<]+?)\s*</span>", cells[3])
        dur = re.search(r">\s*(\d+):(\d\d)(?::(\d\d))?\s*<", cells[4])
        end = re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", cells[4])
        rep = re.search(r'href="(https://matchdata\.playgenerals\.online/[^"]+?\.rep)"', r)
        bad = re.search(r"Invalidation Reason.*?<span[^>]*>\s*([^<]+?)\s*</span>", r, re.S)
        secs = None
        if dur:
            a, b, c = dur.groups()
            secs = int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)
        out.append({
            "id": int(mid.group(1)), "players": players,
            "map": _html.unescape(title.group(1)) if title else None, "map_id": int(mp.group(1)) if mp else None,
            "type": _html.unescape(typ.group(1)) if typ else None, "duration_s": secs,
            "end_utc": end.group(1) if end else None, "replay_url": _html.unescape(rep.group(1)) if rep else None,
            "invalid": _html.unescape(bad.group(1)) if bad else None,
            "ranked": any(p["elo"] is not None for p in players),
        })
    return out


# ---------------------------------------------------------------------- the store
class OnlineHistory:
    """Keeps the official list of your matches and their replays in data/online."""

    def __init__(self, library, busy=None):
        self.library = library
        self.busy = busy or (lambda: False)
        self.dir = os.path.join(paths.DATA_DIR, "online")
        self.rep_dir = paths.online_replay_dir()
        os.makedirs(self.rep_dir, exist_ok=True)
        self.index_file = os.path.join(self.dir, "index.json")
        self.lock = threading.RLock()
        data = self._load()
        self.accounts: dict[str, dict] = data.get("accounts", {})
        self.matches: dict[str, dict] = data.get("matches", {})
        self.last = data.get("last")
        self.by_key = {m["key"]: mid for mid, m in self.matches.items() if m.get("key")}
        self.state = {"running": False, "phase": "idle", "message": "", "done": 0, "total": 0, "error": None}
        self.listeners = []
        self._stop = False
        self._names = None
        self._ids = None
        self._det = None
        self._tidx = None

    # ------------------------------------------------------------------ storage
    def _load(self) -> dict:
        try:
            with open(self.index_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save(self):
        with self.lock:
            data = {"version": 1, "accounts": self.accounts, "matches": self.matches, "last": self.last}
            tmp = self.index_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.index_file)

    def emit(self):
        for cb in list(self.listeners):
            try:
                cb("online", self.status())
            except Exception:
                pass

    # ------------------------------------------------------------------ who you are
    def detected(self) -> list[dict]:
        now = time.time()
        if self._det is None or now - self._det[0] > 60:
            self._det = (now, detect_accounts())
        return self._det[1]

    def account_ids(self) -> list[int]:
        now = time.time()
        if self._ids is None or now - self._ids[0] > 60:
            chosen = [int(a) for a in settings_mod.load().get("online", {}).get("accounts") or [] if str(a).isdigit()]
            self._ids = (now, chosen or [a["id"] for a in self.detected()])
        return self._ids[1]

    def forget_accounts(self):
        """Settings changed: look the accounts up again."""
        self._ids = None
        self._names = None
        self._det = None

    def my_names(self) -> set[str]:
        """Every name your accounts used in a match War Room knows about."""
        if self._names is None:
            ids = set(self.account_ids())
            names = set()
            for m in self.matches.values():
                for p in m.get("players", []):
                    if p["id"] in ids and p.get("name"):
                        names.add(p["name"])
            self._names = names
        return self._names

    def hint(self, key: str | None) -> dict | None:
        """The server's record of the match a downloaded replay belongs to."""
        return self.hint_for(self.by_key.get(key) if key else None)

    def find(self, start_epoch: float, names: set[str]) -> str | None:
        """The listed match a replay you saved belongs to, by start time and players.

        For matches whose replay the server no longer has, so there is no download to compare."""
        if not start_epoch or not names:
            return None
        if self._tidx is None:
            idx: dict[int, list] = {}
            for mid, m in self.matches.items():
                st = _start_epoch(m)
                if st:
                    idx.setdefault(int(st // 3600), []).append((st, mid))
            self._tidx = idx
        best = None
        h = int(start_epoch // 3600)
        for hour in (h - 1, h, h + 1):
            for st, mid in self._tidx.get(hour, []):
                d = abs(st - start_epoch)
                if d > 300:
                    continue
                theirs = {p["name"].casefold() for p in self.matches[mid].get("players", [])}
                if theirs and len(theirs & names) >= min(2, len(theirs)) and (best is None or d < best[0]):
                    best = (d, mid)
        return best[1] if best else None

    def hint_for(self, mid: str | None) -> dict | None:
        m = self.matches.get(mid) if mid else None
        if not m:
            return None
        ids = set(self.account_ids())
        me = next((p for p in m.get("players", []) if p["id"] in ids), None)
        st = _start_epoch(m)
        played_at = _dt.datetime.fromtimestamp(st).isoformat() if st else None
        won = me.get("won") if me else None
        return {
            "match_id": int(mid), "url": f"{STRATA}/zh/match/{mid}", "type": m.get("type"),
            "ranked": m.get("ranked"), "invalid": m.get("invalid"), "duration_s": m.get("duration_s"),
            "played_at": played_at, "me_name": me["name"] if me else None, "me_id": me["id"] if me else None,
            "elo": me.get("elo") if me else None,
            "result": "win" if won is True else "loss" if won is False else None,
            "players": [{"name": p["name"], "id": p["id"], "general": general_name(p.get("general")),
                         "label": p.get("general"), "won": p.get("won"), "team": p.get("team"), "elo": p.get("elo")}
                        for p in m.get("players", [])],
        }

    def result_only(self, linked: set[int]) -> list[dict]:
        """Matches War Room has no replay for (the server keeps replays only for recent months),
        shaped like library games so they count in your record and show in the list."""
        ids = set(self.account_ids())
        out = []
        with self.lock:
            items = list(self.matches.items())
        for mid, m in items:
            if int(mid) in linked:
                continue
            me = next((p for p in m.get("players", []) if p["id"] in ids), None)
            if not me:
                continue
            st = _start_epoch(m)
            mates = [p for p in m["players"] if p is not me and p.get("team") == me.get("team")]
            opps = [p for p in m["players"] if p is not me and p.get("team") != me.get("team")]
            won = me.get("won")
            out.append({
                "id": f"go{mid}", "official_only": True, "match_id": int(mid), "url": f"{STRATA}/zh/match/{mid}",
                "played_at": _dt.datetime.fromtimestamp(st).isoformat() if st else None,
                "duration_s": m.get("duration_s") or 0, "map": m.get("map") or "Unknown map",
                "mode": _mode_of(m.get("type")), "result": "win" if won else "loss" if won is False else "unknown",
                "result_source": "GeneralsOnline", "official_result": "win" if won else "loss" if won is False else None,
                "me": _brief(me), "opponents": [_brief(p) for p in opps], "mates": [_brief(p) for p in mates],
                "ranked": bool(m.get("ranked")), "elo": me.get("elo"), "invalid": m.get("invalid"),
                "no_replay": not m.get("replay_url"),
            })
        return out

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        with self.lock:
            ms = list(self.matches.values())
        have = sum(1 for m in ms if m.get("file"))
        can = sum(1 for m in ms if m.get("replay_url"))
        missing = sum(1 for m in ms if not m.get("replay_url") or m.get("dl") == "missing")
        detected = self.detected()
        chosen = settings_mod.load().get("online", {}).get("accounts") or []
        reading = dict(self.library.progress) if self.library.scanning else None
        return {**self.state, "matches": len(ms), "replays": have, "with_replay": can, "missing": missing, "reading": reading,
                "last": self.last, "auto": settings_mod.load().get("online", {}).get("auto_sync", True),
                "accounts": [{"id": int(k), **{x: v.get(x) for x in ("name", "known", "complete", "synced_at", "matches")}}
                             for k, v in self.accounts.items()],
                "detected": detected, "chosen": chosen}

    # ------------------------------------------------------------------ sync
    def sync(self, full: bool = False) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.state = {"running": True, "phase": "list", "message": "Starting", "done": 0, "total": 0, "error": None}
            self._stop = False
        threading.Thread(target=self._run, args=(full,), name="online-sync", daemon=True).start()
        return True

    def stop(self):
        self._stop = True

    def _wait_while_busy(self):
        """Never compete with a match for the network or the CPU."""
        waited = False
        while self.busy() and not self._stop:
            if not waited:
                self.state["message"] = "Paused while you play"
                self.emit()
                waited = True
            time.sleep(3)

    def _run(self, full: bool):
        _lower_thread_priority()
        try:
            ids = self.account_ids()
            if not ids:
                self.state["error"] = "No GeneralsOnline account found on this PC. Log in to GeneralsOnline once, or add your account number in Settings."
                return
            client = Strata()
            for pid in ids:
                if self._stop:
                    break
                self._list(client, pid, full)
            self._names = None
            self._download_all()
            self._fetch_details(client)
            self.state.update(phase="analyze", message="Matching your saved replays with the server's records")
            self.emit()
            self.library.link_official()
            self.last = time.time()
            self._save()
            n = len(self.matches)
            self.state["message"] = f"Up to date: {n} GeneralsOnline matches"
        except StrataChanged as e:
            self.state["error"] = str(e)
        except urllib.error.URLError as e:
            self.state["error"] = f"Couldn't reach {STRATA.split('//')[1]} ({getattr(e, 'reason', e)}). War Room will try again later."
        except Exception as e:
            self.state["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            self.state["running"] = False
            self.state["phase"] = "idle"
            self.emit()

    def _list(self, client: Strata, pid: int, full: bool):
        acc = self.accounts.setdefault(str(pid), {})
        self.state.update(phase="list", message="Looking up your account")
        self.emit()
        try:
            prof = client.profile(pid)
            acc.update(name=prof["name"], known=prof["known"])
        except Exception:
            pass
        caught_up = acc.get("complete") and not full
        added = 0
        for n, rows in client.match_pages(pid):
            if self._stop:
                return
            self._wait_while_busy()
            known = sum(1 for r in rows if str(r["id"]) in self.matches)
            new = 0
            with self.lock:
                for r in rows:
                    key = str(r["id"])
                    old = self.matches.get(key)
                    if old:
                        # results and invalidations can be settled after the match was first listed
                        for f in ("players", "invalid", "ranked", "duration_s", "end_utc", "type", "map"):
                            if r.get(f) is not None:
                                old[f] = r[f]
                        if r.get("replay_url") and not old.get("replay_url"):
                            old["replay_url"] = r["replay_url"]
                        old.setdefault("accounts", [])
                        if pid not in old["accounts"]:
                            old["accounts"].append(pid)
                        continue
                    self.matches[key] = r | {"accounts": [pid]}
                    new += 1
            added += new
            self.state.update(message=f"Reading {acc.get('name') or pid}'s match list: page {max(n, 1)}, {added} new")
            self.emit()
            if n % 5 == 0:
                self._save()
            if caught_up and known:
                break       # newest first: from here on War Room already has every match
        else:
            acc["complete"] = True
        acc["synced_at"] = time.time()
        acc["matches"] = sum(1 for m in self.matches.values() if pid in m.get("accounts", []))
        self._tidx = None
        self._names = None
        self._save()

    def _download_all(self):
        with self.lock:
            todo = [m for m in self.matches.values()
                    if m.get("replay_url") and not self._have(m) and m.get("dl") != "missing" and m.get("tries", 0) < 3]
        todo.sort(key=lambda m: m.get("end_utc") or "", reverse=True)      # newest games first
        total = len(todo)
        self.state.update(phase="download", done=0, total=total, message=f"Downloading {total} replays" if total else "")
        self.emit()
        if not total:
            return
        for i in range(0, total, BATCH):
            if self._stop:
                break
            self._wait_while_busy()
            batch = todo[i:i + BATCH]
            with ThreadPoolExecutor(max_workers=3) as pool:
                for _ in pool.map(self._download, batch):
                    self.state["done"] += 1
                    if self.state["done"] % 10 == 0:
                        self.state["message"] = f"Downloaded {self.state['done']} of {total} replays"
                        self.emit()
            self._save()
            # read this batch now so the games show up while the rest downloads
            self.state.update(phase="analyze", message=f"Reading replays ({self.state['done']} of {total} downloaded)")
            self.emit()
            self.library.scan()
            self.state["phase"] = "download"
        self.state["phase"] = "analyze"

    def _fetch_details(self, client: Strata, cap: int = DETAILS_PER_RUN):
        """End-of-match numbers for your matches: ranked games first, then the newest. A few hundred per run,
        so a long history fills in over a few runs without hammering the site."""
        with self.lock:
            todo = [m for m in self.matches.values() if "details" not in m and m.get("details_tries", 0) < 2]
        ranked = sorted((m for m in todo if m.get("ranked")), key=lambda m: m.get("end_utc") or "", reverse=True)
        rest = sorted((m for m in todo if not m.get("ranked")), key=lambda m: m.get("end_utc") or "", reverse=True)
        todo = (ranked + rest)[:cap]
        if not todo:
            return
        self.state.update(phase="details", done=0, total=len(todo), message=f"Reading end-of-match numbers for {len(todo)} matches")
        self.emit()
        for i, m in enumerate(todo):
            if self._stop:
                break
            self._wait_while_busy()
            try:
                m["details"] = client.match_details(m["id"])
            except StrataChanged:
                raise
            except Exception:
                m["details_tries"] = m.get("details_tries", 0) + 1
            self.state["done"] = i + 1
            if (i + 1) % 25 == 0:
                self.state["message"] = f"Read end-of-match numbers for {i + 1} of {len(todo)} matches"
                self.emit()
                self._save()
            time.sleep(0.5)
        self._save()

    def opponent(self, pid: int, family: str = "") -> dict:
        """An opponent's public record on GeneralsOnline, for the game report (never before or during a
        match: the server refuses while you're in one). Their latest 125 matches, cached for a day."""
        from .features import map_family
        path = os.path.join(self.dir, "opponents.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}
        hit = cache.get(str(pid))
        if not hit or time.time() - hit.get("t", 0) > 86400:
            client = Strata()
            prof = client.profile(pid)
            rows = []
            for n, page in client.match_pages(pid):
                rows += page
                if n >= 1:
                    break
            hit = {"t": time.time(), "profile": prof, "rows": [{k: r.get(k) for k in ("id", "end_utc", "map", "type", "ranked", "players", "duration_s")} for r in rows]}
            cache[str(pid)] = hit
            cache = dict(sorted(cache.items(), key=lambda kv: -kv[1].get("t", 0))[:200])
            try:
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(cache, f)
                os.replace(tmp, path)
            except OSError:
                pass
        rows = {r["id"]: r for r in hit["rows"]}.values()
        gens, here, rating, form = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), None, []
        for r in sorted(rows, key=lambda r: r.get("end_utc") or "", reverse=True):
            me = next((p for p in r.get("players", []) if p["id"] == pid), None)
            if not me or me.get("won") is None or (r.get("type") or "").strip() != "1v1":
                continue
            g = general_name(me.get("general")) or me.get("general") or "?"
            gens[g][0 if me["won"] else 1] += 1
            if family and map_family(r.get("map")) == family:
                here[g][0 if me["won"] else 1] += 1
            if rating is None and me.get("rating"):
                rating = me["rating"] + (me.get("elo") or 0)
            if len(form) < 10:
                form.append("W" if me["won"] else "L")
        table = lambda d: sorted(({"general": g, "wins": w, "losses": l} for g, (w, l) in d.items()), key=lambda x: -(x["wins"] + x["losses"]))
        wins = sum(w for w, _ in gens.values())
        total = sum(w + l for w, l in gens.values())
        return {"id": pid, "name": hit["profile"].get("name"), "known": hit["profile"].get("known", [])[:6], "rating": rating,
                "games": total, "wins": wins, "generals": table(gens)[:6], "here": table(here)[:6], "form": form,
                "url": f"{STRATA}/zh/player/{pid}"}

    def outcome_for(self, match_id, pid=None, name=None) -> dict:
        """Your (or any player's) end-of-match numbers for a listed match, as features."""
        from .features import outcomes
        m = self.matches.get(str(match_id)) if match_id is not None else None
        if not m or not m.get("details"):
            return {}
        if pid is None and name is None:
            ids = set(self.account_ids())
            me = next((p for p in m.get("players", []) if p["id"] in ids), None)
            pid = me["id"] if me else None
        return outcomes(m["details"], pid, name)

    def _have(self, m: dict) -> bool:
        return bool(m.get("file")) and os.path.isfile(os.path.join(self.rep_dir, m["file"]))

    def _download(self, m: dict):
        if self._stop:
            return
        while self.busy() and not self._stop:
            time.sleep(3)
        url = m["replay_url"]
        if not url.startswith(REPLAY_HOST):
            m["dl"] = "missing"
            return
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if data[:6] != b"GENREP" or len(data) < 200:
                m["dl"] = "missing"
                return
            month = (m.get("end_utc") or "0000-00")[:7]
            rel = f"{month}/{m['id']}.rep"
            dest = os.path.join(self.rep_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            head = read_header(dest)
            with self.lock:
                m["file"] = rel
                m["key"] = head.match_key
                m["dl"] = "ok"
                self.by_key[head.match_key] = str(m["id"])
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                m["dl"] = "missing"
            else:
                m["tries"] = m.get("tries", 0) + 1
        except Exception:
            m["tries"] = m.get("tries", 0) + 1
        time.sleep(0.1)


GENERAL_INFO = {
    "USA": ("USA", "USA"), "Air Force General": ("Air", "USA"), "Laser General": ("Laser", "USA"),
    "Superweapon General": ("SW", "USA"), "China": ("China", "China"), "Infantry General": ("Infantry", "China"),
    "Nuke General": ("Nuke", "China"), "Tank General": ("Tank", "China"), "GLA": ("GLA", "GLA"),
    "Demolition General": ("Demo", "GLA"), "Stealth General": ("Stealth", "GLA"), "Toxin General": ("Toxin", "GLA"),
}


def _brief(p: dict) -> dict:
    g = general_name(p.get("general"))
    short, side = GENERAL_INFO.get(g, (p.get("general") or "?", ""))
    return {"name": p.get("name"), "general": g or (p.get("general") or "Unknown"), "short": short, "side": side,
            "color": None, "apm": None, "kind": "human"}


def _mode_of(typ: str | None) -> str:
    """War Room's name for Strata's match type ("4 Player FFA" -> "FFA (4)"); broken rosters -> "Other"."""
    t = (typ or "").strip()
    ffa = re.fullmatch(r"(\d+) Player FFA", t)
    if ffa:
        return f"FFA ({ffa.group(1)})"
    return t if re.fullmatch(r"\d+(v\d+)+", t) else "Other"


def _start_epoch(m: dict) -> float | None:
    """When a listed match started (Strata gives the end, in UTC)."""
    if not m.get("end_utc"):
        return None
    try:
        end = _dt.datetime.strptime(m["end_utc"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=_dt.timezone.utc)
    except ValueError:
        return None
    return end.timestamp() - (m.get("duration_s") or 0)


def _lower_thread_priority():
    """Background work runs below the game so it never costs you frames."""
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetThreadPriority(k.GetCurrentThread(), -2)       # THREAD_PRIORITY_LOWEST
    except Exception:
        pass
