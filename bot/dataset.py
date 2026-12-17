"""Data plumbing for the final imitation training set (3 Nov): scope, verdicts, split, weights, manifest.

Nothing here depends on how inputs or labels are defined (bot/imitate.py, bot/extract.py label code).

    python -m bot.dataset scope  [--out games.txt]      the in-scope game list, with the funnel counts
    python -m bot.dataset build  DATA_DIR               DATA_MANIFEST.json for an extraction output folder
    python -m bot.dataset check  DATA_DIR               what the trainer runs before it starts (exit 1 = refuse)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict

INDEX = os.environ.get("WARROOM_INDEX", r"C:\WarRoomBot\wrdata\builds\index.json")
REPLAY_DIRS = [r"C:\WarRoomBot\wrdata\builds\replays", r"C:\WarRoomBot\data\uvu_cxn\replays",
               r"C:\WarRoomBot\data\window_replays", r"C:\WarRoomBot\data\strata_3oils_replays"]
# (3 Nov) source (a): the checked online replays (GeneralsOnline downloads, plain .rep, CRC-verified by the replay checker).
# Only verdict "kept" games; maps the review marked invalid (cheat maps) are left out. Stage 1 only.
ONLINE_DIR = r"C:\WarRoomBot\replays_online_lowecon"
MAP_REVIEW = r"C:\WarRoomBot\data\map_review.json"
ONLINE_GENERAL = {"USA": "USA", "USA Laser": "Laser General", "USA Super Weapon": "Superweapon General", "USA Airforce": "Air Force General"}
MANIFEST = "DATA_MANIFEST.json"
MANIFEST_VERSION = 1

# --- the stages (3 Nov). "no money" only means low economy (no supply piles, 4 oil derricks on the maps parsed);
# USA = vanilla USA, Laser and Superweapon General; Air Force General is out.
SCOPE_GENERALS = ("USA", "Laser General", "Superweapon General")
SCOPE_INI = "81fb5632"            # game-version suffix: the rules files the engine build was made for
SCOPE_MIN_S = 180
CXN_MAPS = ("!1v1 cxn 3 oils", "!1v1 cxn - no rules", "[nomoney] !1v1 cxn", "!1v1 cxn", "!!1v1 cxn", "!1v1 cxn ap official")
LOW_ECON_MAPS = ("! 1v1  no money - no aur sw", "! 1v1  no money - no cheat", "[NoMoney] 1v1 Survival",
                 "1v1 nomoney survival special edit  by thelegend27", "[nomoney] !1v1 cxn")   # pending the map review
STAGES = {
    1: {"name": "low-economy maps, any matchup with a USA seat (the USA seats are trained on)", "maps": LOW_ECON_MAPS,
        "need": "any", "cash": None, "top": False},
    2: {"name": "CXN family, USA v USA", "maps": CXN_MAPS, "need": "both", "cash": 10000, "top": False},
    3: {"name": "CXN 3 oils, USA v USA, top players (Glicko-2 >= TOP_RATING, rd < TOP_RD, >= TOP_GAMES games), wins and losses",
        "maps": ("!1v1 cxn 3 oils",), "need": "both", "cash": 10000, "top": True},     # "top" = good_players below
}
# 3 Nov (the cut for the v6 retrain, the fix list): replaces "auto_good.json or ladder rating >= 1700"
# (4 Nov) WARROOM_SKILL: the trainer's copy on another machine (Modal: /data/skill.json, bot/modal_train.py)
SKILL = os.environ.get("WARROOM_SKILL", r"C:\WarRoomBot\data\strata_players\skill.json")
TOP_RATING, TOP_RD, TOP_GAMES = 1700.0, 150.0, 10     # 3 Nov 21:20: "loosen" (1900/100/20 gave 34 seats, 13 players)
GOOD_RATING = 1700                  # the old cut, kept for good_players_old (comparisons only)
AUTO_GOOD = r"C:\WarRoomBot\data\uvu_cxn\auto_good.json"


def good_player_ids() -> set:
    """(3 Nov) stage 3's players: those in auto_good.json (the rating tool's automatic picks)."""
    try:
        with open(AUTO_GOOD, encoding="utf-8") as f:
            return {int(p["id"]) for p in json.load(f)}
    except OSError:
        return set()


def good_players(index: dict, cut=None) -> set:
    """Stage 3's players: Glicko-2 rating >= TOP_RATING, rd < TOP_RD, >= TOP_GAMES games in skill.json, or the given
    cut = (rating, rd, games). A missing skill.json raises: an empty set would silently train stage 3 on nobody."""
    r_min, rd_max, g_min = (TOP_RATING, TOP_RD, TOP_GAMES) if cut is None else cut
    with open(SKILL, encoding="utf-8") as f:
        sk = json.load(f)["players"]
    return {int(k) for k, v in sk.items()
            if v.get("rating", 0) >= r_min and v.get("rd", 1e9) < rd_max and v.get("games", 0) >= g_min}


def top_cut_stage3(man: dict, cut, index: dict | None = None) -> tuple:
    """(4 Nov, Q38: "use a larger, looser set") stage 3 under another player cut, for one training run; the
    manifest is not changed. The seats are the manifest's seats on STAGES[3]'s maps that are in stage 2 or 3 (that is
    STAGES[3]'s other conditions: CXN family, both seats USA, 10000 cash, and the filters every stage shares) whose
    player passes cut = (rating, rd, games) in skill.json (good_players). The split stays the manifest's (one player split
    for every stage, so a held-out player stays held out); the weights are build_manifest's for stage 3: game_weights
    over the selected games' index players, with the manifest's stage-3 cap. At the manifest's own cut (TOP_RATING,
    TOP_RD, TOP_GAMES) this is the manifest's stage 3, files and weights (tests/test_top_cut_4nov.py).
    The index is load_index() (WARROOM_INDEX alone): the trainer's machines have bot/ only (4 Nov: load_index_players
    stopped the first hosta check with "No module named 'warroom'"), and source (a) is stage 1 only. Every stage-2/3 game
    must be in it (raises otherwise: an unknown map would drop the game silently).
    -> ({basename: manifest record}, {basename: stage-3 weight})"""
    index = load_index() if index is None else index
    good, maps = good_players(index, cut), set(STAGES[3]["maps"])
    s23 = {k: m for k, m in man["files"].items() if {2, 3} & {int(s) for s in m["stages"]}}
    missing = sorted({str(m["gid"]) for m in s23.values()} - set(index))
    if missing:
        raise RuntimeError(f"top_cut_stage3: {len(missing)} stage-2/3 games are not in the index {INDEX} ({missing[:3]}): "
                           f"their maps and players are unknown")
    use = {k: m for k, m in s23.items() if index[str(m["gid"])].get("map") in maps
           and m.get("player") is not None and int(m["player"]) in good}
    gids = {str(m["gid"]) for m in use.values()}
    games = {g: {"players": [p.get("id") for p in index[g]["players"]], "dur": index[g].get("dur")} for g in gids}
    opt = man.get("options") or {}
    cap = (opt.get("cap_by_stage") or {}).get("3", opt.get("player_cap", 0.05))
    w = game_weights(games, cap, bool(opt.get("by_time")))
    return use, {k: round(w[str(m["gid"])], 6) for k, m in use.items()}


def good_players_old(index: dict) -> set:
    """(before 3 Nov's cut) auto_good.json, the manual "good" marks (ratings.json), and every player whose ladder rating in any indexed game is
    >= GOOD_RATING (the 3-oils games carry no rating of their own, the same player's other games do)."""
    ids = good_player_ids()
    try:
        with open(os.path.join(os.path.dirname(AUTO_GOOD), "ratings.json"), encoding="utf-8") as f:
            ids |= {int(k) for k, v in json.load(f).items() if v.get("rating") == "good"}
    except OSError:
        pass
    for g in index.values():
        for p in g.get("players", []):
            if (p.get("rating") or 0) >= GOOD_RATING:
                ids.add(int(p["id"]))
    return ids


def is_good(p: dict, auto: set) -> bool:
    return int(p.get("id", -1)) in auto


def atomic_json(path: str, obj, **kw) -> None:
    """Write beside, then os.replace: a reader never sees a half-written file."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def atomic_text(path: str, text: str) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def md5_file(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- provenance
_prov: dict | None = None


def vocab_dir() -> str:
    """The vocabulary folder: imitate.TRAINER_DATA's rule (WARROOM_VOCAB, else WARROOM_TRAINER's UserData\\WarRoom)."""
    from bot import ladder
    return os.environ.get("WARROOM_VOCAB", os.path.join(ladder.TRAINER, "UserData", "WarRoom"))


def provenance() -> dict:
    """Exe md5, the canonical vocabulary md5s and the code's git hash (+ whether the tree was dirty). Cached."""
    global _prov
    if _prov is None:
        from bot import ladder
        exe = os.path.join(ladder.TRAINER, os.environ.get("WARROOM_EXTRACT_EXE", "WarRoomTrainer.exe"))
        # (4 Nov) the vocabularies the trainer reads (imitate.TRAINER_DATA: WARROOM_VOCAB, else the trainer's own), so the
        # gate checks the files the run learns its names from, not the trainer folder's copy
        vdir = vocab_dir()
        voc = {k: md5_file(os.path.join(vdir, k + ".json")) for k in ("templates", "upgrades", "powers", "sciences")
               if os.path.isfile(os.path.join(vdir, k + ".json"))}
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        try:
            git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
            dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "bot", "warroom"], cwd=root,
                                        capture_output=True, text=True, timeout=20).stdout.strip())
        except Exception:
            git, dirty = "", None
        _prov = {"exe_md5": md5_file(exe) if os.path.isfile(exe) else "", "vocab_md5": voc, "git": git, "git_dirty": dirty}
    return _prov


def verdict_ok(v: dict) -> bool:
    """A game is CRC-verified when the simulation exited 0 (no mismatch, replay opened) and every seat's
    observations reach the end of its decisions (no cut). Prefixes of cut games are NOT verified."""
    sim = v.get("sim") or {}
    if sim.get("returncode") != 0 or sim.get("cannot_open"):
        return False
    return bool(v.get("slots")) and all(s.get("ok") for s in v["slots"].values())


# ---------------------------------------------------------------------------------------------- scope
def replay_path(gid) -> str | None:
    for d in REPLAY_DIRS:
        p = os.path.join(d, f"{gid}.rep.gz")
        if os.path.isfile(p):
            return p
    o = _online().get(str(gid))
    if o and os.path.isfile(o["path"]):
        return o["path"]               # a plain .rep (bot.extract opens both)
    return None


def engine_versions() -> set:
    """The game versions the extraction build re-simulates by default (bot/extract.py COMPATIBLE)."""
    from bot.extract import COMPATIBLE
    return set(COMPATIBLE)


def stage_seats(stage: int, index: dict | None = None, check_disk=True, compatible_only=True):
    """-> (seats ["gid_slot", ...], funnel [(step, n games)], missing [gid]) for a stage in STAGES. A seat is trained on
    when its own general is in SCOPE_GENERALS (and, if the stage says so, it carries the top flag). need="any": one USA
    seat makes the game count; need="both": both seats must be USA. `missing` = games that pass every step but have
    no replay on disk."""
    c = STAGES[stage]
    if index is None:
        index = load_index_players()
    ok_versions = engine_versions() if compatible_only else None
    usa = lambda p: p.get("general") in SCOPE_GENERALS
    steps = [("indexed, stage maps", lambda g: stage == 1 if g.get("online") else g.get("map") in c["maps"]),
             ("1v1 (2 players)", lambda g: len(g.get("players", [])) == 2),
             ("a USA seat" if c["need"] == "any" else "both seats USA",
              lambda g: (any if c["need"] == "any" else all)(usa(p) for p in g["players"])),
             ("ini " + SCOPE_INI, lambda g: str(g.get("version", "")).endswith("-" + SCOPE_INI)),
             ("start cash " + (str(c["cash"]) if c["cash"] else "any"), lambda g: c["cash"] is None or g.get("cash") == c["cash"]),
             (">= %d s" % SCOPE_MIN_S, lambda g: (g.get("dur") or 0) >= SCOPE_MIN_S)]
    if ok_versions:
        steps.append(("engine-compatible version", lambda g: g.get("version") in ok_versions))
    cur, funnel = list(index.values()), []
    for name, fn in steps:
        cur = [g for g in cur if fn(g)]
        funnel.append((name, len(cur)))
    auto = good_players(index) if c["top"] else set()
    missing = sorted(str(g["id"]) for g in cur if check_disk and replay_path(g["id"]) is None)
    if check_disk:
        cur = [g for g in cur if replay_path(g["id"]) is not None]
        funnel.append(("replay on disk", len(cur)))
    seats = sorted(f"{g['id']}_{p['slot']}" for g in cur for p in g["players"] if usa(p) and (not c["top"] or is_good(p, auto)))
    funnel.append(("USA seats" + (", good players" if c["top"] else ""), len(seats)))
    return seats, funnel, missing


def all_stage_seats(index=None, **kw):
    """-> ({stage: seats}, {stage: funnel}, {stage: missing})."""
    if index is None:
        index = load_index_players()
    out = {st: stage_seats(st, index, **kw) for st in STAGES}
    return {st: o[0] for st, o in out.items()}, {st: o[1] for st, o in out.items()}, {st: o[2] for st, o in out.items()}


# ---------------------------------------------------------------------------------------------- split
def split_players(player_ids, frac: float = 0.05, seed: str = "warroom-split-1") -> set:
    """Whole players held out: a deterministic hash of (seed, id); about `frac` of the players, at least 1."""
    ids = sorted({str(p) for p in player_ids})
    ranked = sorted(ids, key=lambda p: zlib.crc32(f"{seed}/{p}".encode()))
    return set(ranked[: max(1, round(frac * len(ids)))])


def make_split(files: dict, player_frac: float = 0.05, game_frac: float = 0.05, seed: str = "warroom-split-1",
               max_games: int = 10) -> dict:
    """files: {path: {"gid", "player"}} -> {path: "train" | "val_game" | "val_player"}.
    Players first: a held-out player's seats are "val_player". The OTHER seat of such a game is "unused" (in no set:
    it would put a train-player into the unseen-player test, and its game into train would leak the held-out seat's
    game). The rest is split by GAME (both seats of a game together) into train / "val_game".
    Held-out players are drawn among players with at most `max_games` games, so no regular is removed from train.
    ONE split serves all stages: pass the stage-1 files (stage 2 is a subset), so a player held out of stage 1 is also
    held out of stage 2 and the stage-1 pre-training never sees the players the later stages are tested on."""
    games_of = Counter()
    for m in files.values():
        if m.get("player") is not None:
            games_of[str(m["player"])] += 1
    light = [p for p, n in games_of.items() if n <= max_games]
    held = split_players(light, player_frac * len(games_of) / max(1, len(light)), seed)
    hgames = {m["gid"] for m in files.values() if str(m.get("player")) in held}
    rest = sorted({m["gid"] for m in files.values()} - hgames)
    rest_sorted = sorted(rest, key=lambda g: zlib.crc32(f"{seed}/game/{g}".encode()))
    vg = set(rest_sorted[: max(1, round(game_frac * len(rest)))])
    return {p: (("val_player" if str(m.get("player")) in held else "unused") if m["gid"] in hgames
                else "val_game" if m["gid"] in vg else "train") for p, m in files.items()}


# ---------------------------------------------------------------------------------------------- weights
def game_weights(games: dict, player_cap: float = 0.05, by_time: bool = False, time_ref: float = 600.0) -> dict:
    """games: {gid: {"players": [pid, ...], "dur": seconds}} -> {gid: weight}, mean weight 1 over the games.
    player_cap: no player is in more than this share of the weighted game mass (iteratively down-weighting that
    player's games; 0 = off). A player's share = their games' weight / total weight (each game counts once per
    player in it, so the shares of all players sum to 2 in 1v1; the cap is on the share of games).
    by_time: also multiply by (dur/time_ref)**0.5 clipped to [0.5, 2]. Off by default (see report: a tuning choice)."""
    w = {g: 1.0 for g in games}
    if player_cap:
        for _ in range(50):
            tot = sum(w.values())
            mass = defaultdict(float)
            for g, m in games.items():
                for p in set(map(str, m["players"])):
                    mass[p] += w[g]
            over = {p: v / tot for p, v in mass.items() if v / tot > player_cap * 1.0001}
            if not over:
                break
            for g, m in games.items():
                f = min([player_cap / over[str(p)] for p in set(map(str, m["players"])) if str(p) in over] or [1.0])
                w[g] *= f
    if by_time:
        for g, m in games.items():
            w[g] *= min(2.0, max(0.5, ((m.get("dur") or time_ref) / time_ref) ** 0.5))
    s = sum(w.values())
    return {g: v * len(w) / s for g, v in w.items()} if s else w


def shares(games: dict, w: dict | None = None, top: int = 5) -> dict:
    """Largest player shares of the (weighted) games, for the before/after report."""
    tot = sum((w or {}).get(g, 1.0) for g in games)
    mass = defaultdict(float)
    for g, m in games.items():
        for p in set(map(str, m["players"])):
            mass[p] += (w or {}).get(g, 1.0)
    top_ = sorted(mass.values(), reverse=True)
    return {"top1": top_[0] / tot, f"top{top}": sum(top_[:top]) / tot, "players": len(mass)}


# ---------------------------------------------------------------------------------------------- manifest
_online_cache: dict | None = None


def _online() -> dict:
    """{gid: {"path", "game": index-style entry}} for source (a), built from the checker's manifest.json + check_log.jsonl."""
    global _online_cache
    if _online_cache is None:
        out = {}
        try:
            from warroom.replay import read_header
            with open(os.path.join(ONLINE_DIR, "manifest.json"), encoding="utf-8") as f:
                man = json.load(f)
            try:
                with open(MAP_REVIEW, encoding="utf-8") as f:
                    bad = {k for k, v in json.load(f).items() if not v.get("valid", True)}
            except OSError:
                bad = set()
            kept = set()
            with open(os.path.join(ONLINE_DIR, "check_log.jsonl"), encoding="utf-8") as f:
                for ln in f:
                    r = json.loads(ln)
                    if r.get("verdict") == "kept":
                        kept.add(str(r["game"]))
            for gid in sorted(kept):
                m = man.get(gid)
                if not m or m.get("map_name") in bad:
                    continue
                path = os.path.join(ONLINE_DIR, m["file"])
                if not os.path.isfile(path):
                    continue
                h = read_header(path)
                humans = [s for s in h.slots if s.kind == "human"]
                if len(humans) != 2 or len(m["seats"]) != 2:
                    continue
                pl = [{"id": 10 ** 10 + zlib.crc32(s.name.lower().encode()), "name": s.name, "slot": s.index,
                       "general": ONLINE_GENERAL.get(g, g), "side": g.split()[0], "won": None, "top": False}
                      for s, g in zip(humans, m["seats"])]
                out[gid] = {"path": path, "game": {"id": int(gid), "map": m["map_name"], "dur": m["length_s"], "cash": h.start_cash,
                                                   "version": f"{h.exe_crc:08x}-{h.ini_crc:08x}", "players": pl, "online": True}}
        except OSError:
            pass
        _online_cache = out
    return _online_cache


def load_index() -> dict:
    """The index's games (WARROOM_INDEX), without source (a): needs nothing outside bot/, so it runs on the trainer's
    machines (Modal ships bot/ alone, bot/modal_train.py)."""
    with open(INDEX, encoding="utf-8") as f:
        return json.load(f)["games"]


def load_index_players() -> dict:
    """The index plus source (a) (online games not in the index; stage 1 only, see stage_seats). Source (a) needs the
    warroom package (the PC's build machine)."""
    games = load_index()
    for gid, o in _online().items():
        games.setdefault(gid, o["game"])
    return games


def extend_split(sp: dict, files: dict, old_manifest: str) -> dict:
    """(3 Nov) Stages 2/3 added after stage 1 trained: the stage-1 manifest's split is kept for every file it lists, and
    the new games follow it. held = the old held-out players + new players (never in the old manifest) that make_split
    held out; a player the old manifest trained on (train/val_game) is never held out. Per new game: a seat of a held
    player -> val_player and its other seats -> unused; otherwise the game goes to make_split's train/val_game choice,
    or train when make_split had tied the game to a player that is no longer held."""
    old = json.load(open(old_manifest, encoding="utf-8"))["files"]
    old_held = {str(m["player"]) for m in old.values() if m["split"] == "val_player"}
    old_seen = {str(m["player"]) for m in old.values() if m["split"] in ("train", "val_game")}
    new_held = {str(files[k]["player"]) for k, s in sp.items() if s == "val_player" and k not in old}
    held = old_held | (new_held - old_seen - {str(m["player"]) for m in old.values()})
    out = {k: old[k]["split"] for k in sp if k in old}
    by_game = defaultdict(list)
    for k in sp:
        if k not in old:
            by_game[files[k]["gid"]].append(k)
    for gid, ks in by_game.items():
        if any(str(files[k]["player"]) in held for k in ks):
            for k in ks:
                out[k] = "val_player" if str(files[k]["player"]) in held else "unused"
        else:
            g = {sp[k] for k in ks} & {"train", "val_game"}
            choice = "val_game" if g == {"val_game"} else "train"
            for k in ks:
                out[k] = choice
    return out


def build_manifest(data_dir: str, player_frac=0.05, game_frac=0.05, player_cap=0.05, by_time=False,
                   scope: dict | None = None, require_verified=True, write=True, keep_split_from: str = "", cap_by_stage: dict | None = None) -> dict:
    """Scan an extraction folder (<gid>_<slot>.npz + <gid>.verdict.json), apply the filters, split, weight, write
    DATA_MANIFEST.json beside the shards. Decision counts are read from the npz files after every filter.
    scope = {stage: ["gid_slot", ...]} from all_stage_seats(). A seat is kept when it is in any stage; each file lists
    its "stages". ONE player split covers the union (so a player held out of stage 1 is held out of stages 2 and 3);
    weights are computed within each stage's games. scope=None keeps every seat as stage 1 (tests)."""
    import numpy as np
    index = load_index_players()
    seat_stages = defaultdict(list)
    for st, seats in (scope or {}).items():
        for k in seats:
            seat_stages[k].append(int(st))
    prov = provenance()
    counts_stage = Counter()
    games, files, excluded = {}, {}, []
    vps = sorted(glob.glob(os.path.join(data_dir, "*.verdict.json")))
    t_rep = 0.0
    for i_vp, vp in enumerate(vps):
        if time.time() - t_rep >= 2.0:             # progress window (bot/jobs.py), at most every 2 s
            t_rep = time.time()
            try:
                from bot import jobs
                jobs.update("dataset_build", "dataset build", i_vp, len(vps), "games")
            except Exception:
                pass
        v = json.load(open(vp, encoding="utf-8"))
        gid = v["gid"]
        counts_stage["games with a verdict"] += 1
        if scope is not None and not any(f"{gid}_{sl}" in seat_stages for sl in v["slots"]):
            excluded.append([gid, "out of scope"]); continue
        counts_stage["in scope"] += 1
        if require_verified and not verdict_ok(v):
            excluded.append([gid, "not CRC-verified: " + v.get("why", "mismatch or cut")]); continue
        counts_stage["CRC-verified"] += 1
        ig = index.get(gid)
        if not ig:
            excluded.append([gid, "not in index"]); continue
        pl = {str(p.get("slot")): p for p in ig["players"]}
        for sl, s_ in v["slots"].items():
            key = f"{gid}_{sl}"
            if scope is not None and key not in seat_stages:
                continue                       # the other seat of the game: not a USA seat of any stage
            p = os.path.join(data_dir, key + ".npz")
            if not os.path.isfile(p):
                excluded.append([key, "no npz"]); continue
            with np.load(p) as z:
                n = int(len(z["type"]))
            files[key + ".npz"] = {"gid": gid, "slot": int(sl), "player": (pl.get(str(sl)) or {}).get("id"),
                                   "decisions": n, "md5": md5_file(p), "won": bool((pl.get(str(sl)) or {}).get("won")),
                                   "stages": seat_stages.get(key, [1])}
        games[gid] = {"players": [p.get("id") for p in ig["players"]], "dur": ig.get("dur")}
    try:
        from bot import jobs
        jobs.finish("dataset_build")
    except Exception:
        pass
    games = {g: m for g, m in games.items() if any(f["gid"] == g for f in files.values())}
    sp = make_split(files, player_frac, game_frac)
    if keep_split_from:
        sp = extend_split(sp, files, keep_split_from)
    for k, m in files.items():
        m["split"] = sp[k]
    st_list = sorted({st for m in files.values() for st in m["stages"]})
    shares_before, shares_after, weights = {}, {}, {}
    for st in st_list:
        sub = {g: games[g] for g in {m["gid"] for m in files.values() if st in m["stages"]}}
        weights[st] = game_weights(sub, (cap_by_stage or {}).get(st, player_cap), by_time)   # per-stage cap (3 Nov: stage 1 has 0, stage 3 0.05)
        shares_before[st], shares_after[st] = shares(sub), shares(sub, weights[st])
    for m in files.values():
        m["weights"] = {str(st): round(weights[st].get(m["gid"], 0.0), 6) for st in m["stages"]}

    def cnt(st):
        sel = lambda s_: [m for m in files.values() if m["split"] == s_ and st in m["stages"]]
        return {s_: {"files": len(sel(s_)), "decisions": sum(m["decisions"] for m in sel(s_))}
                for s_ in ("train", "val_game", "val_player")}
    man = {"version": MANIFEST_VERSION, **prov, "obs_note": "obs_version is in the shards' engine build (exe_md5)",
           "scope": {"stages": {str(k): {**{a: b for a, b in v.items() if a != "name"}, "name": v["name"]} for k, v in STAGES.items()},
                     "generals": SCOPE_GENERALS, "ini": SCOPE_INI, "min_s": SCOPE_MIN_S},
           "options": {"player_frac": player_frac, "game_frac": game_frac, "player_cap": player_cap, "cap_by_stage": {str(k): v for k, v in (cap_by_stage or {}).items()}, "by_time": by_time,
                       "require_verified": require_verified},
           "stages": dict(counts_stage), "split_counts": {str(st): cnt(st) for st in st_list},
           "unused_files": sum(1 for m in files.values() if m["split"] == "unused"),
           "weights_share_before": {str(k): v for k, v in shares_before.items()},
           "weights_share_after": {str(k): v for k, v in shares_after.items()},
           "excluded": excluded, "files": files}
    if write:
        atomic_json(os.path.join(data_dir, MANIFEST), man, indent=1)
    return man


def check_manifest(data_dir: str, verify_files: bool = True) -> dict:
    """The trainer's gate. Raises RuntimeError when the manifest is missing or anything in it no longer matches:
    exe md5, vocabulary md5s (against the CURRENT canonical files), and each shard's md5. Returns the manifest."""
    p = os.path.join(data_dir, MANIFEST)
    if not os.path.isfile(p):
        raise RuntimeError(f"{p} is missing: this dataset was not built with bot.dataset (refusing to train)")
    man = json.load(open(p, encoding="utf-8"))
    for k in ("exe_md5", "vocab_md5", "git", "files", "split_counts", "stages"):
        if not man.get(k):
            raise RuntimeError(f"{p}: field '{k}' is empty")
    now = provenance()
    bad = []
    if man["vocab_md5"] != now["vocab_md5"]:
        bad.append(f"vocabularies differ: {man['vocab_md5']} vs {now['vocab_md5']}")
    # the exe that extracted need not be the exe on this machine (training PC vs extraction hosts): vocab md5s are the
    # binding check; the exe is recorded and reported, and every shard's own md5 is verified below
    if verify_files:
        for k, m in man["files"].items():
            fp = os.path.join(data_dir, k)
            if not os.path.isfile(fp):
                bad.append(f"{k} missing")
            elif md5_file(fp) != m["md5"]:
                bad.append(f"{k} md5 differs")
            if len(bad) > 10:
                break
    if bad:
        raise RuntimeError(f"{p}: " + "; ".join(bad[:10]))
    return man


def manifest_files(data_dir: str) -> dict:
    """(v7) The manifest's per-file records {basename: {gid, slot, player, split, stages, weights, ...}}, read as they are
    (the run's apply_manifest call checks them)."""
    with open(os.path.join(data_dir, MANIFEST), encoding="utf-8") as f:
        return json.load(f)["files"]


def stage_files(data_dir: str, stages=(1, 2), split: str = "train") -> list:
    """(v7) The manifest's files of this split in any of these stages (their union), as paths, sorted."""
    st = {int(s) for s in stages}
    return sorted(os.path.join(data_dir, k) for k, m in manifest_files(data_dir).items()
                  if m["split"] == split and st & {int(s) for s in m["stages"]})


def seat_weights(data_dir: str, files: list, player_cap: float) -> dict:
    """(v7, train --player-cap; DESIGN_NOTES 4 Nov ~05:30) A run's own per-player cap on the seat it trains on: T5's
    examples-proportional mixing with an artificial size limit (Raffel et al. 2020, JMLR 21, Sec. 3.5.2), the source being
    the player. game_weights over the given train files with one player per file (the seat's, from the manifest), so no
    player holds more than player_cap of the files' weight. The manifest's own weights are not changed. -> {path: weight},
    mean 1 over the files."""
    pl = {k: m.get("player") for k, m in manifest_files(data_dir).items()}
    games = {}
    for f in files:
        k = os.path.basename(f)
        games[f] = {"players": [pl[k] if pl.get(k) is not None else "seat:" + k]}     # (no player id: a source of its own)
    return game_weights(games, player_cap=player_cap)


def apply_manifest(data_dir: str, files: list, max_val: int = 200, stage: int = 1, winners_only: bool = False, top_cut=None):
    """The trainer's one call. Checks the manifest (raises RuntimeError: the trainer refuses to start), then returns
    (files, train, val_game, val_player, weights) as lists of paths from `files` (+ {path: weight}); logs the decision
    counts after all filters. The held-out players are also given to bot.style, so the style books never use their games.
    top_cut = (rating, rd, games): stage 3 with that player cut instead of the manifest's (top_cut_stage3)."""
    man = check_manifest(data_dir)
    by_name = {os.path.basename(f): f for f in files}
    by_name.update({k: os.path.join(data_dir, k) for k in man["files"] if k not in by_name})
    # stage 1/2/3 = STAGES; winners_only (the stage-3 fine-tune): train files of winners only (the validation sets
    # keep both sides). The same split in every stage.
    if top_cut is not None:
        if stage != 3:
            raise ValueError(f"top_cut re-cuts stage 3's players: stage {stage} has no player cut")
        use, w_cut = top_cut_stage3(man, tuple(top_cut))
    else:
        use = {k: m for k, m in man["files"].items() if stage in m["stages"]}
    sel = {s: [by_name[k] for k, m in sorted(use.items()) if m["split"] == s and (not winners_only or s != "train" or m["won"])]
           for s in ("train", "val_game", "val_player")}
    weights = {by_name[k]: (w_cut[k] if top_cut is not None else m["weights"][str(stage)]) for k, m in use.items()}
    held = {str(m["player"]) for m in man["files"].values() if m["split"] == "val_player" and m.get("player") is not None}
    try:
        from bot import style
        style.set_held_out_players(held)
    except ImportError:
        pass
    # The counts are those of the sets returned: after the winners filter and the held-out cap. (4 Nov: they were the
    # stage's split_counts, so the stage-3 winners line printed the whole train set, 30 files where the run trained on
    # 21 winners. An absent split counts 0: a stage 3 without held-out games, the trainer takes stage 2's.)
    dec = {by_name[k]: m["decisions"] for k, m in use.items()}
    shown = {"train": sel["train"], "val_game": sel["val_game"][:max_val], "val_player": sel["val_player"][:max_val]}
    c = {s: {"files": len(v), "decisions": sum(dec[f] for f in v)} for s, v in shown.items()}
    cut_note = ""
    if top_cut is not None:
        cut_note = (f" at the cut rating >= {top_cut[0]:g}, rd < {top_cut[1]:g}, >= {top_cut[2]:g} games (skill.json md5 "
                    f"{md5_file(SKILL)[:8]}; the manifest's: {TOP_RATING:g} / {TOP_RD:g} / {TOP_GAMES:g})")
    print(f"stage {stage}{' winners' if winners_only else ''}{cut_note}: manifest OK (git {man['git'][:8]}, exe {man['exe_md5'][:8]}): train {c['train']['files']} files / {c['train']['decisions']} "
          f"decisions, val by game {c['val_game']['files']} / {c['val_game']['decisions']}, val by player {c['val_player']['files']} / "
          f"{c['val_player']['decisions']} ({len(held)} players never trained on, all stages); {len(man['excluded'])} games excluded", flush=True)
    return (sel["train"] + sel["val_game"] + sel["val_player"], sel["train"], sel["val_game"][:max_val], sel["val_player"][:max_val], weights)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.dataset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("scope"); a.add_argument("--out", default="", help="writes OUT.stage<N>.txt (seats) and OUT.games.txt (extraction list)")
    a.add_argument("--any-version", action="store_true")
    b = sub.add_parser("build"); b.add_argument("data_dir")
    b.add_argument("--scope-prefix", default="", help="the --out of 'scope': reads PREFIX.stage<N>.txt")
    b.add_argument("--player-cap", type=float, default=0.05)
    b.add_argument("--by-time", action="store_true"); b.add_argument("--keep-unverified", action="store_true")
    c = sub.add_parser("check"); c.add_argument("data_dir")
    args = ap.parse_args(argv)
    if args.cmd == "scope":
        seats, funnels, missing = all_stage_seats(compatible_only=not args.any_version)
        idx = load_index_players()
        for st in STAGES:
            print(f"--- stage {st}: {STAGES[st]['name']}")
            for n, k in funnels[st]:
                print(f"{k:6d}  {n}")
            maps = Counter(idx[k.split('_')[0]]["map"] for k in seats[st])
            print(f"   {len(maps)} maps, {len(missing[st])} qualifying games without a replay on disk; seats by map:", dict(maps.most_common(8)))
            if args.out:
                atomic_text(f"{args.out}.stage{st}.txt", "\n".join(seats[st]) + "\n")
        if args.out:
            atomic_text(f"{args.out}.games.txt", "\n".join(sorted({k.split('_')[0] for v in seats.values() for k in v})) + "\n")
    elif args.cmd == "build":
        scope = {st: [ln.strip() for ln in open(f"{args.scope_prefix}.stage{st}.txt") if ln.strip()] for st in STAGES} if args.scope_prefix else None
        m = build_manifest(args.data_dir, player_cap=args.player_cap, by_time=args.by_time, scope=scope,
                           require_verified=not args.keep_unverified)
        print(json.dumps({k: m[k] for k in ("stages", "split_counts", "weights_share_before", "weights_share_after")}, indent=1))
        print("excluded:", len(m["excluded"]))
    else:
        try:
            check_manifest(args.data_dir)
            print("manifest OK")
        except RuntimeError as e:
            print("REFUSED:", e)
            return 1


if __name__ == "__main__":
    sys.exit(main())
