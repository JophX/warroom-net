"""User settings, stored as JSON next to the app."""

from __future__ import annotations

import copy
import json
import os
import threading

from . import paths

DEFAULTS = {
    "game_dir": "",             # empty = auto-detect
    "mod_dir": "",              # empty = GeneralsOnline game-data folder if present
    "generals_dir": "",
    "my_names": [],             # player names that are you; learned automatically when empty
    "voice": {
        "enabled": True,
        "volume": 85,           # 0..100
        "voice": "en-US-GuyNeural",
    },
    "alerts": {
        "harvester": True,      # supply units under attack
        "units": True,          # units under attack (the game skips repeats for 30 s)
        "structures": True,     # buildings under attack (the game skips repeats for 30 s)
        "infiltration": True,   # enemy infiltration (capturing your buildings)
        "low_power": True,
        "floating": True,
        "rhythm": False,        # macro rhythm cue
        "build_coach": True,   # reads the build order you're practicing, step by step
    },
    "thresholds": {
        "float_cash": 2500,     # $ banked that counts as floating
        "float_seconds": 25,    # for this long
        "float_after_s": 150,   # not in the first minutes
        "float_cooldown_s": 45,
        "harvester_cooldown_s": 12,
        "units_cooldown_s": 20,
        "structures_cooldown_s": 20,
        "low_power_cooldown_s": 25,
        "rhythm_every_s": 20,
    },
    "active_build": "",         # build order id used by the live coach
    "live_autostart": True,     # start watching for the game as soon as War Room opens
    "capture": {"monitor": 0, "fps": 4},
    "community": {"days": 3, "max_games": 150},
    "online": {
        "auto_sync": True,      # fetch your GeneralsOnline matches at start and after each game
        "accounts": [],         # GeneralsOnline account ids; empty = the ones found on this PC
    },
    "builds": {
        "auto_sync": True,      # read top players' build orders in the background (never during a match)
        "follow": [{"id": 143, "name": "[OoE]Marakar"}, {"id": 193, "name": "[OoE]ExCaL^"}],
    },
    "lobby": {
        "enabled": True,        # watch GeneralsOnline's open lobbies (never during a match)
        "modes": ["1v1", "2v2"],
        # lobby names / map thumbnails to watch for; empty = any. Seeded from the maps you play most.
        "maps": ["cxn", "vendetta", "nobugscars", "snowy drought", "final crusade"],
        "min_rating": 1600,     # a lobby counts as a pro game when a player in it is rated at least this
        "humans_only": True,    # skip lobbies with nobody in them yet (only the AI)
        "list_voice": True,     # on the game's lobby list: say a game you want the moment it shows up
        "room_voice": True,     # in a game room: say how strong each player in it is
        "voice": True,          # website alerts, when web_alerts is on
        "web_alerts": False,    # the website lags up to a minute, so its alerts are off; it rates players ahead
        "poll_s": 15,
        "prerate_per_pass": 8,  # players rated ahead per website check
        "lookups_per_pass": 6,  # new players rated per check
    },
    "first_run_done": False,
}

_lock = threading.Lock()
_path = os.path.join(paths.DATA_DIR, "settings.json")
_settings: dict | None = None


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load() -> dict:
    global _settings
    with _lock:
        if _settings is None:
            data = {}
            try:
                with open(_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}
            _settings = _merge(DEFAULTS, data)
        return _settings


def save(update: dict | None = None) -> dict:
    global _settings
    cur = load()
    with _lock:
        if update:
            _settings = _merge(cur, update)
        os.makedirs(os.path.dirname(_path), exist_ok=True)
        tmp = _path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_settings, f, indent=2)
        os.replace(tmp, _path)
        return _settings
