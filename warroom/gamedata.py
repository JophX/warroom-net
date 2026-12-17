"""Everything War Room knows about units, buildings, generals and powers, read from your own install.

Replays identify units by a numeric template id. The engine hands those ids out in the order it
reads Object definitions, so reading the same files in the same order rebuilds the table exactly,
including the GeneralsOnline community patch. General promotions and upgrades are identified by
name keys whose starting offset is not stored anywhere; analysis.py calibrates those offsets from
replays and caches them per game version.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import threading
from dataclasses import dataclass, field

from . import paths
from .bigfs import GameFS
from .csf import hotkey_of, parse_csf, strip_hotkey
from .ini import Chunk, clean_lines, parse_number, parse_percent, split_chunks

CACHE_VERSION = 10

BASE_SIDE = {"America": "USA", "China": "China", "GLA": "GLA"}

GENERAL_NAMES = {
    "FactionAmerica": "USA",
    "FactionChina": "China",
    "FactionGLA": "GLA",
    "FactionAmericaSuperWeaponGeneral": "Superweapon General",
    "FactionAmericaLaserGeneral": "Laser General",
    "FactionAmericaAirForceGeneral": "Air Force General",
    "FactionChinaTankGeneral": "Tank General",
    "FactionChinaInfantryGeneral": "Infantry General",
    "FactionChinaNukeGeneral": "Nuke General",
    "FactionGLAToxinGeneral": "Toxin General",
    "FactionGLADemolitionGeneral": "Demolition General",
    "FactionGLAStealthGeneral": "Stealth General",
    "FactionBossGeneral": "Boss General",
    "FactionChinaBossGeneral": "Boss General",
}

SHORT_GENERAL = {
    "FactionAmerica": "USA", "FactionChina": "China", "FactionGLA": "GLA",
    "FactionAmericaSuperWeaponGeneral": "SW", "FactionAmericaLaserGeneral": "Laser",
    "FactionAmericaAirForceGeneral": "Air", "FactionChinaTankGeneral": "Tank",
    "FactionChinaInfantryGeneral": "Infantry", "FactionChinaNukeGeneral": "Nuke",
    "FactionGLAToxinGeneral": "Toxin", "FactionGLADemolitionGeneral": "Demo",
    "FactionGLAStealthGeneral": "Stealth", "FactionBossGeneral": "Boss", "FactionChinaBossGeneral": "Boss",
}

UNIT_KINDS = {"INFANTRY", "VEHICLE", "AIRCRAFT", "HUGE_VEHICLE", "BOAT", "DOZER", "HARVESTER"}


@dataclass
class ObjectInfo:
    id: int
    name: str
    parent: str | None = None
    side: str = ""
    kindof: frozenset = frozenset()
    cost: int = 0
    build_time: float = 0.0
    display_label: str = ""
    display: str = ""
    command_set: str = ""
    alt_command_sets: list = field(default_factory=list)   # menus swapped in by upgrades
    editor_sorting: str = ""
    max_health: float = 0.0
    armor_sets: list = field(default_factory=list)     # [(conditions, armor name)]
    weapon_sets: list = field(default_factory=list)    # [(conditions, {slot: weapon})]
    locomotor: str = ""
    vision: float = 0.0
    prereq_objects: list = field(default_factory=list)
    prereq_sciences: list = field(default_factory=list)
    energy: float = 0.0
    fence_width: float = 0.0     # on a map, fences stay real objects; other clearable clutter doesn't
    is_bridge: bool = False
    button_image: str = ""
    source: str = ""

    @property
    def is_structure(self) -> bool:
        return "STRUCTURE" in self.kindof

    @property
    def is_unit(self) -> bool:
        return bool(self.kindof & UNIT_KINDS) and not self.is_structure


@dataclass
class PlayerTemplateInfo:
    index: int
    name: str
    side: str
    base_side: str
    starting_building: str
    playable: bool
    observer: bool
    display: str
    science_sets: list = field(default_factory=list)   # command set names for rank 1/3/8 purchases

    @property
    def general(self) -> str:
        return GENERAL_NAMES.get(self.name, self.display or self.name)

    @property
    def short(self) -> str:
        return SHORT_GENERAL.get(self.name, self.general)


class GameData:
    def __init__(self):
        self.fs: GameFS | None = None
        self.game_dir = ""
        self.strings: dict[str, str] = {}
        self.objects: list[ObjectInfo] = []
        self.by_id: dict[int, ObjectInfo] = {}
        self.by_name: dict[str, ObjectInfo] = {}
        self.player_templates: list[PlayerTemplateInfo] = []
        self.special_powers: dict[int, dict] = {}
        self.science_order: list[str] = []          # relative name-key order
        self.science_rel: dict[str, int] = {}       # name -> relative key (0-based)
        self.sciences: dict[str, dict] = {}
        self.upgrade_order: list[str] = []
        self.upgrade_rel: dict[str, int] = {}
        self.upgrades: dict[str, dict] = {}
        self.command_sets: dict[str, dict] = {}
        self.command_buttons: dict[str, dict] = {}
        self.weapons: dict[str, dict] = {}
        self.armors: dict[str, dict] = {}
        self.locomotors: dict[str, dict] = {}
        self.fingerprint = ""
        self.sources: list[str] = []
        self.object_files = 0
        self.mp_colors: list[tuple[str, str]] = []   # (name, "#rrggbb")
        self.locked_templates: set[str] = set()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, game_dir: str, mod_dirs: list[str] | None = None, base_dir: str | None = None,
             use_cache: bool = True) -> "GameData":
        fs = GameFS.for_install(game_dir, mod_dirs, base_dir)
        fp = cls._fingerprint(fs)
        cache = os.path.join(paths.DATA_DIR, "cache", f"gamedata_{fp}_v{CACHE_VERSION}.pkl")
        if use_cache and os.path.isfile(cache):
            try:
                with open(cache, "rb") as f:
                    gd = pickle.load(f)
                if getattr(gd, "_cache_version", 0) == CACHE_VERSION:
                    gd.fs = fs
                    return gd
            except Exception:
                pass
        gd = cls()
        gd.fs = fs
        gd.game_dir = game_dir
        gd.fingerprint = fp
        gd.sources = list(fs.sources)
        gd._parse_all()
        gd._cache_version = CACHE_VERSION
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            fs_saved, gd.fs = gd.fs, None
            with open(cache, "wb") as f:
                pickle.dump(gd, f)
            gd.fs = fs_saved
        except Exception:
            gd.fs = fs
        return gd

    @staticmethod
    def _fingerprint(fs: GameFS) -> str:
        """Identity of the game data itself (not of War Room's code), so tables stay comparable."""
        h = hashlib.sha1(b"zh-data")
        for a in fs.archives:
            try:
                st = os.stat(a.path)
                h.update(f"{a.path}|{st.st_size}|{int(st.st_mtime)}".encode())
            except OSError:
                pass
        for d in fs.loose_dirs:
            ini = os.path.join(d, "Data", "INI")
            if os.path.isdir(ini):
                for root, _, files in os.walk(ini):
                    for fn in files:
                        try:
                            st = os.stat(os.path.join(root, fn))
                            h.update(f"{fn}|{st.st_size}|{int(st.st_mtime)}".encode())
                        except OSError:
                            pass
        return h.hexdigest()[:16]

    def _text(self, name: str) -> str:
        return self.fs.read_text(name) or ""

    def _chunks(self, directories: list[str], kinds: set[str]) -> list[Chunk]:
        out = []
        for d in directories:
            for fn in self.fs.ini_files(d):
                out += split_chunks(self._text(fn), kinds, fn)
        return out

    def _parse_all(self):
        self._parse_strings()
        self._parse_objects()
        self._parse_player_templates()
        self._parse_special_powers()
        self._parse_sciences()
        self._parse_upgrades()
        self._parse_commands()
        self._parse_combat()
        self._parse_multiplayer()

    def _parse_multiplayer(self):
        for ch in self._chunks(["Data\\INI\\Default\\Multiplayer", "Data\\INI\\Multiplayer"], {"MultiplayerColor"}):
            rgb = ch.first("RGBColor") or ""
            m = re.findall(r"[RGB]:\s*(\d+)", rgb)
            hexc = "#%02x%02x%02x" % tuple(int(x) for x in m[:3]) if len(m) >= 3 else "#cccccc"
            self.mp_colors.append((ch.name, hexc))
        text = self._text("Data\\INI\\ChallengeMode.ini")
        current, enabled = None, True
        for line in clean_lines(text):
            low = line.lower()
            if low.startswith("generalpersona"):
                if current and not enabled:
                    self.locked_templates.add(current)
                current, enabled = None, True
            elif low.startswith("playertemplate") and "=" in line:
                current = line.split("=", 1)[1].strip()
            elif low.startswith("startsenabled") and "=" in line:
                enabled = line.split("=", 1)[1].strip().upper().startswith("Y")
        if current and not enabled:
            self.locked_templates.add(current)

    def _parse_strings(self):
        for lang in ("English", "english"):
            data = self.fs.read(f"Data\\{lang}\\generals.csf")
            if data:
                self.strings = parse_csf(data)
                return

    def text(self, label: str | None, fallback: str = "") -> str:
        if not label:
            return fallback
        t = self.strings.get(label.upper())
        return strip_hotkey(t).strip() if t else fallback

    def _parse_objects(self):
        chunks = self._chunks(["Data\\INI\\Default\\Object", "Data\\INI\\Object"], {"Object", "ObjectReskin"})
        # Crate objects ($200 crates and the like) are defined in Crate.ini, which the engine reads
        # after the object folders, so they come last. Maps place them, and every one placed is an
        # object with an id, which matters when replays are read against the map.
        chunks += self._chunks(["Data\\INI\\Default\\Crate", "Data\\INI\\Crate"], {"Object", "ObjectReskin"})
        raw: dict[str, Chunk] = {}
        next_id = 1
        for ch in chunks:
            if ch.name in raw:
                continue  # duplicate definitions do not get a new id
            raw[ch.name] = ch
            info = ObjectInfo(id=next_id, name=ch.name, parent=ch.parent, source=ch.source)
            next_id += 1
            self.objects.append(info)
        self.object_files = len({c.source for c in chunks})

        def lookup(ch: Chunk, key: str, depth=0):
            v = ch.first(key)
            if v is None and ch.parent and depth < 8 and ch.parent in raw:
                return lookup(raw[ch.parent], key, depth + 1)
            return v

        def blocks(ch: Chunk, opener: str, depth=0):
            b = ch.blocks(opener)
            if not b and ch.parent and depth < 8 and ch.parent in raw:
                return blocks(raw[ch.parent], opener, depth + 1)
            return b

        for info in self.objects:
            ch = raw[info.name]
            info.side = (lookup(ch, "Side") or "").strip()
            kind = lookup(ch, "KindOf") or ""
            info.kindof = frozenset(t.upper() for t in kind.split())
            info.cost = int(parse_number(lookup(ch, "BuildCost"), 0))
            info.build_time = parse_number(lookup(ch, "BuildTime"), 0.0)
            info.display_label = (lookup(ch, "DisplayName") or "").strip()
            info.command_set = (lookup(ch, "CommandSet") or "").strip()
            alts = []
            for key in ("CommandSet", "CommandSetAlt"):
                for v in ch.all(key):
                    v = v.strip()
                    if v and v != info.command_set and v not in alts:
                        alts.append(v)
            info.alt_command_sets = alts
            info.editor_sorting = (lookup(ch, "EditorSorting") or "").strip().upper()
            info.vision = parse_number(lookup(ch, "VisionRange"), 0.0)
            info.energy = parse_number(lookup(ch, "EnergyProduction"), 0.0)
            info.fence_width = parse_number(lookup(ch, "FenceWidth"), 0.0)
            info.is_bridge = (lookup(ch, "IsBridge") or "").strip().upper().startswith("Y")
            info.button_image = (lookup(ch, "ButtonImage") or "").strip()
            loco = lookup(ch, "Locomotor")
            if loco:
                parts = loco.split()
                info.locomotor = parts[1] if len(parts) > 1 else parts[0]
            for body in blocks(ch, "Body"):
                for line in body[1:]:
                    if line.lower().startswith("maxhealth"):
                        info.max_health = parse_number(line.split("=", 1)[1])
                        break
                if info.max_health:
                    break
            for b in blocks(ch, "ArmorSet"):
                cond, armor = "NONE", ""
                for line in b[1:]:
                    k, _, v = line.partition("=")
                    k = k.strip().lower()
                    if k == "conditions":
                        cond = v.strip().upper()
                    elif k == "armor":
                        armor = v.strip()
                info.armor_sets.append((cond, armor))
            for b in blocks(ch, "WeaponSet"):
                cond, slots = "NONE", {}
                for line in b[1:]:
                    k, _, v = line.partition("=")
                    k = k.strip().lower()
                    if k == "conditions":
                        cond = v.strip().upper()
                    elif k == "weapon":
                        parts = v.split()
                        if len(parts) >= 2 and parts[1].upper() != "NONE":
                            slots[parts[0].upper()] = parts[1]
                info.weapon_sets.append((cond, slots))
            for b in blocks(ch, "Prerequisites"):
                for line in b[1:]:
                    k, _, v = line.partition("=")
                    k = k.strip().lower()
                    if k == "object":
                        info.prereq_objects.append(v.split())
                    elif k == "science":
                        info.prereq_sciences += v.split()
            info.display = self.text(info.display_label, "")
        for info in self.objects:
            self.by_id[info.id] = info
            self.by_name[info.name] = info

    def _parse_player_templates(self):
        chunks = self._chunks(["Data\\INI\\Default\\PlayerTemplate", "Data\\INI\\PlayerTemplate"], {"PlayerTemplate"})
        seen = set()
        for ch in chunks:
            if ch.name in seen:
                continue
            seen.add(ch.name)
            sets = [ch.first(k) for k in ("PurchaseScienceCommandSetRank1", "PurchaseScienceCommandSetRank3",
                                          "PurchaseScienceCommandSetRank8")]
            pt = PlayerTemplateInfo(
                index=len(self.player_templates), name=ch.name, side=(ch.first("Side") or "").strip(),
                base_side=(ch.first("BaseSide") or "").strip(), starting_building=(ch.first("StartingBuilding") or "").strip(),
                playable=(ch.first("PlayableSide") or "").upper().startswith("Y"),
                observer=(ch.first("IsObserver") or "").upper().startswith("Y"),
                display=self.text(ch.first("DisplayName"), ch.name), science_sets=[s.strip() for s in sets if s])
            pt.old_faction = (ch.first("OldFaction") or "").upper().startswith("Y")
            # what a player of this general starts with besides the Command Center (dozers, workers)
            pt.starting_units = [v.strip() for v in (ch.first(f"StartingUnit{i}") for i in range(10)) if v and v.strip()]
            self.player_templates.append(pt)

    def _parse_special_powers(self):
        chunks = self._chunks(["Data\\INI\\Default\\SpecialPower", "Data\\INI\\SpecialPower"], {"SpecialPower"})
        seen, nid = set(), 0
        for ch in chunks:
            if ch.name in seen:
                continue
            seen.add(ch.name)
            nid += 1
            self.special_powers[nid] = {"name": ch.name, "enum": (ch.first("Enum") or "").strip(),
                                        "science": (ch.first("RequiredScience") or "").strip(),
                                        "reload_ms": parse_number(ch.first("ReloadTime"), 0)}

    def _parse_sciences(self):
        chunks = self._chunks(["Data\\INI\\Default\\Science", "Data\\INI\\Science"], {"Science"})
        order: list[str] = []
        seen = set()

        def alloc(n: str):
            if n and n.upper() != "NONE" and n not in seen:
                seen.add(n)
                order.append(n)
        for ch in chunks:
            alloc(ch.name)
            for pre in (ch.first("PrerequisiteSciences") or "").split():
                alloc(pre)
            if ch.name not in self.sciences:
                self.sciences[ch.name] = {
                    "cost": int(parse_number(ch.first("SciencePurchasePointCost"), 0)),
                    "display": self.text(ch.first("DisplayName"), ""),
                    "grantable": (ch.first("IsGrantable") or "YES").upper().startswith("Y"),
                    "prereq": [p for p in (ch.first("PrerequisiteSciences") or "").split() if p.upper() != "NONE"],
                }
        self.science_order = order
        self.science_rel = {n: i for i, n in enumerate(order)}

    def _parse_upgrades(self):
        chunks = self._chunks(["Data\\INI\\Default\\Upgrade", "Data\\INI\\Upgrade"], {"Upgrade"})
        order, seen = [], set()
        for ch in chunks:
            if ch.name in seen:
                continue
            seen.add(ch.name)
            order.append(ch.name)
            self.upgrades[ch.name] = {
                "type": (ch.first("Type") or "PLAYER").strip().upper(),
                "cost": int(parse_number(ch.first("BuildCost"), 0)),
                "time": parse_number(ch.first("BuildTime"), 0.0),
                "display": self.text(ch.first("DisplayName"), ""),
                "image": (ch.first("ButtonImage") or "").strip(),
            }
        self.upgrade_order = order
        self.upgrade_rel = {n: i for i, n in enumerate(order)}

    def _parse_commands(self):
        for ch in self._chunks(["Data\\INI\\Default\\CommandButton", "Data\\INI\\CommandButton"], {"CommandButton"}):
            self.command_buttons[ch.name] = {
                "command": (ch.first("Command") or "").strip().upper(),
                "object": (ch.first("Object") or "").strip(),
                "upgrade": (ch.first("Upgrade") or "").strip(),
                "science": (ch.first("Science") or "").split(),
                "special_power": (ch.first("SpecialPower") or "").strip(),
                "label": (ch.first("TextLabel") or "").strip(),
                "image": (ch.first("ButtonImage") or "").strip(),
                "options": (ch.first("Options") or "").upper(),
            }
        for ch in self._chunks(["Data\\INI\\Default\\CommandSet", "Data\\INI\\CommandSet"], {"CommandSet"}):
            slots = {}
            for line in ch.lines:
                k, _, v = line.partition("=")
                if k.strip().isdigit():
                    slots[int(k.strip())] = v.strip()
            self.command_sets[ch.name] = slots

    def _parse_combat(self):
        for ch in self._chunks(["Data\\INI\\Default\\Weapon", "Data\\INI\\Weapon"], {"Weapon"}):
            delay = (ch.first("DelayBetweenShots") or "0").split()
            delays = [parse_number(x) for x in delay if re.match(r"-?\d", x)] or [0.0]
            self.weapons[ch.name] = {
                "damage": parse_number(ch.first("PrimaryDamage")),
                "radius": parse_number(ch.first("PrimaryDamageRadius")),
                "damage2": parse_number(ch.first("SecondaryDamage")),
                "radius2": parse_number(ch.first("SecondaryDamageRadius")),
                "range": parse_number(ch.first("AttackRange")),
                "min_range": parse_number(ch.first("MinimumAttackRange")),
                "type": (ch.first("DamageType") or "").strip().upper(),
                "delay_ms": sum(delays) / len(delays),
                "clip": int(parse_number(ch.first("ClipSize"), 0)),
                "reload_ms": parse_number(ch.first("ClipReloadTime")),
                "anti_air": (ch.first("AntiAirborneVehicle") or "").upper().startswith("Y") or (ch.first("AntiAirborneInfantry") or "").upper().startswith("Y"),
                "anti_ground": not (ch.first("AntiGround") or "YES").upper().startswith("N"),
                "projectile": (ch.first("ProjectileObject") or "").strip(),
                "bonus": ch.all("WeaponBonus"),
            }
        for ch in self._chunks(["Data\\INI\\Default\\Armor", "Data\\INI\\Armor"], {"Armor"}):
            mods = {}
            for line in ch.lines:
                k, _, v = line.partition("=")
                if k.strip().lower() == "armor":
                    parts = v.split()
                    if len(parts) >= 2:
                        mods[parts[0].upper()] = parse_percent(parts[1])
            self.armors[ch.name] = mods
        for ch in self._chunks(["Data\\INI\\Default\\Locomotor", "Data\\INI\\Locomotor"], {"Locomotor"}):
            self.locomotors[ch.name] = {"speed": parse_number(ch.first("Speed")),
                                        "surfaces": (ch.first("Surfaces") or "").upper()}

    # ------------------------------------------------------------------ helpers
    def obj(self, template_id: int) -> ObjectInfo | None:
        return self.by_id.get(template_id)

    def name_of(self, template_id: int) -> str:
        o = self.by_id.get(template_id)
        if not o:
            return f"#{template_id}"
        return o.display or prettify(o.name)

    def template(self, index: int) -> PlayerTemplateInfo | None:
        if 0 <= index < len(self.player_templates):
            return self.player_templates[index]
        return None

    def template_for_side(self, side: str) -> PlayerTemplateInfo | None:
        for pt in self.player_templates:
            if pt.side == side and pt.playable:
                return pt
        return None

    def playable_templates(self) -> list[PlayerTemplateInfo]:
        return [p for p in self.player_templates if p.playable and p.starting_building]

    def sciences_for_template(self, pt: PlayerTemplateInfo) -> set[str]:
        out = set()
        for cs in pt.science_sets:
            for btn in self.command_sets.get(cs, {}).values():
                b = self.command_buttons.get(btn)
                if b:
                    out.update(b["science"])
        return out

    def tech_tree(self, pt: PlayerTemplateInfo) -> dict:
        """Walk command sets from the starting building: what this general can build and research.

        Returns {"objects": {name: [parents]}, "upgrades": set, "buttons": [(owner, slot, button)]}.
        """
        cached = getattr(self, "_tree_cache", None)
        if cached is None:
            cached = self._tree_cache = {}
        if pt.name in cached:
            return cached[pt.name]
        objects: dict[str, list[str]] = {}
        upgrades: set[str] = set()
        buttons: list[tuple[str, int, str]] = []
        start = pt.starting_building
        queue = [start] if start in self.by_name else []
        objects[start] = []
        seen_sets = set()
        while queue:
            name = queue.pop(0)
            o = self.by_name.get(name)
            if not o:
                continue
            for cs in [o.command_set] + list(o.alt_command_sets):
                if not cs or cs in seen_sets:
                    continue
                seen_sets.add(cs)
                primary = cs == o.command_set
                for slot, btn_name in sorted(self.command_sets.get(cs, {}).items()):
                    b = self.command_buttons.get(btn_name)
                    if not b:
                        continue
                    if primary:
                        buttons.append((name, slot, btn_name))
                    if b["command"] in ("UNIT_BUILD", "DOZER_CONSTRUCT") and b["object"]:
                        target = b["object"]
                        if target not in objects:
                            objects[target] = [name]
                            queue.append(target)
                        elif name not in objects[target]:
                            objects[target].append(name)
                    if b["upgrade"]:
                        upgrades.add(b["upgrade"])
        res = {"objects": objects, "upgrades": upgrades, "buttons": buttons}
        cached[pt.name] = res
        return res

    def armor_vs(self, armor: str, damage_type: str) -> float:
        mods = self.armors.get(armor) or {}
        if damage_type in mods:
            return mods[damage_type]
        return mods.get("DEFAULT", 1.0)

    def summary(self) -> dict:
        return {"objects": len(self.objects), "object_files": self.object_files,
                "player_templates": len(self.player_templates), "special_powers": len(self.special_powers),
                "sciences": len(self.sciences), "upgrades": len(self.upgrades), "weapons": len(self.weapons),
                "strings": len(self.strings), "fingerprint": self.fingerprint, "sources": [os.path.basename(s) for s in self.sources]}


_PREFIXES = ("AirF_", "Lazr_", "SupW_", "Tank_", "Infa_", "Nuke_", "Chem_", "Demo_", "Slth_", "Boss_", "GC_Chem_", "GC_Slth_")


def prettify(name: str) -> str:
    n = name
    for p in _PREFIXES:
        if n.startswith(p):
            n = n[len(p):]
    for side in ("America", "China", "GLA"):
        if n.startswith(side):
            n = n[len(side):]
            break
    for kind in ("Infantry", "Vehicle", "Tank", "Jet"):
        if n.startswith(kind) and len(n) > len(kind) + 2:
            n = n[len(kind):]
            break
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n).strip() or name


_gamedata_lock = threading.Lock()
_gamedata: GameData | None = None


def get_gamedata(settings: dict | None = None, reload: bool = False) -> GameData | None:
    """Load (once) the game data for the configured install."""
    global _gamedata
    with _gamedata_lock:
        if _gamedata is not None and not reload:
            return _gamedata
        settings = settings or {}
        game_dir = settings.get("game_dir") or (paths.find_game_dirs() or [None])[0]
        if not game_dir:
            return None
        mods = [d for d in [settings.get("mod_dir") or paths.go_game_data_dir()] if d]
        base = settings.get("generals_dir") or paths.find_generals_dir(game_dir)
        _gamedata = GameData.load(game_dir, mods, base)
        _gamedata.game_dir = game_dir
        return _gamedata
