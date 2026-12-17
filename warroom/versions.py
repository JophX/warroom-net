"""The version library: one decoding table per game-data version, kept forever.

A replay stores unit ids, not names, and those ids shift whenever GeneralsOnline ships new INI
data. Each time War Room sees a data version it saves that version's table here, and every replay
is decoded with whichever saved table fits its commands best. Old replays keep decoding after the
game updates, because their table is still in the library even when the files on disk changed.
"""

from __future__ import annotations

import json
import os
import threading
import time

from . import paths

TABLE_DIR_NAME = "tables"
TABLE_SCHEMA = 5
UNIT_KINDS = {"INFANTRY", "VEHICLE", "AIRCRAFT", "HUGE_VEHICLE", "BOAT", "DOZER", "HARVESTER"}


class Table:
    def __init__(self, data: dict):
        self.data = data
        self.fingerprint = data["fingerprint"]
        self.label = data.get("label", self.fingerprint)
        self.objects = {int(k): v for k, v in data["objects"].items()}
        self.by_name = {v["name"]: int(k) for k, v in data["objects"].items()}
        self.templates = data["templates"]
        self.special_powers = {int(k): v for k, v in data["special_powers"].items()}
        self.science_order = data["science_order"]
        self.sciences = data["sciences"]
        self.upgrade_order = data["upgrade_order"]
        self.upgrades = data["upgrades"]
        self.colors = data.get("colors", [])
        self.locked = set(data.get("locked", []))

    # -------------------------------------------------------------- lookups
    def obj(self, tid: int) -> dict | None:
        return self.objects.get(tid)

    def is_unit(self, tid: int) -> bool:
        o = self.objects.get(tid)
        if not o:
            return False
        k = set(o["kind"])
        return bool(k & UNIT_KINDS) and "STRUCTURE" not in k

    def is_structure(self, tid: int) -> bool:
        o = self.objects.get(tid)
        return bool(o) and "STRUCTURE" in o["kind"]

    def template(self, index: int) -> dict | None:
        if 0 <= index < len(self.templates):
            return self.templates[index]
        return None

    def template_for_side(self, side: str) -> dict | None:
        for t in self.templates:
            if t["side"] == side and t["playable"]:
                return t
        return None

    def random_pool(self, old_factions_only: bool) -> list[int]:
        pool = []
        for t in self.templates:
            if not t["starting_building"]:
                continue
            if old_factions_only and not t.get("old_faction"):
                continue
            if t["name"] in self.locked:
                continue
            pool.append(t["index"])
        return pool

    def score(self, commands) -> tuple[float, int]:
        """How well this table explains a replay's build commands (1.0 = every id makes sense)."""
        good = total = 0
        for c in commands:
            if c.type == 1047 or c.type == 1049:
                ints = c.ints()
                if not ints:
                    continue
                total += 1
                tid = ints[0]
                if (c.type == 1047 and self.is_unit(tid)) or (c.type == 1049 and self.is_structure(tid)):
                    good += 1
        return (good / total if total else 0.0), total


def table_from_gamedata(gd, label: str) -> dict:
    objects = {}
    for o in gd.objects:
        objects[str(o.id)] = {
            "name": o.name, "side": o.side, "kind": sorted(o.kindof), "cost": o.cost,
            "time": o.build_time, "display": o.display, "sort": o.editor_sorting,
            "hp": o.max_health, "image": o.button_image, "energy": o.energy,
            "fence": getattr(o, "fence_width", 0.0), "bridge": getattr(o, "is_bridge", False),
        }
    templates = []
    for pt in gd.player_templates:
        tree = gd.tech_tree(pt) if pt.starting_building else {"upgrades": set()}
        templates.append({
            "index": pt.index, "name": pt.name, "side": pt.side, "base_side": pt.base_side,
            "starting_building": pt.starting_building, "playable": pt.playable, "observer": pt.observer,
            "old_faction": getattr(pt, "old_faction", False), "general": pt.general, "short": pt.short,
            "display": pt.display, "sciences": sorted(gd.sciences_for_template(pt)) if pt.science_sets else [],
            "upgrades": sorted(tree["upgrades"]),
            "starting_units": list(getattr(pt, "starting_units", [])),
            # which buildings can make each unit, so a build order can say "Barracks: Rebel"
            "made_by": {k: v for k, v in tree.get("objects", {}).items() if v},
        })
    return {
        "fingerprint": gd.fingerprint, "label": label, "created": time.time(), "schema": TABLE_SCHEMA,
        "sources": [os.path.basename(s) for s in gd.sources],
        "objects": objects, "templates": templates,
        "special_powers": {str(k): v for k, v in gd.special_powers.items()},
        "science_order": gd.science_order,
        "sciences": {k: {"display": v["display"], "cost": v["cost"], "prereq": v["prereq"]} for k, v in gd.sciences.items()},
        "upgrade_order": gd.upgrade_order,
        "upgrades": {k: {"display": v["display"], "cost": v["cost"], "time": v["time"], "type": v["type"]} for k, v in gd.upgrades.items()},
        "colors": gd.mp_colors, "locked": sorted(gd.locked_templates),
    }


class VersionLibrary:
    def __init__(self, root: str | None = None):
        self.root = root or os.path.join(paths.DATA_DIR, TABLE_DIR_NAME)
        os.makedirs(self.root, exist_ok=True)
        self.tables: dict[str, Table] = {}
        self.choice_file = os.path.join(self.root, "choices.json")
        self.choices: dict[str, str] = {}
        self.lock = threading.Lock()
        self.current_fp: str | None = None
        self.reload()

    def reload(self):
        self.tables = {}
        for fn in os.listdir(self.root):
            if fn.endswith(".json") and fn not in ("choices.json", "calibration.json"):
                try:
                    with open(os.path.join(self.root, fn), "r", encoding="utf-8") as f:
                        t = Table(json.load(f))
                    self.tables[t.fingerprint] = t
                except Exception:
                    continue
        try:
            with open(self.choice_file, "r", encoding="utf-8") as f:
                self.choices = json.load(f)
        except Exception:
            self.choices = {}

    def add_gamedata(self, gd, label: str, current: bool = False) -> Table:
        with self.lock:
            fp = gd.fingerprint
            if current:
                self.current_fp = fp
            old = self.tables.get(fp)
            if old and old.data.get("schema") == TABLE_SCHEMA:
                return old
            data = table_from_gamedata(gd, label)
            if old:
                data["created"] = old.data.get("created", data["created"])
            tmp = os.path.join(self.root, f"{fp}.json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, os.path.join(self.root, f"{fp}.json"))
            t = Table(data)
            self.tables[fp] = t
            return t

    def current(self) -> Table | None:
        if self.current_fp and self.current_fp in self.tables:
            return self.tables[self.current_fp]
        if self.tables:
            return max(self.tables.values(), key=lambda t: t.data.get("created", 0))
        return None

    def choose(self, rep) -> tuple[Table | None, float]:
        """Pick the table that best explains this replay, remembering the answer per game version."""
        key = rep.version_key
        best, best_score, best_total = None, -1.0, 0
        for t in self.tables.values():
            s, total = t.score(rep.commands)
            if s > best_score or (s == best_score and best is not None and t.fingerprint == self.choices.get(key)):
                best, best_score, best_total = t, s, total
        remembered = self.choices.get(key)
        if best_total < 8 and remembered in self.tables:
            t = self.tables[remembered]
            s, _ = t.score(rep.commands)
            return t, s if best_total else 1.0
        if best is not None and best_total >= 8 and best_score >= 0.95:
            if self.choices.get(key) != best.fingerprint:
                with self.lock:
                    self.choices[key] = best.fingerprint
                    try:
                        with open(self.choice_file, "w", encoding="utf-8") as f:
                            json.dump(self.choices, f, indent=1)
                    except OSError:
                        pass
        if best is None:
            return self.current(), 0.0
        return best, best_score if best_total else 1.0
