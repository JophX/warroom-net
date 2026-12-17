"""map.ini for War Room maps: only the override kinds that work in this engine and end with the match.

What the engine does with a map's map.ini (GameLogic::loadMapINI loads it with INI_LOAD_CREATE_OVERRIDES):
- "Object <existing>" is a real override (ThingFactory::newOverride): every unit created afterwards uses it
  (Object::Object follows getFinalOverride) and ThingFactory::reset deletes it when the match ends. Inside
  it the first ArmorSet / WeaponSet clears ALL inherited sets, so every set the unit needs is restated;
  modules change only through "ReplaceModule <tag>" (same module class, a new unique tag), AddModule or
  "RemoveModule <tag>". A bare "Body =" / "Behavior =" line throws and the map fails to load.
- "Weapon <existing>" does nothing: WeaponStore::newOverride returns a copy that nothing points to
  (Phase 0 v4 measured it: the rocket kept its normal damage). A new weapon name registers, but its
  ProjectileObject is never resolved (postProcessLoad ran at startup), so it is refused here too.
- "Armor <existing>" is rewritten in place for the rest of the game session (ArmorStore::reset is empty):
  it would carry into the next match, online included. Only new armor names are allowed.

Everything is copied from the game's own data (the GeneralsOnline community patch included), so an override
restates exactly what the unit has today and changes only what a map asks for.
"""

from __future__ import annotations

import re

from .ini import Chunk, split_chunks

MODULE_LINE = re.compile(r"^(Body|Behavior|Draw|ClientUpdate)\s*=\s*(\S+)\s+(\S+)", re.I)


class GameIni:
    """Objects, armors and weapons of the installed game, as raw INI chunks."""

    def __init__(self, gd):
        self.objects: dict[str, Chunk] = {}
        for d in ("Data\\INI\\Default\\Object", "Data\\INI\\Object"):
            for fn in gd.fs.ini_files(d):
                for ch in split_chunks(gd.fs.read_text(fn) or "", {"Object", "ObjectReskin"}, fn):
                    self.objects[ch.name] = ch
        self.armors = {c.name: c for c in split_chunks(gd.fs.read_text("Data\\INI\\Armor.ini") or "", {"Armor"})}
        self.weapons = {c.name: c for c in split_chunks(gd.fs.read_text("Data\\INI\\Weapon.ini") or "", {"Weapon"})}

    def object(self, name: str) -> Chunk:
        """The object's own chunk; an ObjectReskin answers with its parent's modules and sets."""
        ch = self.objects[name]
        return self.objects[ch.parent] if ch.kind == "ObjectReskin" and ch.parent in self.objects else ch

    def modules(self, name: str) -> dict[str, str]:
        """Module tag -> module class (e.g. ModuleTag_04 -> ActiveBody)."""
        out = {}
        for line in self.object(name).lines:
            m = MODULE_LINE.match(line)
            if m:
                out[m.group(3)] = m.group(2)
        return out

    def module_block(self, name: str, tag: str) -> list[str]:
        for kind in ("Body", "Behavior", "Draw", "ClientUpdate"):
            for block in self.object(name).blocks(kind):
                m = MODULE_LINE.match(block[0])
                if m and m.group(3) == tag:
                    return block
        raise KeyError(f"{name} has no module {tag}")

    def sets(self, name: str, kind: str) -> list[list[str]]:
        """Every ArmorSet / WeaponSet of the object, as its body lines (without the opener)."""
        return [block[1:] for block in self.object(name).blocks(kind)]

    def armor(self, name: str) -> dict[str, str]:
        """Damage type -> coefficient text, e.g. {"CRUSH": "50.0%"}."""
        out = {}
        for value in self.armors[name].all("Armor"):
            dtype, _, coeff = value.partition(" ")
            out[dtype.strip()] = coeff.strip()
        return out


# ---------------------------------------------------------------------- writing
def new_armor(name: str, coefficients: dict) -> str:
    return "\n".join([f"Armor {name}", *[f"Armor = {t} {c}" for t, c in coefficients.items()], "End"])


def armor_set(conditions: str, armor: str, damage_fx: str | None) -> list[str]:
    return ["ArmorSet", f"Conditions = {conditions}", f"Armor = {armor}", *([f"DamageFX = {damage_fx}"] if damage_fx else []), "End"]


def replace_module(gi: GameIni, obj: str, tag: str, fields: dict) -> list[str]:
    """ReplaceModule <tag> with a copy of the module under a new tag, with `fields` changed."""
    head, *body = gi.module_block(obj, tag)
    kind, cls, _ = MODULE_LINE.match(head).groups()
    keys = {k.lower() for k in fields}
    kept = [l for l in body if l.split("=")[0].strip().lower() not in keys]
    return [f"ReplaceModule {tag}", f"{kind} = {cls} {tag}_WR", *kept, *[f"{k} = {v}" for k, v in fields.items()], "End", "End"]


def object_override(name: str, lines: list[str]) -> str:
    return "\n".join([f"Object {name}", *lines, "End"])


# ---------------------------------------------------------------------- checking
def lint(text: str, gi: GameIni) -> list[str]:
    """Reasons a map.ini would fail to load, do nothing, or leak into later matches. Empty = fine."""
    errors, new_armors = [], set()
    lines = [re.sub(r"(;|//).*$", "", l).strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    i = 0
    while i < len(lines):
        head = lines[i].split()
        kind, name = head[0], head[1] if len(head) > 1 else ""
        j = i + 1
        if kind == "Armor":
            if name in gi.armors:
                errors.append(f"Armor {name}: rewrites a shared armor for the whole game session")
            new_armors.add(name)
            while lines[j] != "End":
                j += 1
        elif kind == "Weapon":
            errors.append(f"Weapon {name}: " + ("redefining a weapon does nothing in this engine" if name in gi.weapons
                                                 else "a new weapon gets no projectile; point a WeaponSet at an existing one"))
            while lines[j] != "End":
                j += 1
        elif kind == "Object":
            if name not in gi.objects:
                errors.append(f"Object {name}: no such object")
                break
            tags = gi.modules(name)
            while lines[j] != "End":
                line = lines[j]
                word = line.split()[0]
                if word in ("ArmorSet", "WeaponSet"):
                    j += 1
                    while lines[j] != "End":
                        left, _, right = lines[j].partition("=")
                        val = right.split()
                        if left.strip() == "Armor" and val and val[0] not in gi.armors and val[0] not in new_armors:
                            errors.append(f"Object {name}: unknown armor {val[0]}")
                        if left.strip() == "Weapon" and len(val) > 1 and val[1] not in gi.weapons and val[1] != "NONE":
                            errors.append(f"Object {name}: unknown weapon {val[1]}")
                        j += 1
                elif word == "ReplaceModule":
                    tag = line.split()[1]
                    m = MODULE_LINE.match(lines[j + 1])
                    if tag not in tags:
                        errors.append(f"Object {name}: ReplaceModule {tag} - no such module (the map would fail to load)")
                    elif not m or m.group(2) != tags[tag]:
                        errors.append(f"Object {name}: ReplaceModule {tag} must keep the module class {tags[tag]}")
                    elif m.group(3) in tags:
                        errors.append(f"Object {name}: ReplaceModule {tag} needs a new, unique tag")
                    j += 2
                    while lines[j] != "End":
                        j += 1
                    j += 1                                     # the module's End; the loop's End closes ReplaceModule
                elif word == "AddModule":
                    m = MODULE_LINE.match(lines[j + 1])
                    if not m or m.group(3) in tags:
                        errors.append(f"Object {name}: AddModule needs a module line with a new, unique tag")
                    j += 2
                    while lines[j] != "End":
                        j += 1
                    j += 1
                elif word == "RemoveModule":
                    if line.split()[1] not in tags:
                        errors.append(f"Object {name}: RemoveModule {line.split()[1]} - no such module")
                elif MODULE_LINE.match(line):
                    errors.append(f"Object {name}: '{line}' needs ReplaceModule/AddModule in a map.ini (it throws at load)")
                    j += 1
                    while lines[j] != "End":
                        j += 1
                j += 1
        else:
            while j < len(lines) and lines[j] != "End":
                j += 1
        i = j + 1
    return errors
