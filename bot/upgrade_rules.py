"""Which building or unit can research each upgrade, and its price: read from the game's own files (Upgrade.ini, CommandButton.ini,
CommandSet.ini, Object INI), so nothing here is typed in by hand. The Policy uses it to give only orders the game's buttons allow.

    python -m bot.upgrade_rules                    # writes bot/upgrade_rules.json
    python -m bot.upgrade_rules --guard-buttons    # (4 Nov) only its "guard_buttons", the other keys as they are
"""
import json
import os
import sys

from warroom.gamedata import GameData

TRAINER = os.environ.get("WARROOM_TRAINER", r"C:\WarRoomBot\Trainer")     # (4 Nov) as ladder.py: a host runs with its own trainer folder
VOCAB = os.path.join(TRAINER, "UserData", "WarRoom")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "upgrade_rules.json")
# (v7, 4 Nov) the guard mode each guard button gives (the engine's GuardMode: GUARDMODE_NORMAL, GUARDMODE_GUARD_WITHOUT_PURSUIT,
# GUARDMODE_GUARD_FLYING_UNITS_ONLY, the int WarRoomActions.cpp sends with MSG_DO_GUARD_POSITION). Checked on the pros' data:
# all 1,010 mode-2 guards of x_stage1_e1x hold only units whose command set has the GUARD_FLYING_UNITS_ONLY button
GUARD_MODES = {"GUARD": 0, "GUARD_WITHOUT_PURSUIT": 1, "GUARD_FLYING_UNITS_ONLY": 2}


def guard_buttons(g, row: dict) -> dict:
    """(v7, 4 Nov) {mode: template rows} for the limited guard modes (1, 2): the objects whose command set, base or alternative,
    holds that mode's button (CommandButton.ini Command_GuardWithoutPursuit / Command_GuardFlyingUnitsOnly: Raptors and MiGs
    for mode 2, no object for mode 1). The normal mode (0) has no table: the client sends it from the guard hotkey for any
    mobile selection (WarRoomLegal.cpp O_GUARD_POSITION). imitate.guard_rows reads it: the arg head's guard-mode mask."""
    out = {}
    for o in g.objects:
        if o.name not in row:
            continue
        for cs in [o.command_set] + list(o.alt_command_sets):
            for name in g.command_sets.get(cs, {}).values():
                mode = GUARD_MODES.get((g.command_buttons.get(name) or {}).get("command"))
                if mode:
                    out.setdefault(str(mode), set()).add(row[o.name])
    return {str(m): sorted(out.get(str(m), ())) for m in sorted(set(GUARD_MODES.values()) - {0})}


def build(game_dir: str = TRAINER) -> dict:
    g = GameData.load(game_dir, use_cache=False)
    buttons = {n: b["upgrade"] for n, b in g.command_buttons.items()
               if b["upgrade"] and b["command"] in ("PLAYER_UPGRADE", "OBJECT_UPGRADE")}
    in_set = {name: {buttons[b] for b in slots.values() if b in buttons} for name, slots in g.command_sets.items()}
    makers = {}
    for o in g.objects:
        for cs in [o.command_set] + list(o.alt_command_sets):
            for u in in_set.get(cs, ()):
                makers.setdefault(u, set()).add(o.name)
    with open(os.path.join(VOCAB, "upgrades.json"), encoding="utf-8") as f:
        upgrades = [r[0] for r in json.load(f)]
    with open(os.path.join(VOCAB, "templates.json"), encoding="utf-8") as f:
        row = {r[0]: i for i, r in enumerate(json.load(f))}
    # what an object upgrade can change (the game's affectedByUpgrade): the templates with a module TriggeredBy it, and the
    # upgrades such a module ConflictsWith (an object with one of those can no longer take it: the three drones, say)
    affects, conflicts = {}, {}
    chunks = {c.name: c for c in g._chunks(["Data\INI\Default\Object", "Data\INI\Object"], {"Object", "ObjectReskin"})}

    def modules(ch, depth=0):
        mods = []
        if ch.parent and depth < 8 and ch.parent in chunks:
            mods += modules(chunks[ch.parent], depth + 1)
        lines, i = ch.lines, 0
        while i < len(lines):
            if lines[i].lower().startswith("behavior"):
                j, body = i + 1, {}
                while j < len(lines) and lines[j].lower() != "end":
                    k, _, v = lines[j].partition("=")
                    body.setdefault(k.strip().lower(), v.split(";")[0].split())
                    j += 1
                if "triggeredby" in body:
                    mods.append((body["triggeredby"], body.get("conflictswith", [])))
                i = j
            i += 1
        return mods

    def queue_size(ch, depth=0):
        """The size of the object's production queue (its ProductionUpdate's MaxQueueEntries, 9 when unset); None = no queue."""
        found = queue_size(chunks[ch.parent], depth + 1) if ch.parent and depth < 8 and ch.parent in chunks else None
        lines, i = ch.lines, 0
        while i < len(lines):
            if lines[i].replace(" ", "").lower().startswith("behavior=productionupdate"):
                j, found = i + 1, 9
                while j < len(lines) and lines[j].lower() != "end":
                    k, _, v = lines[j].partition("=")
                    if k.strip().lower() == "maxqueueentries":
                        found = int(v.split(";")[0].split()[0])
                    j += 1
                i = j
            i += 1
        return found

    def power_modules(ch, depth=0):
        """The special powers the object owns a module for (getSpecialPowerModule), inherited from its parents."""
        found = power_modules(chunks[ch.parent], depth + 1) if ch.parent and depth < 8 and ch.parent in chunks else set()
        lines, i = ch.lines, 0
        while i < len(lines):
            if lines[i].lower().startswith("behavior"):
                j = i + 1
                while j < len(lines) and lines[j].lower() != "end":
                    k, _, v = lines[j].partition("=")
                    if k.strip().lower() == "specialpowertemplate" and v.split(";")[0].split():
                        found.add(v.split(";")[0].split()[0])
                    j += 1
                i = j
            i += 1
        return found

    has_power = {name: power_modules(ch) for name, ch in chunks.items() if name in row}
    queue_max = {}
    for name, ch in chunks.items():
        if name not in row:
            continue
        q = queue_size(ch)
        if q is not None:
            queue_max[str(row[name])] = q
        for trig, conf in modules(ch):
            for u in trig:
                affects.setdefault(u, set()).add(row[name])
                conflicts.setdefault(u, set()).update(conf)
    # one row per entry of the upgrade vocabulary, in its order: what the upgrade head and the entity rows index
    index = {u: i for i, u in enumerate(upgrades)}
    rows = []
    for u in upgrades:
        d = g.upgrades.get(u, {})
        rows.append({"name": u, "cost": d.get("cost", 0), "player": d.get("type") == "PLAYER",
                     "makers": sorted(row[m] for m in makers.get(u, ()) if m in row),
                     "affects": sorted(affects.get(u, ())), "conflicts": sorted(index[c] for c in conflicts.get(u, ()) if c in index)})
    # powers whose every button says NEED_UPGRADE: the game lists them but ignores the order until the upgrade is done
    with open(os.path.join(VOCAB, "powers.json"), encoding="utf-8") as f:
        powers = {r[0]: i for i, r in enumerate(json.load(f))}
    locked, free = {}, set()
    for b in g.command_buttons.values():
        if b["special_power"]:
            if b["upgrade"] and "NEED_UPGRADE" in b["options"]:
                locked[b["special_power"]] = b["upgrade"]
            else:
                free.add(b["special_power"])
    needs = [[powers[p], index[u]] for p, u in sorted(locked.items()) if p not in free and p in powers and u in index]
    # the other buttons: who has a button for each thing it can make or build, who can set a rally point, what a power may target
    makes, rally = {}, []
    for o in g.objects:
        for cs in [o.command_set] + list(o.alt_command_sets):
            for name in g.command_sets.get(cs, {}).values():
                b = g.command_buttons.get(name)
                if not b or o.name not in row:
                    continue
                if b["command"] in ("UNIT_BUILD", "DOZER_CONSTRUCT") and b["object"] in row:
                    makes.setdefault(row[b["object"]], set()).add(row[o.name])
                elif b["command"] == "SET_RALLY_POINT":
                    rally.append(row[o.name])
    relation = {"NEED_TARGET_ALLY_OBJECT": 1, "NEED_TARGET_ENEMY_OBJECT": 2, "NEED_TARGET_NEUTRAL_OBJECT": 3}
    targets = {}
    for b in g.command_buttons.values():
        rel = [relation[w] for w in b["options"].split() if w in relation]
        if b["special_power"] in powers and rel:
            targets.setdefault(powers[b["special_power"]], set()).update(rel)
    # who can fire each power (WarRoomActions O_POWER*: an object owning the power's module, and for a power with a choice
    # (powers.json rows with a 4th field: the further buttons) one whose command set has that button)
    with open(os.path.join(VOCAB, "powers.json"), encoding="utf-8") as f:
        prow = json.load(f)
    pname = {r[2]: r[0] for r in prow if len(r) == 3}
    sources = {}
    for i, r in enumerate(prow):
        pw = pname.get(r[2]) if len(r) > 3 else r[0]
        tpls = set()
        for o in g.objects:
            if o.name not in row or pw not in has_power.get(o.name, ()):
                continue
            if len(r) > 3:
                btn = {n for cs in [o.command_set] + list(o.alt_command_sets) for n in g.command_sets.get(cs, {}).values()}
                if r[0] not in btn:
                    continue
            tpls.add(row[o.name])
        sources[str(i)] = sorted(tpls)
    victory = sorted({row[o.name] for o in g.objects if o.name in row and "MP_COUNT_FOR_VICTORY" in o.kindof and o.is_structure})
    return {"upgrades": rows, "power_needs": needs, "power_sources": sources, "victory_buildings": victory, "makers": {str(k): sorted(v) for k, v in makes.items()}, "rally": sorted(set(rally)),
            "power_targets": {str(k): sorted(v) for k, v in targets.items()}, "queue_max": queue_max, "guard_buttons": guard_buttons(g, row)}


if __name__ == "__main__":
    if sys.argv[1:] == ["--guard-buttons"]:
        # the json's power_kinds and target_ok come from the joint learner's builder (bot/target_rules.py, not in this tree):
        # a full build() here would drop them, so this adds or refreshes the one key and leaves every other as it is
        g_ = GameData.load(TRAINER, use_cache=False)
        with open(os.path.join(VOCAB, "templates.json"), encoding="utf-8") as f:
            row_ = {r[0]: i for i, r in enumerate(json.load(f))}
        with open(OUT, encoding="utf-8") as f:
            t = json.load(f)
        t["guard_buttons"] = guard_buttons(g_, row_)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(t, f, indent=0)
        print("guard_buttons:", {m: len(v) for m, v in t["guard_buttons"].items()}, "template rows by mode")
        sys.exit(0)
    t = build()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(t, f, indent=0)
    print(len(t["upgrades"]), "upgrades,", sum(bool(v["makers"]) for v in t["upgrades"]), "with makers")
