"""The one layout of the bridge between the trainer (C++) and the model (Python): milestone M1, demo D1.

Every environment owns a 256 KB shared-memory slot (Local\\WarRoomGymShm_<env>). This file is the only definition
of what is where in it. `python -m bot.obs_spec` writes the C++ header the trainer compiles
(WarRoom/WarRoomObsSpec.h), and bot/bridge.py reads the same numbers from here, so the two sides can't disagree.

Layout (all little-endian, 4-byte aligned):
    header      64 B      sequence counters, frame, status, the player the observation is for
    entities    512 x 48 float32     what that player sees (and remembers) right now, one row per object
    ids         512 uint32           the engine object id of each entity row (the pointer heads point at rows)
    planes      6 x 64 x 64 uint8    the map: height, passable, buildable, fog, own value, enemy value
    scalars     160 float32          money, power, time, ...
    masks       order types, orderable rows, buildable templates
    player      powers, sciences, upgrades, the production queue, the enemy's public timers (v3)
    actions     up to 2 orders from the model
"""
from __future__ import annotations

import os
import sys

VERSION = 5                 # 5 (31 Oct, joint2): the pair block after the legal block (what each unit may do to each target)
                            # 4 (29 Oct): the one-off events a player is told (EVENTS), own battle plan; the
                            # enemy's sciences no longer written (a player never sees them)
                            # 2 (28 Oct): supply sources, construction jobs, special power readiness, buyable sciences
                            # 3 (29 Oct): what a player's screen shows that v2 left out ("what other things
                            # does it not have access to that players have"): production queues, upgrades, owned
                            # sciences, rally points, unit goals, units inside, the enemy's purchases and public
                            # timers, income, the enemy's side, attack alerts
SLOT_BYTES = 256 * 1024
MAX_ENTITIES = 512
ENTITY_FLOATS = 48
PLANES = 6
GRID = 64
SCALARS = 160
MAX_BUILDABLE = 64          # templates the player can make right now (ids into the template vocabulary)
MAX_ORDERS = 2
MAX_UNITS = 32              # units one order can carry (the pointer head's limit)
MAX_POWERS = 192            # special power vocabulary (powers.json): readiness per power
MAX_SCIENCES = 192          # science vocabulary (sciences.json): buyable now or not
MAX_UPGRADES = 128          # upgrade vocabulary (upgrades.json, 85 on 29 Oct)
MAX_QUEUE = 48              # production queue entries, all the player's buildings together
QUEUE_FIELDS = 4            # per entry: kind (1 unit, 2 upgrade), vocabulary index, producer row, progress 0..1
MAX_EVENTS = 16             # v4: the events of the last EVENT_SECONDS a player was told, newest first
EVENT_FIELDS = 5            # per event: kind (EVENTS, 1-based; 0 empty), x, y (map 0..1; -1 not told), age (s), own (1: the
                            # player's own doing or thing, 0: someone else's)
EVENT_SECONDS = 10
# what the game tells a player once, as an announcer line or a radar blip (read from the source and checked on real
# games from a player's seat, bot/seat_watch.py, 29 Oct). Who gets each: battle_plan, superweapon_built,
# superweapon_launched, power_launched: every player; the rest: the player it concerns.
EVENTS = ["battle_plan",         # a Strategy Center changed plan: a 4 s blip at it, in its owner's colour, no plan named
          "superweapon_built",   # "superweapon detected": finished (its area is then revealed to all, unless stealthed)
          "superweapon_launched",
          "power_launched",      # GPS Scrambler, Sneak Attack: announced, the place not told
          "under_attack",        # own thing damaged (the radar's rule: once per 10 s map-wide)
          "unit_lost", "building_lost",
          "stealth_found",       # own detector revealed a stealthed enemy (heroes announced by name)
          "stealth_revealed",    # own stealthed unit revealed
          "infiltration"]        # own unit or building hijacked, stolen, sabotaged, hacked

HEADER = [                   # name, C type
    ("magic", "uint32_t"), ("version", "uint32_t"), ("obs_seq", "uint32_t"), ("act_seq", "uint32_t"),
    ("frame", "uint32_t"), ("status", "uint32_t"), ("player_index", "int32_t"), ("n_entities", "uint32_t"),
    ("map_w", "float"), ("map_h", "float"), ("n_buildable", "uint32_t"), ("acted_frame", "uint32_t"),
    ("illegal", "uint32_t"), ("sent", "uint32_t"), ("reserved0", "uint32_t"), ("reserved1", "uint32_t"),
]
MAGIC = 0x4D524157          # "WARM"
LEGAL_TAG = 0x4C47414C      # "LGAL": header.reserved0 when the legal sidecar is in the slot
BTN_TAG = 0x4E544E42        # "BNTN": header.reserved1 when the button-state line is in the slot (exe e1x, WARROOM_BUTTON_STATE=1)
OFF_BUTTONS = 241792        # uint32 length + the line, the same text as PATH.<slot>.buttons.jsonl (WarRoomObsSpec.h OFF_BUTTONS)
BTN_MAX_BYTES = 20000
STATUS = {"empty": 0, "observation": 1, "game_over": 2, "closed": 3}

# one entity row: index -> meaning (float32 each). The model embeds the template id; the rest are numbers.
ENTITY = [
    "template",         # 0 index into the template vocabulary (bot/templates.json), -1 unknown
    "relation",         # 1 0 own, 1 ally, 2 enemy, 3 neutral (civilian, tech buildings)
    "x", "y", "z",      # 2-4 position / map size (x, y in 0..1), height / 100
    "sin", "cos",       # 5-6 facing
    "hp",               # 7 health 0..1
    "built",            # 8 construction 0..1 (1 for finished things)
    "veterancy",        # 9 0..3
    "ghost",            # 10 1 = an enemy seen earlier, remembered under fog (DL-5)
    "ghost_age",        # 11 seconds since seen
    "cooldown",         # 12 seconds until the primary weapon can fire
    "windup",           # 13 1 = in its pre-attack delay (orders now would cancel the shot)
    "antimask",         # 14 what its weapons can hit (engine bit mask)
    "contained",        # 15 how many units are inside
    "garrisonable",     # 16 a civilian building units can enter
    "hole",             # 17 a GLA rebuild hole
    "burning",          # 18 under flame or toxin
    "structure", "infantry", "vehicle", "aircraft", "worker",   # 19-23 kinds
    "producing",        # 24 has something in its production queue
    "stealthed",        # 25 own: currently stealthed; enemy: seen while detected
    "cost",             # 26 build cost / 1000
    "speed",            # 27 current speed / 30
    "purpose",          # 28 the active purpose's weight for its template and region (4.7; 0 until M6)
    "group",            # 29 control group bits (0 until the model uses groups)
    "idle",             # 30 own: has no orders (a dozer waiting, an army standing)
    "airborne",         # 31 in the air now: only anti-air weapons hit it
    "targetable",       # 32 not own: some own unit type can attack it now (the engine's own test)
    "building",         # 33 own worker: has a construction job (walking to it or building)
    "build_progress",   # 34 own worker: how far the building it works on is (0..1)
    "has_builder",      # 35 own structure under construction: a worker is on it (0 = left unfinished)
    "supply",           # 36 a supply source: money still in it / 1000 (0 once empty)
    # v3 (29 Oct): what the player sees on their own things
    "queue_n",          # 37 own building: entries in its production queue (units and upgrades)
    "queue_progress",   # 38 own building: how far the entry being made is (0..1)
    "rally",            # 39 own building: 1 = a rally point is set
    "rally_x", "rally_y",   # 40-41 that rally point (map 0..1)
    "goal_x", "goal_y", # 42-43 own unit: where its current order takes it (map 0..1; -1 none)
    "attacking",        # 44 own unit: has a target it is attacking
    "inside",           # 45 own unit: inside a transport or building
    "weapon_slot",      # 46 own unit: the weapon slot it uses now (0 primary, 1 secondary, 2 tertiary)
    "hurt_age",         # 47 seconds since it last took damage (60 = not in the last minute): the player's "under attack"
]
assert len(ENTITY) == ENTITY_FLOATS

PLANE_NAMES = ["height", "passable", "buildable", "fog", "own_value", "enemy_value"]

SCALAR = [
    "money", "income", "power_made", "power_used", "game_time", "faction", "enemy_faction", "rank",
    "skill_points", "units", "structures", "workers", "enemy_seen_value", "own_value", "ghosts",
    # v3: income (money earned in the last 60 s) and enemy_faction were declared above but never written before v3;
    # the latest attack on the player's things (the "under attack" alert and where it is)
    "attacked_age", "attacked_x", "attacked_y", "queue_n",
    # v4: the player's own battle plan (their Strategy Center's: bombard, hold the line, search and destroy)
    "plan_bombard", "plan_hold", "plan_search",
    # v5 (30 Oct): the player's Options > Retaliation (1: their units fight back when hit). A client setting, not an
    # order: 64% of top players' seats have it on, and their micro depends on it (the interface proof found it)
    "retaliation",
]

# the order types the model can give (DL-7: the ~30 types top players use, from the measured order mix)
ORDERS = [
    "noop", "move", "attack_object", "attack_move", "stop", "guard_position", "scatter", "force_attack_ground",
    "waypoint", "force_attack_object", "guard_object", "queue_unit", "rally_point", "construct", "queue_upgrade",
    "cancel_unit", "sell", "cancel_construct", "repair", "enter", "evacuate", "exit", "dock",
    "power_at_object", "power_at_location", "power", "power_override_destination", "weapon_at_location",
    "switch_weapon", "buy_science", "mine_clearing", "resume_construction", "get_repaired",
    # (28 Oct) the rest of what top players do: 0.3% of their orders, but some are a whole economy (China's hackers)
    "overcharge", "internet_hack", "weapon_at_object", "weapon", "cancel_upgrade", "create_formation",
    "combat_drop_object", "combat_drop_location",
]
TARGET = {"none": 0, "entity": 1, "point": 2, "template": 3}

# one order from the model (int32 / float32 fields)
ORDER_FIELDS = [
    ("type", "int32_t"), ("n_units", "int32_t"), ("units", f"int32_t[{MAX_UNITS}]"), ("target_kind", "int32_t"),
    ("target_row", "int32_t"), ("x", "float"), ("y", "float"), ("tmpl", "int32_t"), ("power", "int32_t"),
    ("angle", "float"), ("queued", "int32_t"), ("delay_frames", "int32_t"),
]


def offsets() -> dict[str, int]:
    """Byte offsets of every region; checked to fit the slot."""
    o = {}
    pos = 0
    def take(name, size, align=4):
        nonlocal pos
        pos = (pos + align - 1) // align * align
        o[name] = pos
        pos += size
    take("header", 64)
    take("entities", MAX_ENTITIES * ENTITY_FLOATS * 4)
    take("ids", MAX_ENTITIES * 4)
    take("planes", PLANES * GRID * GRID)
    take("scalars", SCALARS * 4)
    take("order_mask", 64)                      # one byte per order type
    take("unit_mask", MAX_ENTITIES)             # 1 = an own entity that can take orders now
    take("buildable", MAX_BUILDABLE * 4)        # template ids the player can make right now
    take("buildable_by", MAX_BUILDABLE * 4)     # for each: the entity row that can make it (a factory, or a worker for buildings)
    take("powers", MAX_POWERS * 4)              # per power: readiness (0..1) of the player's most ready source, -1 none
    take("sciences", MAX_SCIENCES)              # per science: 1 = the player can buy it now
    take("own_sciences", MAX_SCIENCES)          # v3, per science: 1 = the player has it
    take("enemy_sciences", MAX_SCIENCES)        # v3, per science: 1 = an enemy has it (the game announces purchases)
    take("upgrades", MAX_UPGRADES)              # v3, per upgrade: 1 being researched, 2 done (the player's or a building's)
    take("enemy_powers", MAX_POWERS * 4)        # v3, per power with a public timer (superweapons): the enemy's readiness, -1 none
    take("queue", MAX_QUEUE * QUEUE_FIELDS * 4) # v3, the production queue (QUEUE_FIELDS floats an entry, kind 0 = empty)
    take("events", MAX_EVENTS * EVENT_FIELDS * 4)   # v4, what the player was told lately (EVENT_FIELDS floats an event)
    order_bytes = 4 * (11 + MAX_UNITS)
    take("actions", MAX_ORDERS * order_bytes)
    o["order_bytes"] = order_bytes
    # (31 Oct) the UI-legality sidecar, AFTER the actions so every older offset (and the extraction chunk, OFF_ACTIONS) is unchanged.
    # Written only when the trainer runs with WARROOM_LEGAL=1 (header.reserved0 == LEGAL_TAG says so); over TCP it follows the
    # observation chunk, same condition.
    take("legal_obj", MAX_ENTITIES * 8)         # per row: uint64, bit t = order type t is UI-legal for this object selected alone
    take("legal_tgt", MAX_ENTITIES * 8)         # per row as a target: uint64, bit t = some own unit may give order t on it
    # (31 Oct, joint2) the pair block (WarRoomLegal.h PAIR_*): per ACTOR ordinal (the first 96 orderable rows) and per kind (the 10 target-taking
    # order types, then up to 6 object-target powers) the target rows it may give that order on; per actor the plain / at-a-location powers
    # it may fire. Same legalBody call as the guard's, for that one unit.
    take("pair", 103168)
    o["end"] = pos
    assert pos <= SLOT_BYTES, pos
    return o


def header_cpp() -> str:
    o = offsets()
    lines = [
        "// Generated by bot/obs_spec.py: the layout of the War Room bridge's shared-memory slot. Do not edit;",
        "// change bot/obs_spec.py and run `python -m bot.obs_spec`.",
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace WarRoomObs",
        "{",
        f"\tconstexpr uint32_t VERSION = {VERSION};",
        f"\tconstexpr uint32_t MAGIC = 0x{MAGIC:08X};",
        f"\tconstexpr uint32_t LEGAL_TAG = 0x{LEGAL_TAG:08X};",
        f"\tconstexpr uint32_t SLOT_BYTES = {SLOT_BYTES};",
        "\t// sizes carry a W_ prefix: the engine already has macros named like PLANES",
        f"\tconstexpr int W_MAX_ENTITIES = {MAX_ENTITIES};",
        f"\tconstexpr int W_ENTITY_FLOATS = {ENTITY_FLOATS};",
        f"\tconstexpr int W_PLANES = {PLANES};",
        f"\tconstexpr int W_GRID = {GRID};",
        f"\tconstexpr int W_SCALARS = {SCALARS};",
        f"\tconstexpr int W_MAX_BUILDABLE = {MAX_BUILDABLE};",
        f"\tconstexpr int W_MAX_ORDERS = {MAX_ORDERS};",
        f"\tconstexpr int W_MAX_UNITS = {MAX_UNITS};",
        f"\tconstexpr int W_MAX_POWERS = {MAX_POWERS};",
        f"\tconstexpr int W_MAX_SCIENCES = {MAX_SCIENCES};",
        f"\tconstexpr int W_MAX_UPGRADES = {MAX_UPGRADES};",
        f"\tconstexpr int W_MAX_QUEUE = {MAX_QUEUE};",
        f"\tconstexpr int W_QUEUE_FIELDS = {QUEUE_FIELDS};",
        f"\tconstexpr int W_MAX_EVENTS = {MAX_EVENTS};",
        f"\tconstexpr int W_EVENT_FIELDS = {EVENT_FIELDS};",
        f"\tconstexpr int W_EVENT_SECONDS = {EVENT_SECONDS};",
        "",
        "\t// byte offsets in the slot",
    ]
    for k, v in o.items():
        lines.append(f"\tconstexpr uint32_t OFF_{k.upper()} = {v};")
    lines += [f"\tconstexpr uint32_t BTN_TAG = 0x{BTN_TAG:X};", f"\tconstexpr uint32_t OFF_BUTTONS = {OFF_BUTTONS};", f"\tconstexpr uint32_t BTN_MAX_BYTES = {BTN_MAX_BYTES};"]
    lines += ["", "\tenum Status : uint32_t { " + ", ".join(f"STATUS_{k.upper()} = {v}" for k, v in STATUS.items()) + " };",
              "", "\t// entity row fields"]
    lines.append("\tenum Entity : int { " + ", ".join(f"E_{n.upper()} = {i}" for i, n in enumerate(ENTITY)) + " };")
    lines.append("\tenum Plane : int { " + ", ".join(f"P_{n.upper()} = {i}" for i, n in enumerate(PLANE_NAMES)) + " };")
    lines.append("\tenum Scalar : int { " + ", ".join(f"S_{n.upper()} = {i}" for i, n in enumerate(SCALAR)) + " };")
    lines.append("\tenum Order : int { " + ", ".join(f"O_{n.upper()} = {i}" for i, n in enumerate(ORDERS)) + f", O_COUNT = {len(ORDERS)} }};")
    lines.append("\tstatic const char *const ORDER_NAMES[] = { " + ", ".join(f'"{n.replace("_", " ")}"' for n in ORDERS) + " };")
    lines.append("\tenum Target : int { " + ", ".join(f"T_{k.upper()} = {v}" for k, v in TARGET.items()) + " };")
    lines.append("\tenum Event : int { " + ", ".join(f"EV_{n.upper()} = {i + 1}" for i, n in enumerate(EVENTS)) + " };")
    lines += ["", "#pragma pack(push, 4)", "\tstruct Header", "\t{"]
    for n, t in HEADER:
        lines.append(f"\t\t{t} {n};")
    lines += ["\t};", "\tstatic_assert(sizeof(Header) == 64, \"header is 64 bytes\");", "", "\tstruct OrderIn", "\t{"]
    for n, t in ORDER_FIELDS:
        if "[" in t:
            base, n_ = t.split("[")
            lines.append(f"\t\t{base} {n}[{n_[:-1]}];")
        else:
            lines.append(f"\t\t{t} {n};")
    lines += ["\t};", f"\tstatic_assert(sizeof(OrderIn) == {o['order_bytes']}, \"order size matches bot/obs_spec.py\");",
              "#pragma pack(pop)", "}", ""]
    return "\n".join(lines)


HEADER_PATH = r"C:\WarRoomBot\Engine\GameClient\GeneralsMD\Code\GameEngine\Include\WarRoom\WarRoomObsSpec.h"

if __name__ == "__main__":
    text = header_cpp()
    with open(HEADER_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {HEADER_PATH}: slot uses {offsets()['end']} of {SLOT_BYTES} bytes")
    sys.exit(0)
