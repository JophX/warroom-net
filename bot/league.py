"""The league (DESIGN_NOTES "6 Nov 2026 ~18:40"): frozen past checkpoints as opponents, AlphaStar's prioritized fictitious self-play
(PFSP, Vinyals et al. 2019): an opponent is drawn with weight f_hard(w) = (1 - w)^2 from the learner's running win rate w against it.

A league game is the level string "league" (or "league:<member>" to force one, for the gates) in --levels / ACTOR_OVERRIDE.json. The game
has two bots (the engine's two seats, bot/bridge.py start_trainer): seat 0 is the learning policy exactly as in any actor game and the only
seat whose segments leave; seat 1 is the pool member, a plain imitate.Policy (frozen, no hook, no plan) acting from its own observation
through the same masks and the same engine legality as seat 0. Nothing about the opponent's play is scripted.

Pool: <run>/LEAGUE_POOL.json  {"members": [{"name": "s6200", "path": "league/s6200.pt", "md5": "...", "role": "past"}, ...],
        "role_weights": {"past": 1.0, "exploiter": 1.0}, "win_scope": {"past": "window", "exploiter": "version"}}   (path relative to <run>)
A member is any policy file (cfg + state) with a role tag: "past" (a frozen earlier main bot; the default) or "exploiter" (a policy trained
only to beat the current main bot, AlphaStar's league exploiters; none exist yet). A game first draws a ROLE (probability proportional to
role_weights, over the roles that have members; absent = 1 each), then a member of that role by PFSP.
Adding a member = copying its fp16 file (tools/league/make_member.py) into <run>/league/ on the hosts and adding a line here.
Win rates: <run>/league/results_<host>.jsonl, one JSON line per finished league game, appended (race-free), with the main bot's version
v ("v": the weights the game started with). A member's w is the Laplace estimate over a scope set per role by win_scope: "window" = its
last WINDOW games at any version (past members: a fixed target, the rate drifts slowly), "version" = only games at the main bot's current
v (exploiters: they aim at one version, so an older version's rate says nothing). Every row keeps v, so any slice can be recomputed.
(A time-out is not a win: the learner is punished for it.)
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

POOL = "LEAGUE_POOL.json"
WINDOW = 100
POWER = 2.0
EPS = 0.02          # a member the learner always beats keeps this much of a weight (it is never dropped for good)


def pool_path(run: str) -> str:
    return os.path.join(run, POOL)


def load_pool_file(run: str) -> dict:
    with open(pool_path(run), encoding="utf-8") as f:
        return json.load(f)


SCRIPTED = "scripted:"      # (8 Nov, opus-league) a member that is a script, not a policy file: "scripted:opus" = bot/scripted_opus.py


def is_scripted(m: dict) -> bool:
    return str(m.get("path", "")).startswith(SCRIPTED)


# (10 Nov, nudge-1011) one table for every scripted family: name after "scripted:" -> (module, class, the keyword of its own strategy level).
# A pool member says how hard it is by itself: "level" = its place on the family's ladder (the curriculum's order key, a float: 5.5 sits
# between L5 and L6), "slow" = seconds of delay on every move (bot/scripted_opus.py slow_layer; none = the family's own ladder or no delay),
# "strategy" = the family's own strategy level (OK_LEVELS, ...), "knobs" = single strategy changes on top (the super weapon's SW_LEVELS keys).
SCRIPTED_FAMILIES = {"opus": ("bot.scripted_opus", "OpusBot", "level"),
                     "superweapon": ("bot.scripted_superweapon", "SuperweaponBot", "sw_level"),
                     "oilkiller": ("bot.scripted_oilkiller", "OilKillerBot", "level"),
                     "flashbang": ("bot.scripted_flashbang", "FlashbangBot", "level"),
                     "dozerhunter": ("bot.scripted_dozerhunter", "DozerHunterBot", "dh_level"),
                     "destructor": ("bot.scripted_destructor", "DestructorBot", "level"),
                     "cautioustomahawk": ("bot.scripted_cautioustomahawk", "CautiousTomahawkBot", "level"),
                     "tomahawkrush": ("bot.scripted_tomahawkrush", "TomahawkRushBot", "level"),
                     "fortress": ("bot.scripted_fortress", "FortressBot", "fl_level")}


def scripted_kwargs(m: dict) -> dict:
    """The constructor keywords of a scripted member (pure; tests/test_league_nudge.py). Old members (only "level") keep their meaning:
    the drop bot's and the super weapon's own ladders (OpusBot SLOW, SW_LEVELS)."""
    name = m["path"][len(SCRIPTED):]
    mod, cls, kw = SCRIPTED_FAMILIES[name]
    out = {"takeover_model": None}
    st = m.get("strategy")
    if st is None and name in ("opus", "superweapon", "fortress") and m.get("level") is not None and m.get("slow") is None:
        st = int(m["level"])              # the family's own ladder (opus_L1..8, superweapon_L1..7)
    elif st is None and name == "superweapon" and "sw" in m:
        st = int(m["sw"])
    if st is not None:
        out[kw] = int(st)
    if m.get("slow") is not None:
        out["slow"] = float(m["slow"])
    if m.get("knobs"):
        if name not in ("superweapon", "fortress"):
            raise RuntimeError(f"member {m.get('name')}: knobs are the super weapon's and the fortress's")
        out["knobs"] = dict(m["knobs"])
    return out


def scripted_seat(m: dict, spawn: int, seed: int = 0):
    """The seat of a scripted member: a callable obs -> orders, as a Policy's act (the family's bot, its take-over off: the member stays
    the script, never a copy of the main bot). See SCRIPTED_FAMILIES / scripted_kwargs."""
    import importlib
    name = m["path"][len(SCRIPTED):]
    if name not in SCRIPTED_FAMILIES:
        raise RuntimeError(f"unknown scripted member {m['path']!r}")
    mod, cls, _ = SCRIPTED_FAMILIES[name]
    return getattr(importlib.import_module(mod), cls)(spawn=int(spawn), seed=int(seed), **scripted_kwargs(m))


def load_pool(run: str) -> list:
    out = []
    for m in load_pool_file(run)["members"]:
        if is_scripted(m):
            out.append({**m, "role": m.get("role", "scripted")})
            continue
        p = m["path"] if os.path.isabs(m["path"]) else os.path.join(run, m["path"])
        out.append({**m, "path": p, "role": m.get("role", "past")})
    if not out:
        raise RuntimeError(f"{pool_path(run)}: no members")
    return out


def member_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_results(run: str) -> list:
    """Every row of <run>/league/results_*.jsonl, oldest first."""
    d = os.path.join(run, "league")
    rows = []
    try:
        names = [n for n in os.listdir(d) if n.startswith("results_") and n.endswith(".jsonl")]
    except OSError:
        names = []
    for n in names:
        try:
            with open(os.path.join(d, n), encoding="utf-8") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
        except OSError:
            pass
    rows.sort(key=lambda r: r.get("t", 0))
    return rows


def win_rates(run: str, members: list, v=None, scope: dict | None = None) -> dict:
    """{member name: Laplace win rate of the main bot}. scope[role] "window" (default) or "version" (only rows with this v)."""
    scope = scope or {}
    rows = [r for r in read_results(run) if not r.get("explore")]     # explore-1011: an exploring game is not the target policy's result
    out = {}
    for m in members:
        mine = [r for r in rows if r["member"] == m["name"]]
        if scope.get(m["role"], "window") == "version" and v is not None:
            mine = [r for r in mine if r.get("v") == v]
        mine = [1 if r.get("won") is True else 0 for r in mine][-WINDOW:]
        out[m["name"]] = (sum(mine) + 1.0) / (len(mine) + 2.0)         # Laplace: no games = 0.5
    return out


def pfsp_weights(wr: dict, mode: str = "hard") -> dict:
    """mode "hard" (default): (1 - w)^2, the members the learner loses to; "var" (9 Nov, the opus ladder): w (1 - w), AlphaStar's
    PFSP variance weighting, highest for the members the learner beats about half the time (the scripted ladder opus_L1..L4)."""
    if mode == "var":
        w = {n: max(x * (1.0 - x), EPS) for n, x in wr.items()}
    else:
        w = {n: max((1.0 - x) ** POWER, EPS) for n, x in wr.items()}
    z = sum(w.values())
    return {n: v / z for n, v in w.items()}


def _draw(run: str, pf: dict, pool: list, rng, v) -> tuple:
    """one member of pool (one role, or one group): a fixed share first (pool file "fixed_share": {name: p}), else PFSP with the role's
    mode (pool file "pfsp": {role: "hard" | "var"}). -> (member, its probability within pool, its win rate)"""
    wr = win_rates(run, pool, v, pf.get("win_scope") or {"exploiter": "version"})
    mode = (pf.get("pfsp") or {}).get(pool[0]["role"], "hard")
    pw = pfsp_weights(wr, mode)
    fixed = {m["name"]: float((pf.get("fixed_share") or {}).get(m["name"], 0.0)) for m in pool}
    f = sum(fixed.values())
    prob = {n: fixed[n] + (1.0 - f) * pw[n] for n in pw}
    m = pool[int(rng.choice(len(pool), p=[prob[x["name"]] for x in pool]))]
    return m, prob[m["name"]], wr[m["name"]]


def pick(run: str, g: int, level: str = "league", v=None) -> dict:
    """The member game g plays against: the forced one ("league:s6200"), or a forced group ("league:opus_script" = the members whose
    "group" is opus_script, drawn among themselves), else a role draw then a draw within the role (seeded by g)."""
    pf = load_pool_file(run)
    members = load_pool(run)
    rng = np.random.default_rng([int(g), 77])
    if ":" in level:
        want = level.split(":", 1)[1]
        for m in members:
            if m["name"] == want:
                return {**m, "p": 1.0, "w": None}
        grp = [m for m in members if m.get("group") == want]
        if grp:
            m, p, w = _draw(run, pf, grp, rng, v)
            return {**m, "p": p, "w": w}
        raise RuntimeError(f"{level}: no member {want!r} in {pool_path(run)} ({[m['name'] for m in members]})")
    rw = pf.get("role_weights") or {}
    roles = sorted({m["role"] for m in members})
    pr = np.array([max(float(rw.get(r, 1.0)), 0.0) for r in roles])
    pr = pr / pr.sum() if pr.sum() > 0 else np.full(len(roles), 1.0 / len(roles))
    ri = int(rng.choice(len(roles), p=pr))
    m, p, w = _draw(run, pf, [m for m in members if m["role"] == roles[ri]], rng, v)
    return {**m, "p": p * float(pr[ri]), "w": w}


def record(run: str, host: str, member: str, won, g: int, length_s=None, v=None, role: str = "past", explore=None, jit=None, exe_md5=None) -> None:
    """explore (explore-1011): the game's exploration temperature (bot/explore.py), written only when set: such a row is not the target
    policy's result, so win_rates (PFSP) and tools/league/curriculum.py leave it out. None: the row as before, byte for byte."""
    d = os.path.join(run, "league")
    os.makedirs(d, exist_ok=True)
    row = {"t": round(time.time(), 1), "g": g, "member": member, "role": role, "v": v, "won": won, "length_s": length_s}
    if explore is not None:
        row["explore"] = explore
    if jit:      # league-1011: the script's per-game draws (timing jitter, opening variant), for the report of which variant won
        row["jit"] = jit
    if exe_md5:        # ops-1011: the engine build that played the game
        row["exe_md5"] = exe_md5
    with open(os.path.join(d, f"results_{host}.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def is_league(level: str) -> bool:
    return level == "league" or level.startswith("league:")
