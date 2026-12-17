"""botfix-1011: unit tests of the strategy-bot fixes (oil killer hold(), the clearly-ahead rule, Flashbang force-fire)."""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, obs_spec as S, scripted_opus as O, scripted_oilkiller as OK  # noqa: E402

NE = len(S.ENTITY)
E = S.ENTITY.index
DERRICK = O.DERRICK


def mk_obs(rows, t=100.0):
    """rows: dicts (tm, rel, x, y, struct/inf/veh, ghost, idle)"""
    ent = np.zeros((len(rows), NE), dtype=np.float32)
    for i, r in enumerate(rows):
        ent[i, E("template")], ent[i, E("relation")] = r["tm"], r["rel"]
        ent[i, E("x")], ent[i, E("y")] = r["x"], r["y"]
        ent[i, E("structure")] = 1.0 if r.get("struct") else 0.0
        ent[i, E("infantry")] = 1.0 if r.get("inf") else 0.0
        ent[i, E("vehicle")] = 1.0 if r.get("veh") else 0.0
        ent[i, E("ghost")] = 1.0 if r.get("ghost") else 0.0
        ent[i, E("idle")] = 1.0 if r.get("idle", True) else 0.0
        ent[i, E("built")], ent[i, E("hp")] = 1.0, 1.0
    obs = types.SimpleNamespace(entities=ent, ids=list(range(100, 100 + len(rows))), header={"frame": int(t * 60), "map_w": 2000.0},
                                scalars=np.zeros(len(S.SCALAR)), queue=None, upgrades=None, powers=None, planes=None)
    obs.can = lambda r, o: True
    return obs


def mk_bot():
    b = OK.OilKillerBot(spawn=1)
    b.home = (0.8, 0.15)
    b.es = (0.15, 0.8)
    b.cands, b.claimed = [], set()
    return b


def orders(b):
    return [(c[2].type, tuple(c[2].units), c[2].target_row) for c in b.cands]


def test_oil_killer_force_fires_oil_then_pushes_out():
    b = mk_bot()
    c = b.M.p(OK.DROPS[0])
    b.circle = c
    rows = [dict(tm=O.MD, rel=0, x=c[0], y=c[1]), dict(tm=O.RANGER, rel=0, x=c[0] + .01, y=c[1]),
            dict(tm=DERRICK, rel=1, x=c[0] + 0.02, y=c[1] + 0.02, struct=True)]       # a civilian (neutral) derrick in reach
    w = O.World(mk_obs(rows), b.home, b.es)
    b.dropped = {100, 101}
    b.hold(w, [])                                   # none of the bot's 3 spots live: the civilian oil is still a target
    ty = orders(b)
    assert ("force_attack_object", (0,), 2) in ty, ty
    # the oils are dead: both push out at a known building
    b2 = mk_bot()
    b2.circle = c
    rows = [dict(tm=O.MD, rel=0, x=c[0], y=c[1]), dict(tm=O.RANGER, rel=0, x=c[0] + .01, y=c[1]),
            dict(tm=O.CC, rel=2, x=0.2, y=0.8, struct=True, ghost=True)]
    w = O.World(mk_obs(rows), b2.home, b2.es)
    b2.dropped = {100, 101}
    b2.hold(w, [])
    ty = orders(b2)
    assert sorted(t for t, _, _ in ty) == ["attack_move"] or all(t == "attack_move" for t, _, _ in ty) and ty, ty


def test_forgets_target_out_of_view_and_circle():
    b = mk_bot()
    c = b.M.p(OK.DROPS[0])
    b.circle = c
    far = (c[0] + 0.2, c[1])                        # outside the circle: never a target
    rows = [dict(tm=O.RANGER, rel=0, x=c[0], y=c[1]), dict(tm=O.RANGER, rel=2, x=far[0], y=far[1], inf=True),
            dict(tm=O.RANGER, rel=2, x=c[0] + .02, y=c[1], inf=True, ghost=True),        # in the circle but out of view (a ghost)
            dict(tm=DERRICK, rel=2, x=c[0] - .02, y=c[1], struct=True)]
    w = O.World(mk_obs(rows), b.home, b.es)
    b.dropped = {100}
    b.hold(w, [])
    assert all(t != "force_attack_object" or tr == 3 for t, _, tr in orders(b)), orders(b)


def test_ahead_rule():
    b = O.OpusBot(spawn=1)
    b.home, b.es = (0.8, 0.15), (0.15, 0.8)
    mine = [dict(tm=O.RANGER, rel=0, x=0.5, y=0.5, inf=True) for _ in range(12)]
    foe = [dict(tm=O.RANGER, rel=2, x=0.45, y=0.5, inf=True)]
    for t, rows in ((100.0, mine + foe * 3), (136.0, mine), (130.0, mine + [dict(tm=O.CC, rel=2, x=0.2, y=0.8, struct=True, ghost=True)])):
        w = O.World(mk_obs(rows, t), b.home, b.es)
        b.update_ahead(w)
    assert b.ahead_now
    b.cands, b.claimed = [], set()
    b.ahead_go(w)
    assert b.cands and b.cands[0][2].type == "attack_move", [c[2].type for c in b.cands]
    # a big enemy army in view: not ahead (a new bot)
    b2 = O.OpusBot(spawn=1)
    b2.home, b2.es = b.home, b.es
    for t in (100.0, 140.0):
        b2.update_ahead(O.World(mk_obs(mine + foe * 4, t), b2.home, b2.es))
    assert not b2.ahead_now


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)


def test_no_family_attribute_shadows_a_base_method():
    """botfix-1011: DestructorBot.fighters (a set) shadowed OpusBot.fighters() so update_ahead raised every step and the bot sent no order."""
    import importlib
    from bot import league as LG
    for name, (mod, cls, _) in LG.SCRIPTED_FAMILIES.items():
        bot = getattr(importlib.import_module(mod), cls)(spawn=0, seed=1)
        for base in type(bot).__mro__[1:]:
            for k, v in vars(base).items():
                if callable(v) and k in vars(bot) and not callable(vars(bot)[k]):
                    raise AssertionError(f"{cls}: instance attribute {k!r} shadows {base.__name__}.{k}()")
        assert callable(bot.ahead_fighters)
