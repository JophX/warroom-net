"""(v7, 4 Nov) The guard's mode as a learned argument (cfg "guard_arg"): the pros give GuardMode 2 (flying units only) in 1,010
of 28,197 guards of x_stage1_e1x; every model before it sent mode 0. Training labels the mode (arg_index, ARG_GUARD + mode), the
arg head masks a limited mode to orderable rows whose template has its button (upgrade_rules.json guard_buttons, read from
the game's INI), and play draws the mode before the units, keeps the units to the button's rows and sends the mode as
Order.power (WarRoomActions.cpp MSG_DO_GUARD_*). A model without the key is unchanged: no guard arg, power -1 (normal).
Run: python tests/test_guard_arg_4nov.py (or pytest). The real-data check skips when the data is absent."""
import glob
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B  # noqa: E402
from bot import imitate as I  # noqa: E402
from bot import obs_spec as S  # noqa: E402

torch.set_num_threads(1)
X1 = os.environ.get("WARROOM_X_STAGE1", r"C:\WarRoomBot\data\x_stage1_e1x\out")
E = S.ENTITY.index
NT, NU = I.vocab_sizes()
GP, MOVE = I.OT["guard_position"], I.OT["move"]
FLY = I.guard_rows()[2]                      # the templates with the flying-units-only button
OTHER = next(t for t in range(1, NT) if t not in FLY)


def row(tmpl, rel, structure=0, x=0.5, y=0.5):
    r = np.zeros(S.ENTITY_FLOATS, np.float32)
    r[[E("template"), E("relation"), E("structure"), E("x"), E("y"), E("built"), E("hp")]] = [tmpl, rel, structure, x, y, 1, 1]
    return r


def guard_obs(fly_tmpl=None) -> B.Observation:
    """Own rows 0 (a jet with the button when fly_tmpl is given, else another unit) and 1 (a unit without it), 2 an own building,
    3 an enemy; the engine's legal block says rows 0 and 1 may move and guard."""
    ents = np.stack([row(fly_tmpl if fly_tmpl is not None else OTHER, 0, x=0.3, y=0.3), row(OTHER, 0, x=0.35, y=0.3),
                     row(OTHER, 0, structure=1, x=0.2, y=0.2), row(OTHER, 2, x=0.8, y=0.8)])
    n = len(ents)
    lo = np.zeros(n, np.uint64)
    lo[[0, 1]] = (np.uint64(1) << np.uint64(GP)) | (np.uint64(1) << np.uint64(MOVE))
    return B.Observation(
        header={"frame": 900, "n_entities": n, "reserved1": 0, "illegal": 0, "sent": 0},
        entities=ents, ids=np.array([101, 102, 103, 201], np.uint32), planes=np.zeros((S.PLANES, S.GRID, S.GRID), np.uint8),
        scalars=np.zeros(S.SCALARS, np.float32), order_mask=np.ones(len(S.ORDERS), bool), unit_mask=np.array([1, 1, 1, 0], bool),
        buildable=np.zeros(0, np.int32), buildable_by=np.zeros(0, np.int32), powers=np.full(S.MAX_POWERS, -1, np.float32),
        sciences=np.zeros(S.MAX_SCIENCES, bool), own_sciences=np.zeros(S.MAX_SCIENCES, np.uint8),
        enemy_sciences=np.zeros(S.MAX_SCIENCES, np.uint8), upgrades=np.zeros(S.MAX_UPGRADES, np.uint8),
        enemy_powers=np.full(S.MAX_POWERS, -1, np.float32), queue=np.zeros((S.MAX_QUEUE, S.QUEUE_FIELDS), np.float32),
        events=np.zeros((S.MAX_EVENTS, S.EVENT_FIELDS), np.float32), legal_obj=lo, legal_tgt=np.zeros(n, np.uint64))


def batch(tmpls, umask, typ):
    """A minimal batch for arg_allowed: one decision, the rows' templates and orderable mask."""
    L = len(tmpls)
    ent = torch.zeros(1, L, S.ENTITY_FLOATS)
    ent[0, :, E("template")] = torch.tensor(tmpls, dtype=torch.float32)
    return {"ent": ent, "umask": torch.tensor([umask], dtype=torch.bool), "powers": torch.full((1, S.MAX_POWERS), -1.0),
            "sciences": torch.zeros(1, S.MAX_SCIENCES)}, torch.tensor([typ])


def _policy(tmp, guard_arg):
    torch.manual_seed(0)
    cfg = {"n_tmpl": NT, "n_upg": NU, "d": 32, "layers": 1, "heads": 4, "pointer": True, "v2": True,
           **({"guard_arg": True} if guard_arg else {})}
    p = os.path.join(tmp, f"g{int(guard_arg)}.pt")
    torch.save({"cfg": cfg, "state": I.Net(**cfg).state_dict()}, p)
    return I.Policy(p, device="cpu", upgrade_mask=False, power_lock=False, button_rules=False, legal_menu=False)


def _guard(pol, obs, mode=None):
    """One decision of pol with the type forced to guard_position and, for a guard_arg model, the arg to ARG_GUARD + mode;
    every later draw takes its most likely allowed value. Returns (the draws' logits, the unit mask the pointer saw, orders)."""
    seen, cap = [], {}

    def draw(logits, temp=None):
        seen.append(logits.detach().clone())
        if len(seen) == 1:
            assert float(logits[GP]) > -1e3, "guard_position closed"
            return GP
        if len(seen) == 2 and mode is not None:
            return I.ARG_GUARD + mode
        return int(torch.argmax(logits))
    ud = pol.net.unit_decode

    def decode(ctx, ents, um, **kw):
        cap["um"] = um[0].clone()
        return ud(ctx, ents, um, **kw)
    pol._sample, pol.net.unit_decode = draw, decode
    return seen, cap.get, pol.act(obs)


# ---------------------------------------------------------------- labels and the head's classes
def test_arg_index_and_power():
    typ = np.array([GP, GP, GP, GP, MOVE, I.OT["power"]])
    power = np.array([0, 2, -1, 3, 2, 5])
    v6 = I.arg_index(typ, power)
    v7 = I.arg_index(typ, power, guard=True)
    assert v6.tolist() == [-1, -1, -1, -1, -1, I.ARG_POWER + 5]            # a model before the key: no guard label
    assert v7.tolist() == [I.ARG_GUARD, I.ARG_GUARD + 2, -1, -1, -1, I.ARG_POWER + 5]   # mode 3 is no GuardMode: none
    for m in range(I.N_GUARD):
        assert I.arg_power(GP, I.ARG_GUARD + m) == m
    assert I.arg_power(GP, -1) == -1 and I.arg_power(I.OT["power"], I.ARG_POWER + 5) == 5
    assert I.ARG_GUARD == I.N_ARG and I.N_GUARD == 3        # the guard classes come after every v6 class: v6 indices unchanged


def test_net_widths():
    for kw, n in ((dict(v2=True), I.N_ARG), (dict(v2=True, guard_arg=True), I.N_ARG + I.N_GUARD), (dict(guard_arg=True), None)):
        net = I.Net(NT, NU, d=32, layers=1, heads=4, **kw)
        assert net.guard_arg == ("guard_arg" in kw and kw.get("v2", False)) and I.net_n_arg(net) == (n or I.N_ARG)
        if n is None:
            assert not hasattr(net, "arg_head")              # no v2: no arg head at all, guard_arg ignored
            continue
        assert net.arg_head[-1].out_features == n and net.arg_emb.num_embeddings == n + 1
        assert (I.arg_types_of(net) >= I.GUARD) == net.guard_arg


def test_arg_allowed_guard():
    FLYT = FLY[0]
    for tmpls, um, typ, want in (([FLYT, OTHER], [1, 1], GP, {0, 2}),      # a jet orderable: normal and flying-only
                                 ([FLYT, OTHER], [0, 1], GP, {0}),         # the jet not orderable: normal only
                                 ([OTHER, OTHER], [1, 1], GP, {0}),
                                 ([FLYT, OTHER], [1, 1], MOVE, set())):    # not a guard: no guard class
        b, t = batch(tmpls, um, typ)
        a = I.arg_allowed(b, t, I.N_ARG + I.N_GUARD)[0]
        assert {m for m in range(I.N_GUARD) if a[I.ARG_GUARD + m]} == want, (tmpls, um, typ)
        assert not a[:I.N_ARG].any()                         # nothing of the v6 classes for a guard or a move
        assert I.arg_allowed(b, t).shape[1] == I.N_ARG       # the v6 width: unchanged
    assert I.guard_rows()[1] == []                           # no object has the without-pursuit button: mode 1 never allowed


def test_make_order_sends_the_mode():
    for power, want in ((2, 2), (0, 0), (-1, -1)):
        o = I.make_order(GP, [0], -1, -1, 100, -1, 30, power=power)
        assert o.type == "guard_position" and o.power == want and o.target_kind == "point"
    assert I.make_order(MOVE, [0], -1, -1, 100, -1, 30, power=2).power == -1     # only the arg types and the guard carry it


def test_check_data_for_guard():
    for gd, gn in ((False, False), (True, True)):
        I.check_data_for(NS(view_mask=False, btn=0, guard_arg=gn), NS(view_mask=False, btn=False, guard_arg=gd))
    for gd, gn in ((False, True), (True, False)):
        try:
            I.check_data_for(NS(view_mask=False, btn=0, guard_arg=gn), NS(view_mask=False, btn=False, guard_arg=gd))
        except ValueError:
            continue
        raise AssertionError(f"guard_arg model {gn} on data {gd} accepted")


def test_set_data_flags_guard():
    saved = I.GUARD_ARG
    try:
        I.set_data_flags({"guard_arg": True})
        assert I.GUARD_ARG is True
        I.set_data_flags({})
        assert I.GUARD_ARG is False and dict(I.INPUT_DEFS)["guard_arg"] is False
    finally:
        I.GUARD_ARG = saved


# ---------------------------------------------------------------- play: Policy draws the mode, narrows the units, sends it
def test_policy_guard_mode():
    with tempfile.TemporaryDirectory() as tmp:
        pol = _policy(tmp, True)
        assert pol.net.guard_arg and pol.net.n_arg == I.N_ARG + I.N_GUARD
        # a jet with the button: the arg draw offers normal and flying-only; flying-only keeps the units to the jet
        seen, um, out = _guard(pol, guard_obs(FLY[0]), mode=2)
        al = seen[1]
        assert al.shape[0] == pol.net.n_arg
        assert float(al[I.ARG_GUARD]) > -1e3 and float(al[I.ARG_GUARD + 2]) > -1e3 and float(al[I.ARG_GUARD + 1]) <= -1e3
        assert bool((al[:I.N_ARG] <= -1e3).all())
        assert um("um").tolist() == [True, False, False, False]           # only the row with the button
        assert len(out) == 1 and out[0].type == "guard_position" and out[0].power == 2 and out[0].units == [0]
        # normal: any of the rows the engine lets guard (rows 0 and 1), mode 0 sent
        seen, um, out = _guard(_policy(tmp, True), guard_obs(FLY[0]), mode=0)
        assert um("um").tolist() == [True, True, False, False]
        assert out[0].type == "guard_position" and out[0].power == 0 and set(out[0].units) <= {0, 1}
        # no unit with the button: flying-only is closed
        seen, um, out = _guard(_policy(tmp, True), guard_obs(None), mode=0)
        assert float(seen[1][I.ARG_GUARD + 2]) <= -1e3 and out[0].power == 0
        # the jet is orderable but the engine does not let it guard: flying-only closed too (play's legal cut)
        obs = guard_obs(FLY[0])
        obs.legal_obj[0] = np.uint64(1) << np.uint64(MOVE)
        seen, um, out = _guard(_policy(tmp, True), obs, mode=0)
        assert float(seen[1][I.ARG_GUARD + 2]) <= -1e3 and um("um").tolist() == [False, True, False, False]


def test_policy_without_guard_arg_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        pol = _policy(tmp, False)
        assert not pol.net.guard_arg and pol.net.n_arg == I.N_ARG
        seen, um, out = _guard(pol, guard_obs(FLY[0]))
        assert all(s.shape[0] != I.N_ARG for s in seen[1:])                # no arg draw for a guard
        assert um("um").tolist() == [True, True, False, False] and out[0].power == -1


# ---------------------------------------------------------------- the pros' data: the table covers every mode-2 guard
def test_pros_mode2_units_have_the_button():
    files = sorted(glob.glob(os.path.join(X1, "*.npz")))
    if not files:
        print("  (skipped: no stage-1 data)")
        return
    fly, n_g, n_2, n_f = set(FLY), 0, 0, 0
    for f in files[::max(1, len(files) // 400)]:
        d = np.load(f)
        if "power" not in d.files:
            continue
        typ, power = d["type"].astype(np.int64), d["power"].astype(np.int64)
        g = np.nonzero(typ == GP)[0]
        if not len(g):
            continue
        n_f += 1
        off = np.concatenate([[0], np.cumsum(d["ent_n"].astype(np.int64))])
        tm = d["ent_tmpl"]
        for i in g:
            n_g += 1
            assert power[i] in (-1, 0, 2), (f, i, power[i])                    # mode 1 never occurs
            if power[i] == 2:
                n_2 += 1
                us = [int(u) for u in d["units"][i] if u >= 0]
                assert us and all(int(tm[off[i] + u]) in fly for u in us), (f, i)
                lab = I.arg_index(typ[i:i + 1], power[i:i + 1], guard=True)[0]
                assert lab == I.ARG_GUARD + 2
    assert n_2 > 0, "no mode-2 guard in the sample"
    print(f"  {n_f} files with guards: {n_g} guards, {n_2} mode 2, all on units with the button")


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v()
            print("ok", k)
