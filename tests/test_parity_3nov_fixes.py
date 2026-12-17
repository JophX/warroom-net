"""Regression tests for the 3 Nov parity fixes (docs/PARITY_3NOV.md items 1-7, DESIGN_NOTES 3 Nov entry).
Run: python tests/test_parity_3nov_fixes.py   (or pytest). Real-data checks skip when C:\\WarRoomBot is absent."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I  # noqa: E402

X_V5 = os.environ.get("WARROOM_X_V5", r"C:\WarRoomBot\data\x_v5")    # (3 Nov) or a re-extraction (x_stage23_e1x\out)
CAPTURE = 80                      # Upgrade_InfantryCaptureBuilding, a PLAYER upgrade
DRONE = next(i for i, u in enumerate(I._vocab_json("upgrades.json")) if u[0] == "Upgrade_AmericaBattleDrone")   # object upgrade


def test_map_name_of_folder_path():          # item 6: a path ending in the map's folder gave "maps"
    assert I.map_name_of("userdata/maps/!1v1 cxn 3 oils") == "!1v1 cxn 3 oils"
    assert I.map_name_of(r"UserData\Maps\!1v1 cxn 3 oils\!1v1 cxn 3 oils.map") == "!1v1 cxn 3 oils"


def test_history_undo():                     # item 1: a refused order is taken back, as training's label set drops it
    h = I.History()
    h.record(10, 3, [5])
    before = (dict(h.last), h.counts.copy())
    tok = h.record(20, 4, [5, 6])
    h.undo(tok)
    assert h.last == before[0] and (h.counts == before[1]).all()


def test_planstate_default_is_arm_us():     # docs/REGRESSION_3NOV.md: the only rule measured in games (9/0/7 vs 1/8/7)
    assert I.PLAN_SYNC == "all" and I.PLAN_REOPEN is True     # (fails if the environment switches an A/B arm on)
    bo = np.array([[2, CAPTURE], [2, CAPTURE], [2, DRONE], [2, DRONE], [1, 5], [0, 0]])
    ps = I.PlanState(bo)
    up = np.zeros(I.S.MAX_UPGRADES, np.uint8)
    ps.order(I.OT["queue_upgrade"], CAPTURE)
    up[CAPTURE] = 1
    ps.screen(10, up, [])
    assert ps.marked.tolist()[:2] == [True, True]          # both capture entries: no single-queue freeze
    up[CAPTURE] = 0                                          # our cancel: the state says not started
    ps.order(I.OT["cancel_upgrade"], CAPTURE)
    ps.screen(20, up, [])
    assert ps.marked.tolist()[:2] == [False, False]
    up[DRONE] = 2
    ps.screen(30, up, [])
    assert ps.marked.tolist()[2:4] == [True, True]          # its cost: every drone entry closes at the first drone


def test_planstate_no_reopen_and_player_sync():   # item 2 + the A/B arm "player" (3 Nov; untested in games)
    bo = np.array([[2, CAPTURE], [2, CAPTURE], [2, DRONE], [2, DRONE], [0, 0]])
    ps = I.PlanState(bo, reopen=False, sync="player")
    ps.order(I.OT["queue_upgrade"], CAPTURE)
    ps.order(I.OT["cancel_upgrade"], CAPTURE)            # reopen=False: a cancel changes nothing (z_k)
    assert ps.marked.tolist()[:2] == [True, False]
    up = np.zeros(I.S.MAX_UPGRADES, np.uint8)
    up[CAPTURE] = 2
    up[DRONE] = 2
    ps.order(I.OT["queue_upgrade"], DRONE)
    ps.screen(100, up, [])
    # the duplicate capture entry closes from the state (no button for an owned player upgrade); the second drone does not
    assert ps.marked.tolist()[:4] == [True, True, True, False] and ps.count["closed_by_state"] == 1
    assert int(ps.done().sum()) == 3
    off = I.PlanState(bo, reopen=False, sync="none")
    off.order(I.OT["queue_upgrade"], CAPTURE)
    off.screen(100, up, [])
    assert int(off.done().sum()) == 1                     # frozen at the duplicate: the bug


def test_weighted_order_uniform_is_permutation():  # manifest weights: all 1 = the order of before, same draws
    a = I.weighted_order([1.0] * 7, np.random.default_rng(3))
    b = np.random.default_rng(3).permutation(7)
    assert (a == b).all()
    w = [0.25, 2.0, 1.0]
    n = np.zeros(3)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        n += np.bincount(I.weighted_order(w, rng), minlength=3)
    assert np.allclose(n / 2000, w, atol=0.05)


def test_streams_independent_z_drop():       # DI-star SL config 0.8 / 0.5 (docs/research/di_star.md:23), independent
    rows = [torch.arange(i * 2, i * 2 + 2) for i in range(400)]
    st = I.Streams(rows, 400, 2, np.random.default_rng(0), z_keep=(0.8, 0.5))
    st.next()
    bo, cu = st.zon.numpy(), st.zon_cum.numpy()
    assert abs(bo.mean() - 0.8) < 0.06 and abs(cu.mean() - 0.5) < 0.08 and (bo != cu).any()
    st = I.Streams(rows, 400, 2, np.random.default_rng(0))
    st.next()
    assert (st.zon == st.zon_cum).all()


def test_policy_refuses_unknown_plan_rule():  # play and train share check_plan_rule: net only with a fixed z
    I.check_plan_rule("prefix", True)
    I.check_plan_rule("prefix", False)
    I.check_plan_rule("net", False)
    for rule, pn in (("net", True), ("v6", False)):
        try:
            I.check_plan_rule(rule, pn)
        except ValueError:
            continue
        raise AssertionError(f"{rule} plan_next={pn} accepted")


def test_net_loads_cfg_with_training_record():  # 70a6862 put stage/z_keep/... in cfg: Net(**cfg) must still load it
    cfg = {"n_tmpl": 8, "n_upg": 4, "d": 32, "layers": 1, "heads": 4, "plan_rule": "net", "hist": "kept",
           **{k: None for k in I.TRAIN_RECORD}}
    assert I.Net(**cfg).record.keys() == set(I.TRAIN_RECORD)
    try:
        I.Net(8, 4, d=32, layers=1, heads=4, n_bo_typo=100)
    except TypeError:
        return
    raise AssertionError("an unknown Net argument was accepted")


def test_every_written_cfg_key_loads():   # (4 Nov) 0b99773 wrote cfg "seed" without TRAIN_RECORD: no checkpoint since loaded
    """Every key a trainer writes into a model's cfg (a `cfg = {...}` literal with "n_tmpl", or `cfg["k"] = ...` in the
    same function) is a Net argument or a TRAIN_RECORD key, read from the source so a new key cannot be missed."""
    import ast
    import inspect
    ok = set(inspect.signature(I.Net.__init__).parameters) | set(I.TRAIN_RECORD)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad, seen = [], 0
    for rel in ("bot/imitate.py", "bot/gate_overfit.py", "bot/overfit_replay.py"):
        tree = ast.parse(open(os.path.join(root, rel), encoding="utf-8").read())
        for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            keys, net_cfg = [], False
            for n in ast.walk(fn):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Name) and t.id == "cfg" and isinstance(n.value, ast.Dict):
                            ks = [k.value for k in n.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
                            net_cfg |= "n_tmpl" in ks
                            keys += [(k, n.lineno) for k in ks]
                        for s in (t.elts if isinstance(t, ast.Tuple) else [t]):
                            if (isinstance(s, ast.Subscript) and isinstance(s.value, ast.Name) and s.value.id == "cfg"
                                    and isinstance(s.slice, ast.Constant) and isinstance(s.slice.value, str)):
                                keys.append((s.slice.value, n.lineno))
            if net_cfg:
                seen += 1
                bad += [f"{rel}:{ln} {fn.name} cfg[{k!r}]" for k, ln in keys if k not in ok]
    assert seen >= 3, f"found {seen} cfg writers (train_stream, train, gate_overfit/overfit_replay expected)"
    assert not bad, f"cfg keys Net(**cfg) refuses (add to TRAIN_RECORD or Net): {bad}"
    cfg = {"n_tmpl": 8, "n_upg": 4, "d": 32, "layers": 1, "heads": 4, "seed": 2}       # hostc's v2_s1_seed2 cfg has seed 2
    assert I.Net(**cfg).record == {"seed": 2}


def test_stage3_is_a_fine_tune_of_stage2():  # the user, 3 Nov: stage 3 = a short low-rate fine-tune after stage 2
    import tempfile
    from types import SimpleNamespace as A

    def refused(**kw):
        try:
            I.check_stage(A(**{"stream": True, "init": "", "lr": None, "stage": None, **kw}))
        except SystemExit:
            return True
        return False
    with tempfile.TemporaryDirectory() as d:
        ck = {}
        for name, cfg in (("s1", {"stage": 1}), ("s2", {"stage": 2}), ("old", {})):
            ck[name] = os.path.join(d, name + ".pt")
            torch.save({"cfg": cfg, "state": {}}, ck[name])
        assert refused(stage=3, lr=1e-5)                          # no parent
        assert refused(stage=3, init=ck["s2"])                    # no rate given: the from-scratch default is refused
        assert refused(stage=3, init=ck["s1"], lr=1e-5)           # the parent is not a stage-2 model
        assert refused(stage=2, stream=False)                     # the manifest is read by the streamed trainer only
        for parent in ("s2", "old"):                               # a stage-2 parent, or one from before the stages
            a = A(stream=True, init=ck[parent], lr=1e-5, stage=3)
            I.check_stage(a)
            assert a.lr == 1e-5
    a = A(stream=True, init="", lr=None, stage=2)
    I.check_stage(a)
    assert a.lr == I.LR_SCRATCH                                    # any other run: the old default


def _capture_pair_in_file(f):
    """Whether this seat file still holds the cancelled Capture Building click (x_v5). A re-extraction from 3 Nov on drops
    every full-refund queue-cancel pair before any plan rule (extract.drop_queue_cancel, 2e7c1eb; x_stage23_e1x), so
    there both plan rules see one capture click and nothing to take back."""
    with np.load(f) as d:
        typ, tm = d["type"].astype(np.int64), d["tmpl"].astype(np.int64)
    return bool(((typ == I.OT["cancel_upgrade"]) & (tm == CAPTURE)).any())


def _library_row(path, gid, slot):
    z = np.load(path)
    i = np.nonzero((z["gid"].astype(str) == gid) & (z["slot"].astype(int) == slot))[0]
    assert len(i) == 1, (path, gid, slot, i)
    return z["bo"][i[0]], z["cum"][i[0]]


def test_training_z_equals_library_entry():   # --plan-rule net: a game's training z IS its plans_net.npz row
    f = os.path.join(X_V5, "3939234_1.npz")
    if not (os.path.isfile(f) and os.path.isfile(I.PLANS_NET)):
        return
    nt, nu = I.vocab_sizes()
    lib_bo, lib_cum = _library_row(I.PLANS_NET, "3939234", 1)
    row = I._plan_row(f, "net", nt, nu)
    assert (row["bo"] == lib_bo).all() and (row["cum"] == lib_cum).all()
    for refused in (False, True):            # whatever the label set leaves out, the game has one plan
        _, bo, cum, keep, *_ = I._file_parts(f, True, True, False, False, refused, "net")
        assert (bo == lib_bo).all() and (cum == lib_cum).all(), refused
    _, bo_p, cum_p, *_ = I._file_parts(f, True, True, False, False, False, "prefix")
    p = I._plan_row(f, "prefix", nt, nu)     # the prefix rule: training (label set) == library function with the default flags
    assert (bo_p == p["bo"]).all() and (cum_p == p["cum"]).all()
    if _capture_pair_in_file(f):             # and this game's two rules differ (the cancelled Capture Building)
        assert not (bo_p == lib_bo).all()
    else:                                    # the pair dropped at extraction: one plan under both rules
        assert (bo_p == lib_bo).all() and (cum_p == lib_cum).all()


def test_net_plan_for_resolves_the_same_game():   # a net model handed a prefix plan plays that game's net plan
    f = os.path.join(X_V5, "3939234_1.npz")
    if not (os.path.isfile(f) and os.path.isfile(I.PLANS_NET)):
        return
    nt, nu = I.vocab_sizes()
    p = I._plan_row(f, "prefix", nt, nu)
    lib_bo, lib_cum = _library_row(I.PLANS_NET, "3939234", 1)
    for src in ({"gid": "3939234", "slot": 1}, {"gid": "3939234", "slot": 1, "npz": f}):
        q = I.net_plan_for({**src, "bo": p["bo"], "cum": p["cum"], "rule": "prefix"})
        assert q["rule"] == "net" and (q["bo"] == lib_bo).all() and (q["cum"] == lib_cum).all(), src
    try:
        I.net_plan_for({"gid": "0", "slot": 9, "bo": p["bo"], "cum": p["cum"]})
    except ValueError:
        return
    raise AssertionError("a game outside the net library was accepted")


def test_net_plan_drops_duplicate_capture():  # plans.npz rows 1905, 2292, 3819: capture queued, cancelled, queued again
    f = os.path.join(X_V5, "3939234_1.npz")
    if not os.path.isfile(f):
        return
    nt, nu = I.vocab_sizes()
    p, n = I._plan_row(f, "prefix", nt, nu), I._plan_row(f, "net", nt, nu)
    cap = lambda bo: int(((bo[:, 0] == 2) & (bo[:, 1] == CAPTURE)).sum())
    assert cap(n["bo"]) == 1                 # the net plan holds the one capture the player kept, whichever extraction
    if _capture_pair_in_file(f):             # x_v5: the net rule takes the click back (with the game's 6 unit cancels)
        assert cap(p["bo"]) == 2 and n["undone"] == 7
    else:                                    # e1x: extraction already dropped those 7 queue-cancel pairs
        assert cap(p["bo"]) == 1 and n["undone"] == 0


if __name__ == "__main__":
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            print("ok", k)
