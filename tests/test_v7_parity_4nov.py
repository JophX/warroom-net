"""(4 Nov) v7 train/play parity, per arm (z_rep v2 and alphastar). What play hands the net about the plan, the start, the map,
the start money and the player is what training's Data.batch gives the same decision of the same game:
- MadeCount through play's order hook (Policy._v7_order, refused orders taken back) is training's made_counts, and a take-over's
  counts (file_made_count, Policy.v7_restore) are training's at its first decision;
- the plan play is handed (v7_plan_for: the library row, or the npz) is the one training builds from the file (plan_v7, plan_z "net");
- a borrowed plan's places and done flags are the same through PlanFeeder (training) and Policy (play);
- the inputs Net.encode gets in play (Policy._act on the file's decisions as the bridge hands them) equal Data.batch's;
- the v7 arms read no prefix pointer (z_done) and play's missing z_on_cum is training's kept statistic.
Run: python -m pytest tests/test_v7_parity_4nov.py. Real-data checks skip when the data is absent (WARROOM_X_E1X, WARROOM_PLANS_V7)."""
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from bot import buttons  # noqa: E402
from bot import imitate as I  # noqa: E402
from bot import obs_spec as S  # noqa: E402
import test_btn_view_3nov as BV  # noqa: E402  (obs_of_file, sidecar_lines)

torch.set_num_threads(1)
GID, SLOT = "3939234", 1
GAME = f"{GID}_{SLOT}"
NT, NU = I.vocab_sizes()
E = S.ENTITY.index
OT = I.OT
FLAGS = ("HIST_KEPT", "PLAN_RULE", "REFUSED_UPGRADES", "VIEW_MASK", "BTN", "Z_REP", "GUARD_ARG")
ARMS = ("v2", "alphastar")


class Npz(dict):
    """An extracted file read once (an NpzFile decompresses a key again at every access)."""

    def __init__(self, path):
        z = np.load(path)
        super().__init__({k: z[k] for k in z.files})
        self.files = list(z.files)


class Captured(Exception):
    pass


def cfg_of(z_rep: str, maps: list, players: list) -> dict:
    """The v7 smoke run's cfg (hosta v7smoke/runs/v2_s1/last.pt), small."""
    return {"n_tmpl": NT, "n_upg": NU, "d": 32, "layers": 1, "heads": 4, "history": True, "cont": I.CONT, "pointer": True,
            "angle_bins": I.ANGLE_BINS, "v2": True, "loc_margin": I.LOC_MARGIN, "v3": True, "memory": True, "n_maps": len(maps),
            "maps": maps, "events": True, "delay_fine": True, "coord": True, "offset": True, "plan_next": False,
            "n_bo": I.N_AS if z_rep == "alphastar" else I.N_BO, "players": players, "style": False, "hist": "kept",
            "plan_rule": "net", "btn": len(buttons.STATES), "view_mask": True, "angle_loc": True, "z_rep": z_rep, "spawn": True,
            "guard_arg": True, "refused_upgrades": True, "noop": "engine", "type_loss": "plain", "units_loss": "stop", "seed": 0}


def save_model(path, cfg) -> str:
    torch.manual_seed(0)
    torch.save({"cfg": cfg, "state": I.Net(**cfg).state_dict()}, path)
    return str(path)


def policy(path, plan, map_name=None, player=None, cash=10000.0):
    return I.Policy(path, device="cpu", plan=plan, map_name=map_name, player=player, cash=cash,
                    upgrade_mask=False, power_lock=False, button_rules=False, legal_menu=False)


# ---------------------------------------------------------------- the real game
@pytest.fixture(scope="module")
def real():
    f = os.path.join(BV.X_E1X, GAME + ".npz")
    if not (os.path.isfile(f) and os.path.isfile(I.PLANS_V7)):
        pytest.skip(f"real data absent ({f}, {I.PLANS_V7})")
    gi = I.game_index().get(GID)
    if not gi:
        pytest.skip(f"game {GID} is not in the game index")
    d = Npz(f)
    me = next(q for q in gi["players"] if str(q.get("slot")) == str(SLOT))
    players = [q["id"] for q in gi["players"] if q.get("id") != me["id"]] + [me["id"]]     # the player second: pid 2, not 1
    maps = ["a map before it", gi["map"], "a map after it"]                                 # its map id 2
    side = os.path.join(BV.X_E1X, GAME + ".buttons.jsonl.gz")
    typ = d["type"].astype(np.int64)
    return NS(f=f, d=d, gi=gi, me=me, players=players, maps=maps, typ=typ, tmpl=d["tmpl"].astype(np.int64),
              target=d["target"].astype(np.int64), frame=d["frame"].astype(np.int64),
              off=np.concatenate([[0], np.cumsum(d["ent_n"].astype(np.int64))])[:-1],
              lines=BV.sidecar_lines(side) if os.path.isfile(side) else {},
              keep=I.keep_rows(d, typ, upgrades=True)[0], pv=I.plan_v7(d, NT, NU), cash=float(gi.get("cash") or 10000))


@pytest.fixture(scope="module")
def built(real, tmp_path_factory):
    """Per arm: its cfg, a tiny model of it, and training's Data of the game (the flags the model's cfg sets)."""
    out, saved = {}, {k: getattr(I, k) for k in FLAGS}
    try:
        for arm in ARMS:
            cfg = cfg_of(arm, real.maps, real.players)
            I.set_data_flags(cfg)
            data = I.Data(BV.X_E1X, "cpu", files=[real.f], split="train", maps=real.maps, players=real.players)
            out[arm] = NS(cfg=cfg, data=data, path=save_model(tmp_path_factory.mktemp(arm) / "m.pt", cfg))
    finally:
        for k, v in saved.items():
            setattr(I, k, v)
    return out


def own_plan(real) -> dict:
    """The game's plan as pick_plan hands it from the v7 library (Policy completes it with v7_plan_for)."""
    z = np.load(I.PLANS_V7)
    i = np.nonzero((z["gid"].astype(str) == GID) & (z["slot"].astype(int) == SLOT))[0]
    assert len(i) == 1, f"{GAME} has {len(i)} rows in {I.PLANS_V7}"
    i = int(i[0])
    return {"bo": z["bo"][i], "cum": z["cum"][i], "gid": GID, "slot": SLOT, "rule": "net", "path": I.PLANS_V7}


def run_play(pol, real, start: int = 0, stop: int | None = None) -> dict:
    """Play's net inputs at the file's decisions start..stop-1: each decision's observation as the bridge hands it (obs_of_file,
    with the sidecar's button line; the header's illegal counter counts the orders before it that keep_rows drops: the game
    did not take them), Policy._act up to Net.encode (captured), then the file's own order through play's hook (_v7_order)."""
    got, cur = {}, [None]

    def rec(b):
        got[cur[0]] = {k: v.clone() for k, v in b.items() if torch.is_tensor(v)}
        raise Captured

    pol.net.encode = rec
    illegal = np.concatenate([[0], np.cumsum(~real.keep)])
    for i in range(start, len(real.typ) if stop is None else min(stop, len(real.typ))):
        cur[0] = i
        obs = BV.obs_of_file(real.d, i, real.off, real.lines.get(int(real.frame[i])))
        obs.header["illegal"] = int(illegal[i])
        try:
            pol._act(obs)
        except Captured:
            pass
        pol._v7_order(int(real.typ[i]), int(real.tmpl[i]), int(real.target[i]), obs, True)
    return got


def keys_of(arm: str) -> tuple:
    return ("map", "cash", "pid", "z_bo", "z_cum", "spawn") + ((tuple(I.ZV_DT) + ("zv_done", "zv_now")) if arm == "v2" else ())


def compare(got: dict, data, arm: str, lo: int = 0, hi: int | None = None) -> int:
    rows = [int(i) for i in data.file_rows[0].tolist() if lo <= i < (hi if hi is not None else 1 << 30)]
    n = 0
    for i in rows:
        if i not in got:
            continue
        tb = data.batch(torch.tensor([i]))
        for k in keys_of(arm):
            p, t = got[i][k], tb[k]
            assert p.shape == t.shape and p.dtype == t.dtype, (i, k, p.shape, t.shape, p.dtype, t.dtype)
            assert torch.equal(p, t), (i, k, p, t)
        assert float(got[i]["z_on"]) == 1.0, i                # a plan: training's kept plan (Streams z_on 1)
        assert "z_on_cum" not in got[i], i                    # its statistic shown with it (encode_v3: z_on_cum absent = z_on)
        n += 1
    assert n >= 0.95 * len(rows), (n, len(rows))
    return n


# ---------------------------------------------------------------- (a, b) MadeCount: play's hook, training's counts, a take-over
@pytest.mark.parametrize("game", [GAME, "4105599_0", "3921583_0"])     # the last two: 9 and 4 cancel_construct, 1 cancel_unit
def test_made_count_play_hook_is_training(game):
    """Play counts the orders it sends (cancel_construct: its target's template from the observation) and takes back the
    one the game refused; training counts the file's orders that took effect (made_counts): equal before every decision."""
    f = os.path.join(BV.X_E1X, game + ".npz")
    if not os.path.isfile(f):
        pytest.skip(f"{f} absent")
    d = Npz(f)
    typ, tm, tg = d["type"].astype(np.int64), d["tmpl"].astype(np.int64), d["target"].astype(np.int64)
    keep = I.keep_rows(d, typ, upgrades=True)[0]
    off = np.concatenate([[0], np.cumsum(d["ent_n"].astype(np.int64))])[:-1]
    pv = I.plan_v7(d, NT, NU)
    things = [tuple(int(v) for v in t) for t in pv["things"]]
    pol = NS(made=I.MadeCount())
    n_cancel = 0
    for i in range(len(typ)):
        assert [pol.made.count(t) for t in things] == pv["mc"][i].tolist()[:len(things)], i
        a, k = int(off[i]), int(d["ent_n"][i])
        ent = np.zeros((k, S.ENTITY_FLOATS), np.float32)
        ent[:, E("template")] = d["ent_tmpl"][a:a + k]
        I.Policy._v7_order(pol, int(typ[i]), int(tm[i]), int(tg[i]), NS(entities=ent), True)
        if typ[i] in (OT["cancel_construct"], OT["cancel_unit"], OT["cancel_upgrade"]) and keep[i]:
            n_cancel += int(pol.made.last is not None)
        if not keep[i]:
            pol.made.refused()                    # the next observation's illegal counter is up (_act_rows)
    assert len(things) > 5 and int(pv["mc"][-1].sum()) > 20, "a game that makes things"
    assert game == GAME or n_cancel > 0, "a cancel that took a count back"
    print(f"{game}: {len(typ)} decisions, {len(things)} things, {n_cancel} cancels counted")


def test_takeover_counts_are_training(real):
    """file_made_count(d, F) (a take-over at frame F) = training's counts at the file's first decision at or after F."""
    fr, things = real.frame, [tuple(int(v) for v in t) for t in real.pv["things"]]
    first = np.nonzero(np.concatenate([[True], fr[1:] > fr[:-1]]))[0]
    for i in first[np.linspace(0, len(first) - 1, 25).astype(int)]:
        mc = I.file_made_count(real.d, int(fr[i]))
        assert mc.last is None
        assert [mc.count(t) for t in things] == real.pv["mc"][i].tolist()[:len(things)], (i, int(fr[i]))
    end = I.file_made_count(real.d, int(fr[-1]) + 1)
    last = real.pv["mc"][-1].astype(np.int64)
    r = len(fr) - 1
    if real.keep[r] and real.typ[r] in I.MADE_TYPES and real.tmpl[r] >= 0:
        last[things.index((2 if real.typ[r] == OT["queue_upgrade"] else 1, int(real.tmpl[r])))] += 1
    assert [end.count(t) for t in things] == last.tolist()[:len(things)]


# ---------------------------------------------------------------- (c) the plan play is handed is the plan training builds
def test_library_row_is_training_plan(real):
    pv = real.pv
    bo, cum, undone = I.plan_z(real.d, "net", NT, NU)
    assert np.array_equal(pv["bo"], bo) and np.array_equal(pv["cum"], cum) and np.array_equal(pv["undone"], undone)
    row = I.v7_plan_for(own_plan(real))
    via = I.v7_plan_for({"npz": real.f, "gid": GID, "slot": SLOT})
    for p in (row, via):
        for k in I.V7_ROW_KEYS + ("bo", "cum"):
            assert np.array_equal(np.asarray(p[k]), pv[k]), k
        assert np.array_equal(np.asarray(p["spawn"], np.float32), I.file_spawn(real.d))
    z = np.load(I.PLANS_V7)
    i = int(np.nonzero((z["gid"].astype(str) == GID) & (z["slot"].astype(int) == SLOT))[0][0])
    assert int(z["n_dec"][i]) == len(real.typ)


# ---------------------------------------------------------------- (d) done flags; a borrowed plan
def test_done_flags_numpy_torch_counts(real):
    pv = real.pv
    things = [tuple(int(v) for v in t) for t in pv["things"]]
    real_ = pv["zv_op"] > 0
    tr = I.plan_done(torch.as_tensor(pv["zv_rank"])[None].expand(len(pv["mc"]), -1), torch.as_tensor(pv["zv_col"])[None].expand(len(pv["mc"]), -1),
                     torch.as_tensor(pv["mc"]), torch.as_tensor(real_)[None].expand(len(pv["mc"]), -1))
    for i in range(0, len(pv["mc"]), 3):
        cnt = dict(zip(things, pv["mc"][i].tolist()))
        play = I.done_from_counts(pv["zv_op"], pv["zv_idx"], pv["zv_rank"], lambda k: cnt.get(k, 0))
        assert np.array_equal(play, I.plan_done(pv["zv_rank"], pv["zv_col"], pv["mc"][i], real_)), i
        assert np.array_equal(play, tr[i].numpy()), i
    assert tr[-1].sum() > 10


def test_borrowed_plan_same_in_training_and_play(real, built):
    """PlanFeeder._borrow (training) and Policy handed the donor's plan at this start (play): the same places (d4_pick with
    the map's symmetry), entries and, over the recipient's counts, done flags (plan_done over its columns; done_from_counts)."""
    b = built["v2"]
    lib = I.PlanLibraryV7(I.PLANS_V7)
    m = b.data.meta[0]
    rows = lib.donors(m["map"], m["side"], m["general"], m["gid"])
    if not rows:
        pytest.skip(f"no donor of {m}")
    sp_me = b.data.zf["spawn"][0].numpy()
    moved = [i for i in rows if lib.a["spawn"][i][2] > 0 and I.d4_pick(lib.a["spawn"][i], sp_me, int(lib.a["g_map"][i])) != 0]
    pick = moved[0] if moved else rows[0]
    fe = I.PlanFeeder(b.data, 1, 1, np.random.default_rng(0), lib=lib, borrow_p=1.0)
    fe._borrow(0, 0, pick)
    pol = policy(b.path, {"gid": str(lib.a["gid"][pick]), "slot": int(lib.a["slot"][pick]), "rule": "net"}, real.gi["map"])
    pol.set_spawn(sp_me)
    assert torch.equal(pol.extra["zv_xy"], fe.zv["zv_xy"][:1]), "places"
    for k in I.V7_ROW_KEYS:
        if k != "zv_xy":
            assert torch.equal(pol.extra[k], fe.zv[k][:1].to(pol.extra[k].dtype)), k
    things = [tuple(int(v) for v in t) for t in real.pv["things"]]
    zb, n_done = pol.zv_base, 0
    for i in range(0, len(real.pv["mc"]), 5):
        mc = b.data.t["zv_mc"][i]
        tr = I.plan_done(fe.zv["zv_rank"][:1], fe.zv["zv_col"][:1], mc[None], fe.zv["zv_op"][:1] > 0)[0].numpy()
        cnt = dict(zip(things, real.pv["mc"][i].tolist()))
        play = I.done_from_counts(zb["zv_op"], zb["zv_idx"], zb["zv_rank"], lambda k: cnt.get(k, 0))
        assert np.array_equal(tr, play), i
        n_done = max(n_done, int(play.sum()))
    assert n_done > 0
    print(f"donor {lib.a['gid'][pick]}_{lib.a['slot'][pick]} (of {len(rows)}), d4 {pol.zv_g}, at most {n_done} entries done")


# ---------------------------------------------------------------- (e) the start, D4, first units
def test_spawn_play_is_training(real):
    obs = BV.obs_of_file(real.d, 0, real.off, real.lines.get(int(real.frame[0])))
    want = I.file_spawn(real.d)
    assert want[2] == 1.0
    assert np.array_equal(I.spawn_of(obs.entities), want)
    vobs, _ = I.view_observation(obs)
    assert np.array_equal(I.spawn_of(vobs.entities), want)      # own structures are always on the player's screen


def test_d4():
    rng = np.random.default_rng(0)
    p = rng.random((50, 2))
    for g in range(8):
        q = I.d4(g, p)
        assert np.allclose(np.sort(np.abs(q - 0.5), 1), np.sort(np.abs(p - 0.5), 1))         # a symmetry of the square
        inv = [h for h in range(8) if np.allclose(I.d4(h, q), p)]
        assert len(inv) == 1, g
    src = np.array([0.15, 0.35])         # off both diagonals and both midlines: its 8 images are > r apart
    for g in range(8):
        assert I.d4_pick(src, I.d4(g, src)) == g
        assert I.d4_pick(src, I.d4(g, src) + 0.03, g_map=g) == g
    assert I.d4_pick(src, src + 0.05, g_map=3) == 0                                          # one start: no map
    xy = np.array([[0.1, 0.2], [-1, -1], [0.7, 0.4]], np.float32)
    out = I.d4_plan(xy, np.array([True, False, True]), 3)
    assert np.array_equal(out[1], [-1, -1]) and np.allclose(out[[0, 2]], 1 - xy[[0, 2]])


def test_first_units():
    rng = np.random.default_rng(1)
    for _ in range(20):
        bo = np.stack([rng.integers(0, 3, I.N_BO), rng.integers(0, 50, I.N_BO)], 1)
        bo[rng.integers(5, I.N_BO):] = 0
        assert np.array_equal(I.first_units(torch.as_tensor(bo)[None])[0].numpy(), I.first_units_np(bo))


# ---------------------------------------------------------------- (f) done flags out of the plan's order (TOW edge)
def test_done_flags_out_of_order(tmp_path):
    """An upgrade made before the units ahead of it in the plan is done at once; the units' entries stay open (no stall at
    the first open entry); refused, cancelled and unsent orders count nothing."""
    p = save_model(tmp_path / "m.pt", cfg_of("v2", ["m"], []))
    z = I.zv_empty()
    z["zv_op"][:5], z["zv_idx"][:5], z["zv_rank"][:5] = [2, 2, 2, 3, 3], [206, 206, 213, 80, 29], [0, 1, 0, 0, 0]
    z["zv_has"][:5, 0] = True
    bo = np.zeros((I.N_BO, 2), np.int64)
    bo[:5] = [[1, 206], [1, 206], [1, 213], [2, 80], [2, 29]]
    plan = {"rule": "net", "bo": bo, "cum": np.zeros(NT + NU, np.uint8), "spawn": np.zeros(3, np.float32), "g_map": -1,
            **{k: z[k] for k in I.V7_ROW_KEYS}}
    pol = policy(p, plan)
    obs = NS(entities=np.zeros((0, S.ENTITY_FLOATS), np.float32))

    def done(*o, sent=True):
        if o:
            pol._v7_order(OT[o[0]], o[1], -1, obs, sent)
        pol._v7_screen(obs, 600)
        return pol.extra["zv_done"][0, :5].tolist()
    F, T_ = False, True
    assert done("queue_upgrade", 29) == [F, F, F, F, T_]
    pol.made.refused()
    assert done() == [F, F, F, F, F]
    assert done("queue_unit", 206) == [T_, F, F, F, F]
    assert done("queue_unit", 206) == [T_, T_, F, F, F]
    assert done("cancel_unit", 206) == [T_, F, F, F, F]
    assert done("cancel_unit", 213) == [T_, F, F, F, F] and pol.made.last is None      # nothing of it to cancel
    assert done("queue_unit", 213, sent=False) == [T_, F, F, F, F]                     # a guard made it a wait
    assert done("queue_upgrade", 80) == [T_, F, F, T_, F]
    assert float(pol.extra["zv_now"][0]) == 10.0


# ---------------------------------------------------------------- (g) Net.encode's inputs: play = training, per arm
@pytest.mark.parametrize("arm", ARMS)
def test_play_inputs_are_training(real, built, arm):
    b = built[arm]
    pol = policy(b.path, own_plan(real), real.gi["map"], real.me["id"], real.cash)
    got = run_play(pol, real)
    n = compare(got, b.data, arm)
    print(f"{arm}: {n} decisions compared on {keys_of(arm)}")


def test_takeover_inputs_are_training(real, built):
    """A bot handed the seat at a frame (v7_restore: the file's start and counts before it) gets training's inputs from there."""
    b = built["v2"]
    fr = real.frame
    first = np.nonzero(np.concatenate([[True], fr[1:] > fr[:-1]]))[0]
    for i0 in (int(first[len(first) // 3]), int(first[(2 * len(first)) // 3])):
        pol = policy(b.path, own_plan(real), real.gi["map"], real.me["id"], real.cash)
        info = pol.v7_restore(real.d, int(fr[i0]))
        assert info["d4"] == 0 and info["made"] > 0
        got = run_play(pol, real, i0, i0 + 120)
        compare(got, b.data, "v2", i0, i0 + 120)


# ---------------------------------------------------------------- the v7 arms read no prefix pointer
@pytest.mark.parametrize("arm", ARMS)
def test_v7_arms_read_no_prefix_pointer(real, built, arm):
    """Play's z_done is PlanState's prefix, training's arange < z_k; a net plan has no prefix (check_plan_rule), so a v7 net
    must not read it. Play sends no z_on_cum: the statistic is on with the plan, as training's kept statistic."""
    b = built[arm]
    ck = torch.load(b.path, map_location="cpu", weights_only=False)
    net = I.Net(**ck["cfg"]).eval()
    net.load_state_dict(ck["state"])
    rows = b.data.file_rows[0][::16][:48]
    tb = b.data.batch(rows)
    tb["z_on"] = torch.ones(len(rows))
    with torch.no_grad():
        c1 = net.encode(dict(tb))[0]
        c2 = net.encode(dict(tb, z_done=~tb["z_done"]))[0]
        c3 = net.encode(dict(tb, z_on_cum=torch.ones(len(rows))))[0]
        c4 = net.encode(dict(tb, z_on_cum=torch.zeros(len(rows))))[0]
    assert torch.equal(c1, c2)
    assert torch.equal(c1, c3)
    assert not torch.equal(c1, c4)          # the statistic is read
