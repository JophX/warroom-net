"""(12 Nov 2026, memory-1011) The record of what the player has seen (bot/seen_mem.py) and its input layer (imitate.Net seen, the
surgery). The same file is in the actor tree (WarRoom_memory, branch memory-1011) and the learner tree (WarRoom_memory_learner, branch
memory-1011-learner).

numpy only (the PC):
  R1 counts and max: the most of a type seen AT ONCE, per slot; other units / other structures by the row's structure flag
  R2 timers: first and last seen; a ghost structure's last sighting is t - ghost_age; the vector's timers and their cap
  R3 no fog leak: own, allied, neutral rows and ghost rows of MOBILE things (the engine's own unit memory) never count
  R4 reset per game: a new Record is empty (zeros but the flag); the vector layout and width
  R5 rebuild: Record.rebuild over the observations == the live record; from_file (an extracted seat file) up to F0; merge; idempotent
  R6 fit_encs: zeros where a tape has none, dropped for a net without the layer, a wrong width refused; pad_opt_state ids
  R7 the vocabulary is the priv vector's (bot/adjudicate_model.json) while they agree
torch (hosta; skipped without torch):
  T1 surgery: a net with the record layer (zero last layer) gives bit-identical encode() outputs and type logits, with and without a record
     in the batch, and the first layer is drawn from its own generator (the global RNG unchanged)
  T2 loading: an old state into a seen net (the layer at its start), a seen state into a net after add_seen; Net(**cfg) without "seen"
  T3 the optimizer: an AdamW state saved before the surgery loads with pad_opt_state, old moments kept, new parameters fresh
  T4 int8 (bot/actfast.quantize): the quantized seen net's encode equals the quantized old net's
  T5 gradient: the record layer gets a non-zero gradient at the switch (its last layer), the policy outputs unchanged

    python -m pytest tests/test_seen_mem.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from bot import seen_mem as SM  # noqa: E402

F = 48
CHINOOK, RANGER, FIREBASE, PCANNON = 256, 221, 213, 238


def row(tmpl, rel=2, struct=0, ghost=0, ghost_age=0.0):
    r = np.zeros(F, np.float32)
    r[0], r[1], r[10], r[11], r[19] = tmpl, rel, ghost, ghost_age, struct
    return r


def ents(*rows):
    return np.stack(rows) if rows else np.zeros((0, F), np.float32)


def slot(t):
    return (list(SM.UNITS) + list(SM.STRUCTS)).index(t)


def test_r1_counts_and_max():
    r = SM.Record()
    r.update(ents(row(CHINOOK), row(CHINOOK), row(RANGER), row(FIREBASE, struct=1)), 60 * 60)
    r.update(ents(row(CHINOOK)), 61 * 60)                                  # fewer now: the max stays
    r.update(ents(row(CHINOOK), row(CHINOOK), row(CHINOOK)), 62 * 60)      # more: the max grows
    assert r.max[slot(CHINOOK)] == 3 and r.max[slot(RANGER)] == 1 and r.max[slot(FIREBASE)] == 1
    r.update(ents(row(9999), row(-1), row(5, struct=1)), 63 * 60)          # outside the vocabulary (and unknown): the two "other" slots
    assert r.max[SM.OTHER_UNIT] == 2 and r.max[SM.OTHER_STRUCT] == 1
    assert r.max_units == 3 and r.max_structs == 1                        # the most enemy units / structures AT ONCE


def test_r1_totals_at_once():
    r = SM.Record()
    r.update(ents(row(CHINOOK), row(RANGER), row(RANGER)), 600)
    r.update(ents(row(CHINOOK)), 660)
    assert r.max_units == 3 and r.max_structs == 0


def test_r2_timers():
    r = SM.Record()
    r.update(ents(row(CHINOOK)), 120 * 60)                               # seen at 2:00
    r.update(ents(), 200 * 60)                                            # gone
    r.update(ents(row(FIREBASE, struct=1, ghost=1, ghost_age=30.0)), 300 * 60)   # a remembered Fire Base, seen 30 s ago
    assert r.first[slot(CHINOOK)] == 120 and r.last[slot(CHINOOK)] == 120
    assert r.first[slot(FIREBASE)] == 270 and r.last[slot(FIREBASE)] == 270
    v = r.vector(420 * 60)                                               # at 7:00
    k = slot(CHINOOK)
    assert v[3 * k] == pytest.approx(np.log1p(1)) and v[3 * k + 1] == pytest.approx(300 / 300) and v[3 * k + 2] == pytest.approx(300 / 300)
    kf = slot(FIREBASE)
    assert v[3 * kf + 1] == pytest.approx(150 / 300) and v[3 * kf + 2] == pytest.approx(150 / 300)
    assert v[-1] == 1.0
    v2 = r.vector(3000 * 60)                                             # the cap: 15 minutes = 3.0
    assert v2[3 * k + 1] == pytest.approx(3.0) and v2[3 * k + 2] == pytest.approx(3.0)
    r.update(ents(row(CHINOOK)), 430 * 60)                               # seen again: last = now, first unchanged
    v3 = r.vector(430 * 60)
    assert v3[3 * k + 2] == 0.0 and v3[3 * k + 1] == pytest.approx(310 / 300)
    r.update(ents(row(PCANNON, struct=1, ghost=1, ghost_age=1e6)), 440 * 60)     # a nonsense age: clipped to the game's start
    assert r.first[slot(PCANNON)] == 0.0


def test_r3_no_fog_leak():
    r = SM.Record()
    r.update(ents(row(CHINOOK, rel=0), row(CHINOOK, rel=1), row(CHINOOK, rel=3), row(FIREBASE, rel=0, struct=1)), 600)
    assert r.max.sum() == 0 and r.max_units == 0 and r.max_structs == 0
    r.update(ents(row(CHINOOK, ghost=1, ghost_age=5.0), row(RANGER, ghost=1, ghost_age=1.0)), 1200)   # the engine's unit memory: not on screen
    assert r.max.sum() == 0 and np.isinf(r.first).all()
    r.update(ents(row(FIREBASE, struct=1, ghost=1, ghost_age=2.0)), 1800)  # a structure's ghost IS on screen
    assert r.max[slot(FIREBASE)] == 1
    # the same rule as imitate.view_keep (the row is shown unless it is a ghost and not a structure)
    e = ents(row(CHINOOK), row(CHINOOK, ghost=1), row(FIREBASE, struct=1, ghost=1), row(CHINOOK, rel=0))
    assert SM.on_screen_enemy(e).tolist() == [True, False, True, False]


def test_r4_new_game_and_layout():
    r = SM.Record()
    v = r.vector(5000)
    assert v.shape == (SM.WIDTH,) == (117,) and v.dtype == np.float32
    assert (v[:-1] == 0).all() and v[-1] == 1.0
    r.update(ents(row(CHINOOK)), 600)
    assert SM.Record().vector(600)[:-1].sum() == 0                       # a fresh record (the next game's Policy) knows nothing
    assert SM.NT == 38 and len(set(SM.UNITS + SM.STRUCTS)) == 36


def _game(rng, n=60):
    """A random game's observations: (frames, entity arrays) with enemy units coming and going and structures as ghosts."""
    fr, es = [], []
    pool = list(SM.UNITS[:10]) + [9999]
    for i in range(n):
        rows = [row(int(rng.choice(pool))) for _ in range(rng.integers(0, 6))]
        rows += [row(int(rng.choice(SM.STRUCTS)), struct=1, ghost=int(rng.integers(0, 2)), ghost_age=float(rng.integers(0, 60)))
                 for _ in range(rng.integers(0, 3))]
        rows += [row(CHINOOK, rel=0), row(RANGER, ghost=1, ghost_age=3.0)]       # never counted
        fr.append(600 + 120 * i)
        es.append(ents(*rows))
    return fr, es


def test_r5_rebuild_merge_idempotent():
    rng = np.random.default_rng(7)
    fr, es = _game(rng)
    live = SM.Record()
    for f, e in zip(fr, es):
        live.update(e, f)
    again = SM.Record.rebuild(fr, es)
    np.testing.assert_array_equal(live.vector(fr[-1]), again.vector(fr[-1]))
    twice = SM.Record()
    for f, e in zip(fr, es):
        twice.update(e, f)
        twice.update(e, f)                                               # the same observation twice changes nothing
    np.testing.assert_array_equal(live.vector(fr[-1]), twice.vector(fr[-1]))
    # a take-over: the file's record before F0 merged with the burn-in's (the observations from F0 on) == the whole game's
    k = len(fr) // 2
    d = {"frame": np.asarray(fr), "ent_n": np.asarray([len(e) for e in es]), "ent": np.concatenate(es)}
    head = SM.Record.from_file(d, fr[k])
    np.testing.assert_array_equal(head.vector(fr[k - 1]), SM.Record.rebuild(fr[:k], es[:k]).vector(fr[k - 1]))
    burn = SM.Record.rebuild(fr[k:], es[k:])
    np.testing.assert_array_equal(burn.merge(head).vector(fr[-1]), live.vector(fr[-1]))
    np.testing.assert_array_equal(SM.Record.from_file(d).vector(fr[-1]), live.vector(fr[-1]))
    import pickle                                                         # online.snapshot pickles the Policy's record
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(live)).vector(fr[-1]), live.vector(fr[-1]))


def test_r6_fit_encs_and_opt_pad():
    W = SM.WIDTH
    decs = [{"enc": {"ent": np.zeros((2, F), np.float32), "seen": np.ones(W, np.float32)}}, {"enc": {"ent": np.zeros((2, F), np.float32)}}]
    assert SM.fit_encs(decs, None) == 1 and decs[1]["enc"]["seen"].shape == (W,) and decs[1]["enc"]["seen"].sum() == 0
    assert SM.fit_encs(decs, W) == 0
    SM.fit_encs(decs, 0)
    assert all("seen" not in d["enc"] for d in decs)
    assert SM.fit_encs(decs, None) == 0 and all("seen" not in d["enc"] for d in decs)      # no tape has one: nothing added
    with pytest.raises(ValueError):
        SM.fit_encs([{"enc": {"seen": np.ones(5, np.float32)}}], W)
    sd = {"state": {0: "a", 3: "b"}, "param_groups": [{"params": [0, 1, 2], "lr": 1}, {"params": [3, 4], "lr": 2}]}
    out = SM.pad_opt_state(sd, 0, 4)
    assert out["param_groups"][0]["params"] == [0, 1, 2, 5, 6, 7, 8] and out["param_groups"][1]["params"] == [3, 4]
    assert sd["param_groups"][0]["params"] == [0, 1, 2]                    # the original untouched
    assert SM.strip_seen({"a": 1, "seen": 117}) == {"a": 1}


def test_r7_vocabulary_is_the_priv_vectors():
    p = os.path.join(ROOT, "bot", "adjudicate_model.json")
    if not os.path.isfile(p):
        pytest.skip("no bot/adjudicate_model.json")
    v = json.load(open(p, encoding="utf-8"))["vocab"]
    assert tuple(int(x) for x in v["unit"]) == SM.UNITS and tuple(int(x) for x in v["struct"]) == SM.STRUCTS, \
        "the predictor's vocabulary moved: the record's layout is FIXED (a trained net reads it); keep seen_mem.UNITS/STRUCTS"


# ------------------------------------------------------------------------------------------------------------------------- torch
def _torch():
    return pytest.importorskip("torch")


def _small_net(seed=0):
    torch = _torch()
    from bot.imitate import Net
    torch.manual_seed(seed)
    return Net(n_tmpl=300, n_upg=10, d=32, layers=1, heads=2, memory=True).eval()


def _batch(seed=0, n=7, with_seen=True):
    torch = _torch()
    from bot import obs_spec as S
    from bot.imitate import MAP_GRID, T
    g = torch.Generator().manual_seed(seed)
    ent = torch.rand(2, n, S.ENTITY_FLOATS, generator=g)
    ent[..., 0] = torch.randint(0, 299, (2, n), generator=g).float()
    ent[..., 1] = torch.randint(0, 4, (2, n), generator=g).float()
    ent[..., 14] = torch.randint(0, 255, (2, n), generator=g).float()
    b = {"ent": ent, "valid": torch.ones(2, n, dtype=torch.bool), "umask": torch.zeros(2, n, dtype=torch.bool),
         "planes": torch.randint(0, 255, (2, S.PLANES, MAP_GRID, MAP_GRID), generator=g, dtype=torch.uint8),
         "scalars": torch.rand(2, S.SCALARS, generator=g), "prev": torch.full((2,), T), "gap": torch.rand(2, generator=g),
         "won": torch.ones(2, dtype=torch.int64)}
    if with_seen:
        b["seen"] = torch.rand(2, SM.WIDTH, generator=g)
        b["seen"][:, -1] = 1.0
    return b


def test_t1_surgery_is_bit_identical():
    torch = _torch()
    old = _small_net()
    new = _small_net()
    st0 = torch.get_rng_state()
    assert new.add_seen(SM.WIDTH) is True and new.add_seen(SM.WIDTH) is False
    assert torch.equal(torch.get_rng_state(), st0), "the surgery drew from the global RNG"
    assert float(new.seen_in[2].weight.abs().sum()) == 0.0 and float(new.seen_in[0].weight.abs().sum()) > 0
    with torch.no_grad():
        for ws in (True, False):
            b = _batch(with_seen=ws)
            c0, e0, m0, xy0 = old.encode(b)
            c1, e1, m1, xy1 = new.encode(b)
            assert torch.equal(c0, c1) and torch.equal(e0, e1) and torch.equal(m0, m1)
            assert torch.equal(old.type_logits(c0), new.type_logits(c1))
            r0, _ = old.remember(c0, 2, 1, None)
            r1, _ = new.remember(c1, 2, 1, None)
            assert torch.equal(r0, r1)
    other = _small_net()
    other.add_seen(SM.WIDTH)
    assert torch.equal(other.seen_in[0].weight, new.seen_in[0].weight)    # its own seeded generator: the same first layer every time
    with pytest.raises(ValueError):
        _small_net().add_seen(5)


def test_t2_loading():
    torch = _torch()
    from bot.imitate import Net
    old = _small_net(1)
    seen = Net(n_tmpl=300, n_upg=10, d=32, layers=1, heads=2, memory=True, seen=SM.WIDTH).eval()
    with torch.no_grad():
        seen.seen_in[2].weight.fill_(0.5)                                 # trained record weights ...
    seen.load_state_dict(old.state_dict())                                # ... an old state: every other weight, the layer at its start
    assert float(seen.seen_in[2].weight.abs().sum()) == 0.0
    with torch.no_grad():
        b = _batch(3)
        assert torch.equal(old.encode(b)[0], seen.encode(b)[0])
    bad = dict(old.state_dict())
    bad.pop("type_head.0.weight")
    with pytest.raises(RuntimeError):
        seen.load_state_dict(bad)                                         # any other missing key still fails
    fresh = _small_net(2)
    fresh.add_seen(SM.WIDTH)
    fresh.load_state_dict(seen.state_dict())                              # the actor's hot swap after its surgery: strict, all keys
    plain = _small_net(2)
    with pytest.raises(RuntimeError):
        plain.load_state_dict(seen.state_dict())                          # without the surgery: unexpected keys (rl_actor.Swapper adds it first)


def test_t3_optimizer_state_after_surgery():
    torch = _torch()
    net = _small_net(4)
    opt = torch.optim.AdamW([{"params": list(net.parameters()), "lr": 1e-3}], weight_decay=0.0)
    out = net.encode(_batch(4, with_seen=False))[0].sum()
    out.backward()
    opt.step()
    sd = opt.state_dict()
    n_old = len(list(net.parameters()))
    net.add_seen(SM.WIDTH)
    new_ps = list(net.parameters())
    assert len(new_ps) == n_old + 4 and all(p is q for p, q in zip(new_ps[-4:], net.seen_in.parameters()))
    opt2 = torch.optim.AdamW([{"params": new_ps, "lr": 1e-3}], weight_decay=0.0)
    opt2.load_state_dict(SM.pad_opt_state(sd, 0, 4))
    had = [p for p in new_ps[:n_old] if p in opt.state and opt.state[p]]
    assert len(had) > 10
    for p in had:                                                          # every old moment kept, on its own parameter
        assert torch.equal(opt2.state[p]["exp_avg"], opt.state[p]["exp_avg"])
    for p in new_ps[n_old:]:
        assert p not in opt2.state or not opt2.state[p]


def test_t4_int8_unchanged():
    torch = _torch()
    try:
        from bot import actfast as AF
    except ImportError:
        pytest.skip("no bot/actfast.py in this tree")
    AF.fastpath_off()
    old = _small_net(5)
    new = _small_net(5)
    new.add_seen(SM.WIDTH)
    qo, qn = AF.quantize(old), AF.quantize(new)
    with torch.no_grad():
        b = _batch(5)
        assert torch.equal(qo.encode(b)[0], qn.encode(b)[0])


def test_t5_gradient_reaches_the_layer():
    torch = _torch()
    net = _small_net(6)
    net.add_seen(SM.WIDTH)
    c = net.encode(_batch(6))[0]
    c.pow(2).sum().backward()
    assert float(net.seen_in[2].weight.grad.abs().sum()) > 0              # the last layer learns at once
    assert float(net.seen_in[0].weight.grad.abs().sum()) == 0             # the first only once the last has moved
    b = _batch(6)
    b["seen"][:, -1] = 0.0                                                 # flag 0 (a tape without the record): no gradient at all
    net.zero_grad()
    net.encode(b)[0].pow(2).sum().backward()
    assert float(net.seen_in[2].weight.grad.abs().sum()) == 0


def test_t6_actor_hot_swap_surgery(tmp_path):
    """(actor tree) rl_actor.Swapper: new weights with the record layer go into a net built without it (the surgery, then a strict load);
    the game's Policy keeps no record (seen_rec None), so the layer stays shut; weights without the layer go back into a seen net."""
    torch = _torch()
    RA = pytest.importorskip("bot.rl_actor")
    if not hasattr(RA.Swapper, "surgery"):
        pytest.skip("this tree's Swapper has no surgery (the learner tree)")
    from bot.imitate import Net
    from bot.impala import content_md5
    old = _small_net(7)
    new = _small_net(7)
    new.add_seen(SM.WIDTH)
    with torch.no_grad():
        new.seen_in[2].weight.fill_(0.01)
    cfg = dict(n_tmpl=300, n_upg=10, d=32, layers=1, heads=2, memory=True)
    run = str(tmp_path)

    def publish(net, c):
        st = {k: v.clone() for k, v in net.state_dict().items()}
        md5 = content_md5(st, {})
        p = os.path.join(run, f"{md5}.pt")
        torch.save({"cfg": c, "state": st, "value": {}}, p)
        json.dump({"v": 5, "md5": md5, "path": p}, open(os.path.join(run, "LATEST.json"), "w"))
        return md5

    class Pol:
        pass
    pol = Pol()
    pol.net, pol.seen_rec = _small_net(7), None                            # the actor's own net (built without the layer)
    sw = RA.Swapper(run, 1, "start")
    m1 = publish(new, dict(cfg, seen=SM.WIDTH))
    assert sw(pol) == (5, m1) and sw.errors == 0 and pol.net.seen == SM.WIDTH and sw.surgeries == 1
    assert torch.equal(pol.net.seen_in[2].weight, new.seen_in[2].weight) and pol.seen_rec is None
    m2 = publish(old, cfg)                                                # LATEST back to weights without the layer
    assert sw(pol) == (5, m2) and sw.errors == 0 and float(pol.net.seen_in[2].weight.abs().sum()) == 0.0
