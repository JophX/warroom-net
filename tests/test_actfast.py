"""actfast-1011 (bot/actfast.py, bot.rl_actor --int8 / --wait-select, bot/eval_games.WAIT_SELECT).

(a) Off by default: rl_actor's parser leaves --int8 and --wait-select off, eval_games.WAIT_SELECT is False, online.play reads no
    policy_post unless one is set.
(b) _wait_seats: returns as soon as a seat's socket has data (or closes), else after its 0.05 s timeout; a seat without a socket
    falls back to the 2 ms sleep.
(d) actfast.Header puts "int8": 1 into the segment header, body untouched.
(c) Int8 on the real model (ACTFAST_MODEL=<weights .pt>, skipped without): install puts a quantized copy into an online.Scored
    (its type-head hook and unit pointer on the copy; the float master untouched and clean of them); online.snapshot carries no
    net; a hot swap (load) quantizes the new weights; the int8 type distribution stays within a small KL of the float one on
    captured encoder inputs (ACTFAST_CAPTURE=<.pt from tools/actfast/prof_game.py>, optional).

    python tests/test_actfast.py
"""
from __future__ import annotations

import os
import socket
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_a_off_by_default():
    import argparse
    from bot import eval_games as EG
    assert EG.WAIT_SELECT is False
    src = open(os.path.join(ROOT, "bot", "rl_actor.py"), encoding="utf-8").read()
    assert '"--int8", action="store_true"' in src and '"--wait-select", action="store_true"' in src
    on = open(os.path.join(ROOT, "bot", "online.py"), encoding="utf-8").read()
    assert 'post = getattr(a, "policy_post", None)' in on
    ns = argparse.Namespace()
    assert getattr(ns, "policy_post", None) is None


class _Seat:
    def __init__(self, conn=None):
        self.conn, self.srv, self.closed = conn, None, False


def test_b_wait_seats():
    from bot import eval_games as EG
    a0, a1 = socket.socketpair()
    b0, b1 = socket.socketpair()
    try:
        seats = [_Seat(a0), _Seat(b0)]
        t0 = time.perf_counter()
        EG._wait_seats(seats, [True, True])
        dt = time.perf_counter() - t0
        assert 0.04 <= dt < 0.5, dt                     # nothing to read: the timeout
        b1.sendall(b"x")
        t0 = time.perf_counter()
        EG._wait_seats(seats, [True, True])
        assert time.perf_counter() - t0 < 0.02          # seat 1 has data: at once
        b0.recv(1)
        a1.close()
        t0 = time.perf_counter()
        EG._wait_seats(seats, [True, True])
        assert time.perf_counter() - t0 < 0.02          # seat 0 closed: readable at once
        t0 = time.perf_counter()
        EG._wait_seats([_Seat(None), _Seat(b0)], [True, True])
        assert time.perf_counter() - t0 < 0.03          # no socket: the 2 ms poll
        t0 = time.perf_counter()
        EG._wait_seats(seats, [False, True])            # a dropped seat is not waited on
        assert 0.04 <= time.perf_counter() - t0 < 0.5
    finally:
        for s in (a0, a1, b0, b1):
            try:
                s.close()
            except OSError:
                pass


def test_d_int8_header():
    from bot import actfast as AF
    from bot import segment as S
    got = []
    blob = S.encode({"ep": "e", "k": 0}, {"n": 1, "played": [0.5]})
    AF.Header(lambda h, b: got.append((h, b)))({"ep": "e", "k": 0}, blob)
    h, b = got[0]
    assert h["int8"] == 1 and S.header_of(b)["int8"] == 1
    h2, body = S.decode(b)
    assert body == {"n": 1, "played": [0.5]} and h2["int8"] == 1


def test_c_int8_on_the_real_model():
    model = os.environ.get("ACTFAST_MODEL", "")
    if not os.path.isfile(model):
        print("  (skipped: ACTFAST_MODEL=<weights .pt> not set)")
        return
    import pickle
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    from bot import actfast as AF
    from bot import online as O
    pol = O.Scored(model, device="cpu", seed=1, temperature=0.8, map_name="!1v1 cxn 3 oils")
    master = pol.net
    w0 = {k: v.clone() for k, v in master.state_dict().items()}
    q8 = AF.Int8()
    q8.install(pol)
    assert q8.master is master and pol.net is not master
    assert not any(isinstance(m, nn.Linear) and type(m) is nn.Linear for m in pol.net.modules() if m is not pol.net), "a float Linear left"
    assert any("quantized" in type(m).__module__ for m in pol.net.modules())
    assert all(torch.equal(w0[k], v) for k, v in master.state_dict().items()), "the master changed"
    assert not hasattr(master, "_wr_hook") and "_decode0" not in master.__dict__ and "unit_decode" not in master.__dict__
    assert hasattr(pol.net, "_wr_hook") and pol.net.__dict__.get("unit_decode") is not None
    snap = O.snapshot(pol)
    assert len(snap) < 5_000_000 and b"DynamicQuantized" not in snap, len(snap)
    pickle.loads(snap)
    caps = []
    cp = os.environ.get("ACTFAST_CAPTURE", "")
    if os.path.isfile(cp):
        caps = torch.load(cp, weights_only=False)[:40]
    st = None
    kls = []
    with torch.no_grad():
        for b in caps:
            pol.c = None
            c, *_ = pol.net.encode(b)
            c, _ = pol.net.remember(c, 1, 1, st)
            tq = pol.net.type_logits(c, b["omask"])[0]
            assert pol.c is not None, "the type-head hook is not on the int8 copy"
            cf, *_ = master.encode(b)
            cf, st = master.remember(cf, 1, 1, st)
            tf = master.type_logits(cf, b["omask"])[0]
            m = b["omask"][0]
            lf = torch.log_softmax(tf.masked_fill(~m, -1e4) / 0.8, -1)
            lq = torch.log_softmax(tq.masked_fill(~m, -1e4) / 0.8, -1)
            kls.append(float((lf.exp() * (lf - lq)).sum()))
    if kls:
        mean = sum(kls) / len(kls)
        assert mean < 0.02 and max(kls) < 0.2, (mean, max(kls))
        print(f"  type-head KL(f32 || int8) on {len(kls)} captured decisions: mean {mean:.5f}, max {max(kls):.5f}")
    # a hot swap: the new weights go into the master and are quantized again
    new = {k: (v * 1.01 if v.is_floating_point() else v) for k, v in w0.items()}
    old_q = pol.net
    q8.load(pol, new)
    assert pol.net is not old_q and q8.quantized == 2
    assert torch.allclose(master.state_dict()["type_head.0.weight"], new["type_head.0.weight"])
    assert hasattr(pol.net, "_wr_hook") and not hasattr(master, "_wr_hook")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
