"""Tests of <run>/control.json and the guardrails (DESIGN_NOTES, 1 Nov B1 re-decision, D4 and D5), and of D1's critic_games logging:
    python -m bot.test_control          (from the directory above bot/; no GPU, no game; a few seconds)
The last test runs bot.online.train() itself for a handful of iterations with a fake learner and fake games."""
import json
import math
import os
import shutil
import tempfile
import types

import numpy as np
import torch

from bot import control as C
from bot import online as O


def tmp():
    return tempfile.mkdtemp(prefix="test_control_")


def raises_exit(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected SystemExit")


def put(run, obj):
    with open(C.path(run), "w", encoding="utf-8") as f:
        json.dump(obj, f)


# ---------------------------------------------------------------- D4

def test_file():
    run = tmp()
    assert C.read(run) is None                                   # optional: absent -> None (the flags apply)
    put(run, {"adv_critic": "p", "upgo": 1})
    assert C.read(run) == {"adv_critic": "p", "upgo": 1.0}
    put(run, {"upgo": 0})
    assert C.read(run) == {"upgo": 0.0}
    for bad in ({"adv_critic": "p", "upgoo": 1}, {"adv_critic": "x"}, {"adv_critic": 1}, {"adv_critic": None}, {"upgo": -0.1}, {"upgo": "1"},
                {"upgo": True}, {"upgo": float("inf")}, {"upgo": None}, [], "p", 3):
        put(run, bad)
        msg = raises_exit(C.read, run)
        assert "control.json" in msg, (bad, msg)
    with open(C.path(run), "w") as f:
        f.write("{not json")
    raises_exit(C.read, run)
    raises_exit(C.write, run, {"nope": 1})                       # write validates too
    C.write(run, {"adv_critic": "l", "upgo": 0.5})
    assert C.read(run) == {"adv_critic": "l", "upgo": 0.5} and not os.path.exists(C.path(run) + ".tmp")
    # the flags' own rules apply to the file's values
    raises_exit(C.check_args, {"adv_critic": "l", "upgo": 0.0}, 0, True)       # needs --priv-critic 1
    raises_exit(C.check_args, {"adv_critic": "f", "upgo": 1.0}, 0, False)      # needs --gpu-learner
    C.check_args({"adv_critic": "p", "upgo": 1.0}, 1, True)
    shutil.rmtree(run)


def fake_args(adv="f", upgo=0.0):
    return types.SimpleNamespace(adv_critic=adv, upgo=upgo)


def test_boundary():
    run = tmp()
    a = fake_args("f", 0.0)
    c = C.Control(a, run, [])
    r = c.boundary(5, a, 1, True)                                # no file: the flags
    assert r["source"] == "flags" and r["start"] and not r["changed"] and r["applied"] == {"adv_critic": "f", "upgo": 0.0}
    put(run, {"adv_critic": "p", "upgo": 0})                     # a change
    r = c.boundary(6, a, 1, True)
    assert r["changed"] and r["prev"] == {"adv_critic": "f", "upgo": 0.0} and (a.adv_critic, a.upgo) == ("p", 0.0) and not r["revert"] and r["warn"] is None
    r = c.boundary(7, a, 1, True)                                # unchanged
    assert not r["changed"] and r["source"] == "file"
    put(run, {"adv_critic": "p", "upgo": 1.0})                   # 4 iterations after the previous change: applied, with a warning
    r = c.boundary(10, a, 1, True)
    assert r["changed"] and a.upgo == 1.0 and "D5" in r["warn"], r
    put(run, {"adv_critic": "bogus"})
    raises_exit(c.boundary, 11, a, 1, True)                      # an unknown value stops the run at the boundary
    os.remove(C.path(run))                                       # the file removed: the CLI flags apply again
    r = c.boundary(30, a, 1, True)
    assert r["source"] == "flags" and r["changed"] and (a.adv_critic, a.upgo) == ("f", 0.0) and r["warn"] is None
    put(run, {"adv_critic": "l"})                                # a key left out takes the flag's value
    c.boundary(31, a, 1, True)
    assert (a.adv_critic, a.upgo) == ("l", 0.0)
    put(run, {"adv_critic": "l"})
    raises_exit(c.boundary, 32, a, 0, True)                      # adv_critic l without --priv-critic 1: the flags' own rule
    shutil.rmtree(run)


# ---------------------------------------------------------------- D5

def wbl(i, w, g):      # win_by_level of one iteration at one level
    return {"medium+oil": [w, g - w, 0, g]}


def test_ztest():
    # 0.5 v 0.6 at 200 v 200: pooled .55, se = sqrt(.55*.45*(2/200)) = 0.049749; z = -0.1 / se
    z = C.ztest(100, 200, 120, 200)
    assert abs(z - (-0.1 / math.sqrt(0.55 * 0.45 * 0.01))) < 1e-12 and abs(z + 2.0101) < 1e-3
    assert C.ztest(0, 10, 0, 10) is None and C.ztest(10, 10, 10, 10) is None and C.ztest(1, 0, 1, 5) is None
    # the threshold at 220 games a side (50% base): 85 wins (-11.4 pp) trips, 90 wins (-9.1 pp) does not
    assert C.Z_TRIP == -2.33 and C.ztest(85, 220, 110, 220) < C.Z_TRIP < C.ztest(90, 220, 110, 220)
    # one-sided: a rise never trips
    assert C.ztest(150, 220, 110, 220) > 0


def hist_rec(it, kl, w=None, g=22, level="medium+oil"):
    return {"iter": it, "kl_to_imitation": kl, "win_by_level": {} if w is None else {level: [w, g - w, 0, g]}}


def test_guard_a():
    base = [hist_rec(i, 0.025) for i in range(10)]
    chg = 10
    ok = base + [hist_rec(10, 0.04), hist_rec(11, 0.04), hist_rec(12, 0.04)]
    g = C.guard_a(ok, chg)
    assert not g["trip"] and g["n_last"] == 3 and abs(g["base_median"] - 0.025) < 1e-12
    bad = base + [hist_rec(10, 0.06), hist_rec(11, 0.06), hist_rec(12, 0.06)]
    assert C.guard_a(bad, chg)["trip"]                                      # 0.06 > 2 x 0.025
    edge = base + [hist_rec(10, 0.049), hist_rec(11, 0.049), hist_rec(12, 0.049)]
    assert not C.guard_a(edge, chg)["trip"]                                 # just under 2x does not trip
    # only the last 3, and none from before the change
    mixed = base + [hist_rec(10, 0.5), hist_rec(11, 0.02), hist_rec(12, 0.02), hist_rec(13, 0.02)]
    assert not C.guard_a(mixed, chg)["trip"] and C.guard_a(mixed, chg)["n_last"] == 3
    one = base + [hist_rec(10, 0.2)]
    assert C.guard_a(one, chg)["trip"] and C.guard_a(one, chg)["n_last"] == 1      # one iteration since the change: that one
    # the baseline is the median of the 10 before, however many there are
    long = [hist_rec(i, 0.9) for i in range(5)] + base + [hist_rec(10, 0.06)]
    assert abs(C.guard_a(long, chg + 5)["base_median"] - 0.025) < 1e-12
    assert not C.guard_a([hist_rec(10, 0.06)], 10)["trip"]                  # nothing before the change: no baseline, no trip
    assert not C.guard_a(base + [hist_rec(10, None)], 10)["trip"]


def test_guard_b():
    # 10 iterations at 11/22 wins, then 10 at 3/22: z far below -2.33
    before = [hist_rec(i, 0.02, 11) for i in range(10)]
    after_bad = [hist_rec(10 + i, 0.02, 3) for i in range(10)]
    g = C.guard_b(before + after_bad, 10, 0)
    assert g["trip"] and g["levels"]["medium+oil"]["z"] < C.Z_TRIP and g["levels"]["medium+oil"]["last"] == [30, 220]
    after_ok = [hist_rec(10 + i, 0.02, 10) for i in range(10)]
    assert not C.guard_b(before + after_ok, 10, 0)["trip"]
    after_up = [hist_rec(10 + i, 0.02, 20) for i in range(10)]
    assert not C.guard_b(before + after_up, 10, 0)["trip"]
    # the z-test numbers: 220 a side, 110 v 88 wins -> exactly the formula
    ba = [hist_rec(i, 0.02, 11) for i in range(10)] + [hist_rec(10 + i, 0.02, 8.8 if False else 9) for i in range(10)]
    z = C.guard_b(ba, 10, 0)["levels"]["medium+oil"]["z"]
    assert abs(z - C.ztest(90, 220, 110, 220)) < 1e-12
    # since the restart, if fewer than 10 before the change
    pre_restart = [hist_rec(i, 0.02, 20) for i in range(10)]               # before the restart: not counted
    since = [hist_rec(10 + i, 0.02, 11) for i in range(3)]
    after = [hist_rec(13 + i, 0.02, 11) for i in range(5)]
    g = C.guard_b(pre_restart + since + after, 13, 10)
    assert g["iters_before"] == 3 and not g["trip"], g
    g = C.guard_b(pre_restart + since + after, 13, 0)                       # without the restart cut the old 20/22 games would count
    assert g["iters_before"] == 10 and g["trip"]
    # the last window never reaches back before the change
    g = C.guard_b(before + after_bad[:2], 10, 0)
    assert g["iters_last"] == 2
    # a level with no games in a window is not compared
    assert C.guard_b(before + [hist_rec(10, 0.02, 0, level="hard+nocheat+oil")], 10, 0)["levels"] == {}


def test_revert():
    run = tmp()
    a = fake_args("p", 0.0)
    hist = [hist_rec(i, 0.025, 11) for i in range(10)]
    c = C.Control(a, run, hist)
    c.boundary(10, a, 1, True)                                   # the restart: a baseline, not a change
    g = c.after_iteration(hist + [hist_rec(10, 0.9, 0)])
    assert g["change"] is None and g["tripped"] == [] and "trip" not in g
    put(run, {"adv_critic": "p", "upgo": 1.0})
    r = c.boundary(11, a, 1, True)
    assert r["changed"] and a.upgo == 1.0
    ok = c.after_iteration(hist + [hist_rec(10, 0.025, 11), hist_rec(11, 0.026, 11)])
    assert ok["tripped"] == [] and C.read(run)["upgo"] == 1.0
    # (a) trips: the previous values are written back to control.json and logged
    g = c.after_iteration(hist + [hist_rec(10, 0.025, 11), hist_rec(11, 0.2, 11)])
    assert g["tripped"] == ["a"] and g["trip"]["reverted_to"] == {"adv_critic": "p", "upgo": 0.0}
    assert C.read(run) == {"adv_critic": "p", "upgo": 0.0}
    assert os.path.exists(os.path.join(run, "guard_trips.jsonl"))
    r = c.boundary(12, a, 1, True)                               # the revert is applied (and is a change, so it gets the selftest) ...
    assert r["changed"] and r["revert"] and a.upgo == 0.0 and r["warn"] is None
    g = c.after_iteration(hist + [hist_rec(11, 0.2, 11), hist_rec(12, 0.9, 0)])      # ... and a guardrail does not revert a revert
    assert "trip" not in g and C.read(run) == {"adv_critic": "p", "upgo": 0.0}
    # (b) alone
    run2 = tmp()
    a2 = fake_args("f", 0.0)
    c2 = C.Control(a2, run2, [])
    h2 = [hist_rec(i, 0.02, 11) for i in range(10)]
    c2.boundary(0, a2, 1, True)
    put(run2, {"adv_critic": "l"})
    c2.boundary(10, a2, 1, True)
    g = c2.after_iteration(h2 + [hist_rec(10 + i, 0.02, 2) for i in range(4)])
    assert g["tripped"] == ["b"] and C.read(run2) == {"adv_critic": "f", "upgo": 0.0}
    # (c) the selftest: this iteration's change is reverted, a later one is not
    run3 = tmp()
    a3 = fake_args("f", 0.0)
    c3 = C.Control(a3, run3, [])
    c3.boundary(0, a3, 1, True)
    put(run3, {"upgo": 1.0})
    c3.boundary(5, a3, 1, True)
    t = c3.revert_selftest(5, a3, "selftest K2: boom")
    assert t["rule"] == "c" and C.read(run3) == {"adv_critic": "f", "upgo": 0.0} and (a3.adv_critic, a3.upgo) == ("f", 0.0)
    raises_exit(c3.revert_selftest, 6, a3, "selftest K2: not after a change")          # no change this iteration: stays a SystemExit
    for d in (run, run2, run3):
        shutil.rmtree(d)


def test_restart_carries_the_change():
    run = tmp()
    a = fake_args("p", 1.0)
    hist = [{"iter": 4, "kl_to_imitation": 0.02, "win_by_level": {}, "control": {"changed": True, "prev": {"adv_critic": "p", "upgo": 0.0},
                                                                                "applied": {"adv_critic": "p", "upgo": 1.0}, "revert": False}, "guard": {"trip": None}}]
    c = C.Control(a, run, hist)
    c.boundary(5, a, 1, True)
    assert c.chg is not None and c.chg["iter"] == 4                # the same values still apply: the guardrails keep watching that change
    a2 = fake_args("p", 0.0)
    c2 = C.Control(a2, run, hist)
    c2.boundary(5, a2, 1, True)
    assert c2.chg is None                                          # the values differ: it is not that change any more
    shutil.rmtree(run)


# ---------------------------------------------------------------- D1: critic_games v300 / x300

def scored(n=40, step=20.0, last=None, samples=True, priv=True, cut=False):
    f = (np.arange(n) * step * 60).astype(np.float64)
    s = {"f": f, "reward": np.concatenate([np.zeros(n - 1), [1.0]]).astype(np.float32), "v": np.linspace(0, 1, n), "played": np.zeros(n), "lref": np.zeros(n), "cut": cut}
    if priv:
        s.update(v_l=np.linspace(0, 2, n), v_p=np.linspace(0, 3, n), priv_ok=True,
                 priv_p=np.tile(np.arange(22, dtype=np.float32), (n, 1)) + np.arange(n)[:, None].astype(np.float32))
    return s


def test_v300_x300():
    a = O.build_parser().parse_args(["train", "--run", "x", "--map", "m", "--map-name", "n", "--model", "m.pt", "--time-discount", "1", "--decision-s", "20"])
    meta = lambda ls=1500.0, smp=True: {"game": 1, "level": "medium+oil", "ai": {}, "won": True, "plan_name": "p", "length_s": ls,
                                         "samples": {"bot": [[0, 1, 1, 1, 1]], "foe": [[0, 1, 1, 1, 1]]} if smp else {"bot": [], "foe": []}}
    s = scored()
    log = O.critic_games({0: s}, [meta()], a)[0]
    # decisions every 20 s: tau <= 300 -> index 15 (tau = 300 exactly)
    assert log["v300"] == {"f": float(s["v"][15]), "l": float(s["v_l"][15]), "p": float(s["v_p"][15])}
    assert log["x300"] == [float(x) for x in s["priv_p"][15, 8:22]] and len(log["x300"]) == 14 and log["x300"][0] == 8 + 15
    s2 = scored(step=19.0)                                           # 19 s steps: the last decision at or before 300 s is index 15 (285 s)
    assert O.critic_games({0: s2}, [meta()], a)[0]["v300"]["f"] == float(s2["v"][15])
    for bad_meta, bad_s in ((meta(ls=299.0), s), (meta(smp=False), s), (meta(), scored(priv=False)), (meta(), scored(cut=True))):
        r = O.critic_games({0: bad_s}, [bad_meta], a)[0]
        assert r["v300"] is None and r["x300"] is None, r
    assert O.critic_games({0: s}, [meta(ls=None)], a)[0]["v300"] is not None       # a game whose length is unknown but has decisions up to 300 s
    late = scored(); late["f"] = late["f"] + 400 * 60.0                              # no decision at or before 300 s
    assert O.critic_games({0: late}, [meta()], a)[0]["x300"] is None
    json.dumps(log)                                                                  # it goes into log.jsonl


# ---------------------------------------------------------------- D4/D5 in train(): fake learner, fake games

class FakeLearner:
    selftest_fail_on = None          # iteration at whose first update the selftest fails

    def __init__(self, a, ck):
        self._selftested = False
        self.seen = []

    def checkpoint(self, cfg, it):
        return {"cfg": cfg, "iter": it}

    def played_with(self, it, ck):
        pass

    def score(self, paths, metas=None):
        out = {}
        for k in range(len(paths)):
            n = 12
            out[k] = {"lp": np.zeros(n), "lref": np.full(n, -0.02), "v": np.zeros(n), "reward": np.concatenate([np.zeros(n - 1), [1.0]]).astype(np.float32),
                      "played": np.zeros(n), "f": (np.arange(n) * 1200).astype(np.float64), "chunks": [],
                      "v_l": np.zeros(n), "v_p": np.zeros(n), "priv_ok": True, "priv_p": np.zeros((n, 22), np.float32)}
        return out

    def update(self, good, it, a, paths):
        self.seen.append((it, a.adv_critic, a.upgo, self._selftested))
        if not self._selftested:
            self._selftested = True
            if FakeLearner.selftest_fail_on == it:
                raise type("SelfTestFailed", (SystemExit,), {})("selftest K2: fake failure")
        return {"steps": 1}

    def close(self):
        pass


def fake_result(g, won, level="medium+oil"):
    return {"path": f"/nonexistent/g{g}.pkl", "won": won, "length_s": 900.0, "buildings_destroyed": 1, "buildings_lost": 1, "lead_end": 0, "war_factory": 1,
            "units_lost": 1, "units_destroyed": 1, "last_sale": 0, "no_samples": 0, "sell": 0, "decisions": 12, "illegal": 0, "level": level, "game": g,
            "plan_gid": 0, "plan_name": "p", "resigned": 0, "would_cut": 0, "types": {}, "ref_s": 1, "desync": 0, "ai": {}, "samples": {}}


def run_train(run, win_p, iters, ctl_script, fail_on=None):
    """train() for `iters` iterations; ctl_script(it) may rewrite control.json before iteration `it`; win_p(it) = the win probability of that iteration's games."""
    ck = os.path.join(run, "start.pt")
    os.makedirs(run, exist_ok=True)
    torch.save({"cfg": {}, "iter": -1, "state": {}}, ck)
    a = O.build_parser().parse_args(["train", "--run", run, "--map", "m", "--map-name", "n", "--model", ck, "--iters", str(iters), "--envs", "20", "--no-pipeline",
                                     "--roll", "0", "--gpu-learner", "--priv-critic", "1", "--adv-critic", "p", "--upgo", "0", "--keep-every", "1000"])
    rng = np.random.default_rng(7)
    state = {"it": -1}

    def games(a_, nw, work, it=None):
        if ctl_script:
            ctl_script(it)
        return [fake_result(it * 100 + g, bool(rng.random() < win_p(it))) for g in range(20)]

    saved = (O.games, O.Learner, O.progress, O.win_by_level)
    FakeLearner.selftest_fail_on = fail_on
    import bot.gpu_learner as G
    real = G.GpuLearner
    G.GpuLearner = FakeLearner
    O.games = games
    O.progress = lambda *x, **k: None
    import contextlib, io
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            O.train(a)
    finally:
        O.games, O.Learner, O.progress, O.win_by_level = saved
        G.GpuLearner = real
    return a, [json.loads(l) for l in open(os.path.join(run, "log.jsonl"), encoding="utf-8")]


def test_train_loop():
    # (the script runs while iteration `it`'s games play, i.e. a hand edit during an iteration: it is applied at the next boundary, it+1)
    # 1. a change from the file is applied at the boundary, K2's selftest runs at the first update after it, rec keeps adv_critic/upgo/control
    run = tmp()
    script = lambda it: put(run, {"adv_critic": "p", "upgo": 1.0}) if it == 3 else None
    a, recs = run_train(run, lambda it: 0.5, 6, script)
    assert [r["iter"] for r in recs] == list(range(6))
    assert [r["upgo"] for r in recs] == [0.0] * 4 + [1.0] * 2, [r["upgo"] for r in recs]
    assert all(r["adv_critic"] == "p" for r in recs)
    assert recs[0]["control"]["start"] and not recs[0]["control"]["changed"] and recs[4]["control"]["changed"] and recs[4]["control"]["prev"]["upgo"] == 0.0
    assert recs[3]["control"]["source"] == "flags" and recs[5]["control"]["source"] == "file"
    assert all("guard" in r for r in recs) and recs[5]["guard"]["change"]["iter"] == 4
    shutil.rmtree(run)
    # 2. an unknown key stops the run (SystemExit) at the next boundary, before that iteration is trained
    run = tmp()
    script = lambda it: put(run, {"adv_critic": "p", "upgoo": 1.0}) if it == 2 else None
    raises_exit(run_train, run, lambda it: 0.5, 5, script)
    recs = [json.loads(l) for l in open(os.path.join(run, "log.jsonl"), encoding="utf-8")]
    assert [r["iter"] for r in recs] == [0, 1, 2]
    shutil.rmtree(run)
    # 3. guardrail (b): the win rate collapses after the change -> control.json is written back and the next iteration runs with the old values
    run = tmp()
    script = lambda it: put(run, {"adv_critic": "p", "upgo": 1.0}) if it == 12 else None
    a, recs = run_train(run, lambda it: 0.5 if it < 13 else 0.02, 20, script)
    trips = [r for r in recs if (r.get("guard") or {}).get("trip")]
    assert trips and trips[0]["guard"]["trip"]["rule"] in ("b", "a+b", "a") and trips[0]["iter"] >= 13
    t = trips[0]["iter"]
    assert recs[t]["upgo"] == 1.0 and recs[t + 1]["upgo"] == 0.0 and recs[t + 1]["control"]["revert"] and recs[t + 1]["control"]["changed"]
    assert all(r["upgo"] == 0.0 for r in recs[t + 1:]) and not any((r.get("guard") or {}).get("trip") for r in recs[t + 1:])
    assert C.read(run) == {"adv_critic": "p", "upgo": 0.0}
    shutil.rmtree(run)
    # 4. guardrail (c): the selftest fails on the first update after a change -> reverted, that iteration is trained with the previous values
    run = tmp()
    script = lambda it: put(run, {"adv_critic": "p", "upgo": 1.0}) if it == 3 else None
    a, recs = run_train(run, lambda it: 0.5, 7, script, fail_on=4)
    assert recs[4]["upgo"] == 0.0 and not recs[4]["control"]["changed"] and recs[4]["guard"]["selftest_trip"]["rule"] == "c"
    assert C.read(run) == {"adv_critic": "p", "upgo": 0.0} and all(r["upgo"] == 0.0 for r in recs)
    shutil.rmtree(run)
    # 5. the selftest failing at the very first update of a start is still a SystemExit
    run = tmp()
    raises_exit(run_train, run, lambda it: 0.5, 3, None, 0)
    shutil.rmtree(run)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "ok", flush=True)
    print("control tests passed")
