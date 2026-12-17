"""(11 Nov 2026, explore-1011) Exploration actors (bot/explore.py; the design review 4.4). CPU only, no game.

(a) the tape code the learner checks is unchanged (the explore class is put on the live Policy only, never on the recorder)
(b) the draw sites: the real imitate.Policy._act_rows has exactly one order-type and one template draw the explore class recognises
(c) V-trace consistency with exploration on: an explored draw is SAMPLED from softmax(l / T_x) (empirical frequencies) and SCORED as mu
    at T_x (online.Scored's lp, the tape's "played"); a draw of another head keeps its own temperature; the tape recorder replaying the
    same draws records the target temperature 0.8, so the learner's pi is the target policy's and log rho = sum over explored draws of
    log p_0.8(a) - log p_Tx(a), what bot/vtrace.py then computes
(d) the class swap leaves the Policy's state (online.snapshot / restore) as it was, and install is idempotent
(e) choose(): seeded by the game number, share p, temperatures from the list, never with p 0
(f) bot/rl_actor.main end to end (fake game, the real Segmenter, spool and rows): an exploring game's segment headers, record line, league
    / trig / behav rows carry the tag; with --explore-p 0 (the default) the headers and rows are what they were (no "explore" anywhere)
(g) bot/league.win_rates (PFSP) leaves exploring games out

    python -m pytest tests/test_explore.py
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import tempfile
from collections import Counter

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)
from bot import explore as EX  # noqa: E402
from bot import segment as S  # noqa: E402

CODE_MD5 = "c5902d92990f5869d040ddc395c55923"      # S.code_md5() of the live actors (4c4193c) and the learner tree (11 Nov)


def test_a_tape_code_unchanged():
    assert S.code_md5() == CODE_MD5


def test_b_sites_of_the_real_policy():
    st = EX.sites()
    n = Counter(st.values())
    assert n["type"] == 1 and n["tmpl"] == 1 and n["arg"] == 1 and n["upg"] >= 1, n
    EX.check_sites(st, ("type", "tmpl"))
    EX.check_sites(st, EX.HEADS)
    from bot.imitate import Policy
    assert all(code is Policy._act_rows.__code__ for code, _ in st)
    try:
        EX.check_sites({}, ("type",))
        raise AssertionError("a missing site must raise")
    except RuntimeError:
        pass


# a stand-in for Policy._act_rows: the same draw lines the explore class recognises, plus a cell draw and an explicit-temperature draw
def fake_act(self, lt, ltm, allowed, lc):
    typ = self._sample(lt)
    tl_ = ltm
    tmpl = self._sample(tl_.masked_fill(~allowed, -1e4))
    cell = self._sample(lc)
    wait = self._sample(lc, 0.5)
    return typ, tmpl, cell, wait


def _scored(seed=0):
    from bot.online import Scored
    pol = Scored.__new__(Scored)
    pol.temp, pol.min_p, pol.top_p = 0.8, 0.0, 1.0
    pol.gen = torch.Generator().manual_seed(seed)
    pol.begin()
    return pol


def test_c_vtrace_logp_consistency_with_exploration_on():
    from bot import gpu_learner as G
    from bot import vtrace as VT
    torch.manual_seed(0)
    lt, ltm, lc = torch.randn(9) * 2.0, torch.randn(7) * 2.0, torch.randn(5)
    allowed = torch.tensor([True, True, False, True, True, True, False])
    Tx = 1.3
    xg = EX.Game(Tx, ("type", "tmpl"), fn=fake_act)
    pol = _scored()
    xg.install(pol)
    assert type(pol).explore_temp == Tx
    lsm = lambda x, t: torch.log_softmax(x.float() / t, -1)
    ltm_m = ltm.masked_fill(~allowed, -1e4)
    N = 20000
    cnt_t, cnt_m = np.zeros(9), np.zeros(7)
    for i in range(N):
        pol.begin()
        typ, tmpl, cell, wait = fake_act(pol, lt, ltm, allowed, lc)
        cnt_t[typ] += 1
        cnt_m[tmpl] += 1
        if i < 200:     # mu, as the tape's "played": the explored heads at Tx, the others at their own temperature
            want = lsm(lt, Tx)[typ] + lsm(ltm_m, Tx)[tmpl] + lsm(lc, 0.8)[cell] + lsm(lc, 0.5)[wait]
            assert abs(float(pol.lp) - float(want)) < 1e-5
            assert pol.trace == [typ, tmpl, cell, wait]
    for cnt, lg in ((cnt_t, lt), (cnt_m, ltm_m)):       # drawn from softmax(l / Tx), not from l / 0.8
        p_x, p_8 = torch.softmax(lg / Tx, -1).numpy(), torch.softmax(lg / 0.8, -1).numpy()
        f = cnt / N
        assert np.abs(f - p_x).max() < 4 * np.sqrt(p_x.max() / N) + 1e-3, (f, p_x)
        assert np.abs(f - p_8).max() > np.abs(f - p_x).max()
    assert xg.stats["type"] == N and xg.stats["tmpl"] == N and set(xg.stats) == {"type", "tmpl"}

    # the tape: the recorder (never the explore class) replays the same draws on tagged logits and records the target temperature
    pol.begin()
    typ, tmpl, cell, wait = fake_act(pol, lt, ltm, allowed, lc)
    lmu = float(pol.lp)
    rec = S.SegRecorder.__new__(S.SegRecorder)
    rec.move_bias, rec.temp, rec.trace, rec.cur = 0.0, 0.8, [], {"samples": []}
    rec.replay = iter([typ, tmpl, cell, wait])
    tg = lambda k, n: torch.full((n,), G.tag(k, 0))
    fake_act(rec, tg("type", 9), tg("tmpl", 7), allowed, tg("loc", 5))
    temps = [s[4] for s in rec.cur["samples"]]
    assert [s[0] for s in rec.cur["samples"]] == ["type", "tmpl", "loc", "loc"] and temps == [0.8, 0.8, 0.8, 0.5], rec.cur["samples"]
    # the learner's pi (gpu_learner._score: each draw at its tape temperature) and V-trace's log rho
    lpi = float(lsm(lt, 0.8)[typ] + lsm(ltm_m, 0.8)[tmpl] + lsm(lc, 0.8)[cell] + lsm(lc, 0.5)[wait])
    want_log_rho = float(lsm(lt, 0.8)[typ] - lsm(lt, Tx)[typ] + lsm(ltm_m, 0.8)[tmpl] - lsm(ltm_m, Tx)[tmpl])
    one = lambda x: torch.tensor([[x]], dtype=torch.float32)
    vt = VT.vtrace(one(lmu), one(lpi), one(1.0), one(0.99), one(1.0), one(0.0), one(0.0), one(1.0), 1.0, 1.0, 1.0)
    assert abs(float(vt["log_rho"][0, 0]) - want_log_rho) < 1e-5
    assert abs(float(vt["rho"][0, 0]) - min(1.0, float(np.exp(want_log_rho)))) < 1e-5

    # exploration off: the same Policy class, mu = pi on every draw (log rho 0 at the same weights)
    pol0 = _scored(1)
    typ, tmpl, cell, wait = fake_act(pol0, lt, ltm, allowed, lc)
    assert abs(float(pol0.lp) - float(lsm(lt, 0.8)[typ] + lsm(ltm_m, 0.8)[tmpl] + lsm(lc, 0.8)[cell] + lsm(lc, 0.5)[wait])) < 1e-5


def test_d_class_swap_keeps_the_state():
    from bot import online as O
    pol = _scored()
    pol.made, pol.state = {"x": 1}, (np.zeros(3),)
    snap0 = O.snapshot(pol)
    xg = EX.Game(1.15)                                 # the real Policy's sites
    xg.install(pol)
    xg.install(pol)                                    # once only
    assert xg.installed == 1 and type(pol).__bases__[0] is O.Scored and isinstance(pol, O.Scored)
    assert "_sample" not in pol.__dict__ and O.snapshot(pol) == snap0
    other = _scored(3)
    O.restore(other, O.snapshot(pol))
    assert type(other) is O.Scored and other.made == {"x": 1}
    pickle.dumps(xg.record())


def test_e_choose():
    assert all(EX.choose(g, 0.0, (1.3,)) is None for g in range(100))
    got = [EX.choose(g, 0.15, EX.RECOMMENDED_TEMPS) for g in range(20000)]
    share = sum(x is not None for x in got) / len(got)
    assert abs(share - 0.15) < 0.015, share
    assert set(x for x in got if x is not None) == set(EX.RECOMMENDED_TEMPS)
    assert got[:50] == [EX.choose(g, 0.15, EX.RECOMMENDED_TEMPS) for g in range(50)]
    assert EX.parse_temps("1.0, 1.3") == (1.0, 1.3) and EX.parse_heads("type,tmpl") == ("type", "tmpl")
    for bad in ("", "0", "9"):
        try:
            EX.parse_temps(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    try:
        EX.parse_heads("type,units")
        raise AssertionError("units is not an explorable head")
    except ValueError:
        pass


def _fake_play(T_dec: int, installed: list):
    """online.play's stand-in: calls seg.install(pol) as online.play does, feeds the real Segmenter T_dec synthetic decisions, ends won,
    and returns a league game's result with trig and behav records."""
    import test_staleness as TS

    def play(job):
        pa, model, g, path = job
        from bot import league as LG
        LG.pick(pa.run, g, pa.level, v=getattr(pa, "it", None))      # as online.play draws the member (rl_actor records it)
        seg = pa.seg_hook
        rng = np.random.default_rng(g)
        decs = [TS._dec(rng, int(rng.integers(3, 8))) for _ in range(T_dec)]

        class Pol:
            books_kept = True
            state = _state0 = None
        pol = Pol()
        seg.install(pol)
        installed.append(type(pol))

        class Rec:
            def __init__(s):
                s.it, s.c, s.cur = iter(decs), None, None

            def replay_one(s, obs, trace):
                s.cur, s.c = next(s.it), 1
        seg.rec, seg.books, seg.memory = Rec(), True, False
        s_in, f = None, 0
        for _ in decs:
            pol._state0 = s_in
            pol.state = object()
            f += 300
            seg.row(None, {"trace": None, "lp": -1.0, "f": f, "reward": 0.0}, pol, None)
            s_in = pol.state
        seg.end(1.0, cut=False, result={"won": True})
        return {"won": True, "length_s": f / 60.0, "reward": 1.0, "decisions": T_dec,
                "league": {"member": "fortress_L3", "role": "scripted", "p": 0.2, "w": 0.5},
                "trig": {"cc_sold": 0, "push_480": 1}, "behav": {"opp": {"family": "fortress"}, "ccs": None}}
    return play


def test_f_rl_actor_tags_every_row():
    import test_staleness as TS
    from bot import league as LG
    from bot import online as ON
    from bot import rl_actor as RA
    tmp = tempfile.mkdtemp(prefix="explore_")
    play0, pick0, threads0 = ON.play, LG.pick, torch.get_num_threads()
    try:
        w = TS._weights(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        from bot.impala import content_md5
        with open(os.path.join(tmp, "LATEST.json"), "w") as f:
            json.dump({"v": 0, "md5": content_md5(w["state"], w.get("value", {})), "path": model}, f)
        member = {"name": "fortress_L3", "path": "scripted:fortress", "role": "scripted", "level": 3.0, "p": 0.2, "w": 0.5}
        LG.pick = lambda run, g, lvl, v=None: member
        g_on = next(g for g in range(100) if EX.choose(g, 0.5, (1.3,)) is not None)
        g_off = next(g for g in range(100) if EX.choose(g, 0.5, (1.3,)) is None)
        runs = {"on": (g_on, ["--explore-p", "0.5", "--explore-temps", "1.3"]), "off_p": (g_off, ["--explore-p", "0.5", "--explore-temps", "1.3"]),
                "default": (g_on, [])}
        heads = {}
        for name, (g, extra) in runs.items():
            run = os.path.join(tmp, name)
            os.makedirs(run)
            shutil.copy(os.path.join(tmp, "LATEST.json"), run)
            installed = []
            ON.play = _fake_play(9, installed)
            spool = os.path.join(run, "spool")
            out = os.path.join(run, "out.jsonl")
            rc = RA.main(["--run", run, "--spool", spool, "--g", str(g), "--level", "league", "--T", "4", "--out", out, "--host", "h1",
                          "--wait-latest-s", "0"] + extra)
            assert rc == 0
            hs = []
            for nm in sorted(os.listdir(os.path.join(spool, "in"))):
                h, body = S.decode(open(os.path.join(spool, "in", nm), "rb").read())
                assert h["code"] == CODE_MD5 and h["opp"]["member"] == "fortress_L3"
                hs.append(h)
            assert len(hs) == 3
            heads[name] = hs
            rec = json.loads(open(out).read().splitlines()[-1])
            rows = {k: [json.loads(x) for x in open(os.path.join(run, "league", f"{k}_h1.jsonl"))] for k in ("results", "trig", "behav")}
            if name == "on":
                assert all(h["explore"] == {"temp": 1.3, "heads": ["type", "tmpl"], "p": 0.5} for h in hs)
                assert rec["explore"]["temp"] == 1.3 and rec["explore"]["installed"] == 1 and installed[0].explore_temp == 1.3
                assert all(r[k][0]["explore"] == 1.3 for r, k in ((rows, "results"), (rows, "trig"), (rows, "behav")))
            else:
                assert all("explore" not in h for h in hs) and "explore" not in rec and installed[0].__name__ == "Pol"
                assert all("explore" not in rows[k][0] for k in rows)
                assert list(rows["results"][0]) == ["t", "g", "member", "role", "v", "won", "length_s"]
        strip = lambda h: {k: v for k, v in h.items() if k not in ("ep", "t_first", "t_emit", "explore", "g")}
        assert [strip(h) for h in heads["on"]] == [strip(h) for h in heads["default"]], "only the tag differs"
    finally:
        ON.play, LG.pick = play0, pick0
        torch.set_num_threads(threads0)
        shutil.rmtree(tmp, ignore_errors=True)


def test_g_pfsp_leaves_explore_games_out():
    from bot import league as LG
    tmp = tempfile.mkdtemp(prefix="explore_wr_")
    try:
        for i in range(10):
            LG.record(tmp, "h1", "m1", True, i, 100.0, v=1, role="scripted")
        for i in range(30):
            LG.record(tmp, "h1", "m1", False, 100 + i, 100.0, v=1, role="scripted", explore=1.3)
        wr = LG.win_rates(tmp, [{"name": "m1", "role": "scripted"}])
        assert abs(wr["m1"] - 11.0 / 12.0) < 1e-9, wr
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
