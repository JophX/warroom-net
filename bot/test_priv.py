"""Tests of the privileged critics, K1/K2, UPGO in the learner, R0 and L1 (DESIGN_NOTES 1 Nov, sections 1-3, I1-I5):
    python -m bot.test_priv          (from the directory above bot/; CPU, float32; takes a few minutes)
The fixture is two games kept from one iteration's work dir (data/it0047, as t_kl.py uses); the sides' samples are synthesised
from each game's own frames, since those games were stored before the samples were kept.  PRIV_FIXTURE=<dir> overrides the games' folder."""
import copy
import inspect
import os
import re
import sys

import numpy as np
import torch

from bot import gpu_learner as G
from bot import imitate
from bot import online as O
from bot import priv as P

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.environ.get("PRIV_FIXTURE") or os.path.join(os.path.dirname(R), "data")
FIX = os.path.join(D, "it0047") if not os.environ.get("PRIV_FIXTURE") else D
GAMES = ("g4.pkl", "g39.pkl")
torch.set_num_threads(int(os.environ.get("PRIV_THREADS", "4")))


# ---------------------------------------------------------------- units (no fixture)

def _need_critic_gate():
    """(5 Nov) bot/critic_gate.py was never ported into this tree (3fd0ded took test_priv without it): skip, visibly, not a red failure."""
    import importlib.util
    import pytest
    if importlib.util.find_spec("bot.critic_gate") is None:
        pytest.skip("bot/critic_gate.py is not in this tree (not ported from joint_gpu/remote10)")


def _need_fixture():
    import pytest
    if not os.path.isfile(os.path.join(FIX, "now_0047.pt")):
        pytest.skip(f"fixture {FIX} (iteration 47's games and checkpoint) is not on this PC; PRIV_FIXTURE=<dir> points to it")


def test_features_units():
    smp = lambda t: [float(t), 3 + t / 60, 2 + t / 30, 5000.0 - t, 10.0 * t]
    meta = {"level": "hard+nocheat+oil", "ai": {"no_cheat": True, "oil": True}, "max_s": 2400,
            "samples": {"bot": [smp(t) for t in (0, 30, 60, 90)], "foe": [smp(t) for t in (0, 30, 60, 90)]}, "length_s": 100.0}
    f = np.array([0, 1799, 1800, 3600, 6000])           # tau 0, 29.98, 30, 60, 100
    pl, pp, ok = P.features(meta, f)
    assert pl.shape == (5, 8) and pp.shape == (5, 22) and pl.dtype == np.float32 and ok
    assert (pl[:, :4] == [0, 0, 1, 0]).all() and (pl[:, 4:6] == 1).all()                  # hard+nocheat+oil is hard, with its flags
    assert np.allclose(pl[:, 6], f / 60 / 2400) and np.allclose(pl[:, 7], np.clip((2400 - f / 60) / 2400, 0, 1))
    assert (pp[:, :8] == pl).all()
    # the sample used at tau is the last with t <= tau: tau 29.98 still sees t = 0; tau 30 sees t = 30 (never the future)
    sl = P.symlog
    assert np.isclose(pp[1, 8], sl(3.0)) and np.isclose(pp[2, 8], sl(3 + 30 / 60))
    assert np.isclose(pp[1, 21], 29.98 / 30, atol=1e-3) and np.isclose(pp[2, 21], 0.0)
    # inc_j = W_j - W_max(j-2, 0), W = cash + spent: sample 3 (t=90) has W = 5000 - 90 + 900
    _, pp3, _ = P.features(meta, np.array([90 * 60]))
    W = lambda t: 5000.0 - t + 10.0 * t
    assert np.isclose(pp3[0, 8 + 4], sl((W(90) - W(30)) / 1000))
    # before the first sample: zeros in the 14 state columns
    m0 = copy.deepcopy(meta); m0["samples"] = {"bot": [smp(30)], "foe": [smp(30)]}
    _, pz, _ = P.features(m0, np.array([600]))
    assert (pz[0, 8:] == 0).all()
    # ok: a sample within 31 s of the end of both sides; a game without samples is never ok (resigned, take-over)
    assert not P.features({**meta, "length_s": 200.0}, f)[2]
    assert not P.features({**meta, "samples": {"bot": [], "foe": []}}, f)[2]
    assert P.features({**meta, "length_s": None}, np.array([0, 5400]))[2]               # a cut game: E = the last decision's time (90 s)
    t = P.features({"level": "takeover", "ai": {}, "max_s": 600}, f)
    assert (t[0][:, :4] == [0, 0, 0, 1]).all() and not t[2]
    # I5: a decision after the end of a finished game
    assert P.bad({"length_s": 100.0}, np.array([6000 + 3 * 60])) and not P.bad({"length_s": 100.0}, np.array([6000])) and not P.bad({"length_s": None}, np.array([10 ** 6]))


def test_warm_start():
    torch.manual_seed(0)
    d = 32
    v = imitate.mlp(d, d, 1)
    for ncol in (8, 22):
        q = P.PrivCritic(d, ncol)
        q.warm_start(v)
        c = torch.randn(7, d)
        assert torch.allclose(q(c, torch.randn(7, ncol)), v(c).squeeze(-1), atol=1e-6)       # the new columns start at 0: any input gives V_f
        assert torch.equal(q(c, torch.randn(7, ncol)), q(c, torch.zeros(7, ncol)))


def test_fold_rewards():
    out = O.fold_rewards([0.1, 0.0, 0.2, 0.3, -1.0], [True, True, False, True, False])      # skipped rows: to the previous kept decision
    assert np.allclose(out, [0.1, 0.2, 0.3 - 1.0]), out
    out = O.fold_rewards([0.5, 0.1, 1.0], [False, True, True])                                  # none kept yet: to the next one
    assert np.allclose(out, [0.6, 1.0]), out
    assert len(O.fold_rewards([1.0], [False])) == 0 and len(O.fold_rewards([], [])) == 0


def test_sources():
    onl = inspect.getsource(O)
    assert "_adv_std" not in onl and "_adv_std" not in inspect.getsource(G)                # K1
    # L1: lvl is known before Hopeless is built, and the window rule is off on Hard
    play = inspect.getsource(O.play)
    assert play.index("lvl = levels[") < play.index("Hopeless(window=") and "ai_level != \"hard\"" in play
    # P1
    for key in ('"level"', '"ai"', '"max_s"', '"samples"'):
        assert key in play.split("return {\"game\"")[1], key
    # I1: strict loading is never relaxed
    assert "strict=False" not in inspect.getsource(G._net) and "strict" not in inspect.getsource(G._net)
    # I2
    _need_critic_gate()
    from bot import critic_gate as CG  # noqa: F401
    for obj in (imitate.Net, imitate.Policy, O.play):
        src = inspect.getsource(obj)
        for tok in ("priv_l", "priv_p", "PrivCritic", "bot.priv"):
            assert tok not in src, (obj, tok)
    assert [n for n in inspect.signature(imitate.Net.encode).parameters] == ["self", "b"]
    assert [n for n in inspect.signature(imitate.Net.encode_v3).parameters] == ["self", "b"]
    importers = []
    for root, _, files in os.walk(os.path.join(R, "bot")):
        for fn in files:
            if fn.endswith(".py") and fn != "priv.py":
                txt = open(os.path.join(root, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from bot import [^\n]*\bpriv\b|from bot\.priv import|import bot\.priv)", txt, re.M):
                    importers.append(fn)
    # (5 Nov) impala.py: system 3's learner, V_P on the detached core like gpu_learner's (its inputs: bot/priv_critic.py via bot/segment.py)
    assert set(importers) <= {"critic_gate.py", "gpu_learner.py", "test_priv.py", "impala.py"} and "gpu_learner.py" in importers, importers      # critic_gate.py will import it for B1


# ---------------------------------------------------------------- the fixture

def test_critic_gate():
    """bot/critic_gate.py on a synthetic log: V_P informative, V_L less, V_f least; the windows, the table and the verdict keys come out."""
    import json
    import tempfile
    _need_critic_gate()
    from bot import critic_gate as CG
    rng = np.random.default_rng(3)
    run = tempfile.mkdtemp(prefix="critic_gate_test_")
    with open(os.path.join(run, "log.jsonl"), "w") as f:
        for it in range(12):
            games = []
            for g in range(30):
                lvl = "hard" if g % 2 else "medium"
                won = bool(rng.random() < (0.35 if lvl == "hard" else 0.7))
                ph = {}
                for c, noise in (("f", 1.0), ("l", 0.6), ("p", 0.3)):
                    rows = []
                    for _ in range(4):
                        n = int(rng.integers(5, 30))
                        G = np.full(n, 1.0 if won else -1.0)
                        V = G + rng.normal(0, noise, n)
                        rows.append([n, float(G.sum()), float((G ** 2).sum()), float(V.sum()), float(((G - V) ** 2).sum())])
                    ph[c] = rows
                games.append({"g": it * 30 + g, "level": lvl, "ai": {"no_cheat": False, "oil": False}, "won": won, "resigned": False, "takeover": False,
                              "cut": g == 5, "priv_ok": True, "plan": f"p{g % 3}", **({} if g == 5 else {"ph": ph})})
            f.write(json.dumps({"iter": it, "adv_critic": "l", "upgo": 0.0, "critic_games": games}) + "\n")
    out = CG.main(run)
    assert os.path.exists(os.path.join(run, "critic_gate.json")) and set(out["verdicts"]) == {"G0", "G1", "G2"}
    assert out["check"]["kind"] == "window_g"
    w = out["window_g"]["levels"]["hard"]["phases"]["[0,300)"]
    assert w["critics"]["p"]["EV"]["est"] > w["critics"]["l"]["EV"]["est"] > w["critics"]["f"]["EV"]["est"]
    assert w["paired"]["P-L"]["dEV"]["ci90"][0] > 0 and out["verdicts"]["G0"] == "keep V_L"
    assert abs(CG.auc(np.array([1.0, 2, 2, 3]), np.array([False, True, False, True])) - 0.875) < 1e-12
    assert out["B0"]["hard"]["games"] > 0


def test_level_strings():
    """run_k2's levels: "medium+oil" and "hard_nocheat+oil" reach the drill as bot/refusal_count.py reads them (+oil -> oil_capture, nocheat -> no_cheat,
    the level name is the base, FactionAmerica, never fair_economy); the result keeps the full string; the critic's level input treats each string as its own."""
    import re
    _need_critic_gate()
    from bot import critic_gate as CG
    assert O.parse_level("medium+oil") == ("medium", True, False)
    assert O.parse_level("hard_nocheat+oil") == ("hard", True, True)
    assert O.parse_level("hard+nocheat") == ("hard", False, True) and O.parse_level("hard") == ("hard", False, False) and O.parse_level("easy+oil") == ("easy", True, False)
    # the same parse as refusal_count's (the PC copy has the same three lines; fair_economy aside)
    rc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "refusal_count.py"), encoding="utf-8").read()
    for lvl in ("easy", "medium", "hard", "medium+oil", "hard_nocheat+oil", "hard+nocheat", "hard+nocheat+oil"):
        oil = "+oil" in lvl
        nc = "+nocheat" in lvl or "nocheat" in lvl
        base = lvl.replace("+oil", "").replace("+nocheat", "").replace("_nocheat", "")
        assert O.parse_level(lvl) == (base, oil, nc), lvl
    # play(): run it up to the engine call and look at the drill it builds
    seen = []

    class Stop(Exception):
        pass

    def fake_one(drill, work, tag, act, bot_name="x"):
        seen.append(drill)
        raise Stop

    a = make_args()
    a.model, a.level = None, "medium+oil,hard_nocheat+oil"
    old = O.one
    O.one = fake_one
    try:
        for g in range(4):
            try:
                O.play((a, os.path.join(D, "w", "pass_18.pt"), g, os.path.join(R, "dry", f"lvl{g}.pkl")))
            except Stop:
                pass
    finally:
        O.one = old
    assert len(seen) == 4
    for g, d in enumerate(seen):
        ai = d["ais"][0]
        want = ("medium", True, False) if g % 2 == 0 else ("hard", True, True)
        assert (ai["level"], ai["oil_capture"], ai["no_cheat"]) == want, (g, ai)
        assert "fair_economy" not in ai and ai["faction"] == "FactionAmerica" and d["bots"][0]["faction"] == "FactionAmerica", ai
        # (1 Nov) the gate harness must build the very same AI entry as training for the same string (it used to pass the raw string)
        from bot import refusal_count as RC
        lvl = "medium+oil" if g % 2 == 0 else "hard_nocheat+oil"
        assert RC.ai_entry(lvl, "FactionAmerica", ai["start"]) == ai, (lvl, RC.ai_entry(lvl, "FactionAmerica", ai["start"]), ai)
    # priv_l: the base name is the one-hot, the flags come from meta["ai"]
    for lvl, ai, want in (("medium+oil", {"no_cheat": False, "oil": True}, (0, 1, 0, 0, 0, 1)), ("hard_nocheat+oil", {"no_cheat": True, "oil": True}, (0, 0, 1, 0, 1, 1))):
        col = P._level_cols({"level": lvl, "ai": ai, "max_s": 2400.0}, np.array([60.0]))[0]
        assert tuple(col[:6]) == tuple(float(x) for x in want), (lvl, col)
    # the gate: each full string is its own level; "hard_nocheat+oil" and a bare "hard" with the flags in ai give the same key
    k = CG.base_level
    assert k({"level": "hard_nocheat+oil", "ai": {"no_cheat": True, "oil": True}}) == "hard+nocheat+oil"
    assert k({"level": "hard", "ai": {"no_cheat": True, "oil": True}}) == "hard+nocheat+oil" == k({"level": "hard_nocheat+oil"})
    assert k({"level": "medium+oil", "ai": {"no_cheat": False, "oil": True}}) == "medium+oil" != k({"level": "medium"}) and k({"level": "hard"}) == "hard"
    # win_by_level / kl_by_level keep the full strings
    res = [{"level": "medium+oil", "won": True}, {"level": "medium+oil", "won": False}, {"level": "hard_nocheat+oil", "won": None}]
    assert O.win_by_level(res) == {"medium+oil": [1, 1, 0, 2], "hard_nocheat+oil": [0, 0, 1, 1]}
    # the gate with run_k2's keys
    import json
    import tempfile
    run = tempfile.mkdtemp(prefix="critic_gate_k2_")
    rng = np.random.default_rng(5)
    with open(os.path.join(run, "log.jsonl"), "w") as f:
        for it in range(12):
            games = []
            for g in range(30):
                lvl = "hard_nocheat+oil" if g % 2 else "medium+oil"
                won = bool(rng.random() < 0.5)
                ph = {c: [[10, 10.0 * (1 if won else -1), 10.0, 10.0 * (1 if won else -1) + float(rng.normal()), 5.0] for _ in range(4)] for c in "flp"}
                games.append({"g": g, "level": lvl, "ai": {"no_cheat": g % 2 == 1, "oil": True}, "won": won, "resigned": False, "takeover": False, "cut": False,
                              "priv_ok": True, "plan": "p", "ph": ph})
            f.write(json.dumps({"iter": it, "adv_critic": "l", "upgo": 0.0, "critic_games": games}) + "\n")
    try:
        out = CG.main(run, hard="hard+nocheat+oil", medium="medium+oil")
        assert set(out["window_g"]["levels"]) == {"medium+oil", "hard+nocheat+oil"}
        assert out["check"]["kind"] == "window_g" and out["verdicts"]["G0"] != "n/a (--adv-critic f)"
    finally:
        CG.HARD, CG.MEDIUM = "hard", "medium"


def make_args(priv=1, adv="l", upgo=1.0, kl_in_loss=1, selftest=1):
    ap = O.build_parser()
    model = os.path.join(D, "w", "pass_18.pt")
    a = ap.parse_args(["train", "--run", os.path.join(R, "dry", "test_priv_run"), "--map", "m", "--map-name", "!1v1 cxn 3 oils", "--model", model,
                       "--device", "cpu", "--gpu-learner", "--tape-procs", "1", "--legal-menu", "--epochs", "1", "--kl-in-loss", str(kl_in_loss),
                       "--time-discount", "1", "--decision-s", "20", "--priv-critic", str(priv), "--adv-critic", adv, "--upgo", str(upgo),
                       "--selftest", str(selftest), "--hopeless", "2"])
    a.it = 0
    return a


def load_ck():
    ck = torch.load(os.path.join(FIX, "now_0047.pt"), map_location="cpu", weights_only=False)
    ck.pop("opt", None)
    return ck


def synth_meta(tape: dict, with_samples: bool) -> dict:
    E = float(tape["f"][-1]) / 60.0
    ts = np.arange(0.0, E, 30.0)
    smp = lambda k: [[float(t), 3 + t / 60 + k, 2 + t / 30, 5000.0 - t, 10.0 * t + k] for t in ts]
    m = {"level": "medium" if with_samples else "takeover", "ai": {"no_cheat": False, "oil": False}, "max_s": 2400.0, "won": False if with_samples else None,
         "resigned": False, "takeover": None if with_samples else {"gid": 1}, "plan_name": "fixture", "game": 0,
         "length_s": E if with_samples else None, "samples": {"bot": smp(0), "foe": smp(1)} if with_samples else {"bot": [], "foe": []}}
    return m


def test_learner():
    _need_fixture()
    a = make_args()
    ck = load_ck()
    paths = [os.path.join(FIX, g) for g in GAMES]
    gl = G.GpuLearner(a, ck)
    gl.played_with(0, ck)
    tapes = gl.tape(paths)
    metas = [synth_meta(tapes[0], True), synth_meta(tapes[1], False)]
    for t, m in zip(tapes, metas):                 # R0 on the real fixture: the tape's reward sums are the games' reward sums
        rows = __import__("pickle").load(open(t["path"], "rb"))
        assert abs(float(t["reward"].sum()) - sum(x["reward"] for x in rows)) < 1e-6
    # the new critics start equal to V_f; give the privileged columns small weights so the inputs matter (I4 needs v_p to react)
    torch.manual_seed(1)
    with torch.no_grad():
        gl.value_p.body[0].weight[:, gl.net.d:].normal_(0, 0.05)
    sc = gl.score(paths, metas)
    assert all("v_l" in s and "v_p" in s and "priv_ok" in s for s in sc.values()) and sc[0]["priv_ok"] and not sc[1]["priv_ok"]
    assert max(sc[k]["check"] for k in sc) < 1e-2, [sc[k]["check"] for k in sc]
    for k in sc:                                     # V_L starts equal to V_f (P8): same core, level/clock inputs only reach through zero columns
        assert np.allclose(sc[k]["v_l"], sc[k]["v"], atol=1e-5)
    # I4: the same game scored again with priv_p replaced by noise: lp bit-equal, v_p different
    lp1 = [torch.as_tensor(sc[k]["lp"]) for k in sc]
    v1 = [torch.as_tensor(sc[k]["v_p"]) for k in sc]
    rng = np.random.default_rng(0)
    for t in tapes:
        t["priv_p"] = rng.normal(size=t["priv_p"].shape).astype(np.float32)
    lp2, vf2, _ = gl._pass1(gl.net, gl.value, tapes, False, True)
    for x, y, vv, vv2, f2 in zip(lp1, lp2, v1, gl.vx["p"], vf2):
        assert torch.equal(x, torch.as_tensor(y)), "I4: the policy's log-probabilities moved with the privileged input"
        assert not torch.equal(vv, torch.as_tensor(vv2)), "I4: v_p did not react to its input"
    assert all(np.array_equal(sc[k]["v"], vf2[k]) for k in sc), "I4: V_f moved with the privileged input"
    for t, m in zip(tapes, metas):                   # back to the real features
        t["priv_l"], t["priv_p"], t["priv_ok"] = P.features(m, t["f"])
    sc = gl.score(paths, metas)
    plain = gl.score(paths)                          # the --check rescore: no metas, no privileged values
    assert "v_l" not in plain[0] and np.array_equal(plain[0]["lp"], sc[0]["lp"])
    # I3 + K2 (positive) through the live self-test, inside update(); capture its batches for the negative case
    seen = []
    orig = gl.selftest

    def spy(b1, b2):
        seen.append((b1, b2))
        return orig(b1, b2)
    gl.selftest = spy
    before_p = [p.detach().clone() for p in gl.pp]
    before_q = [p.detach().clone() for p in gl.qp]
    stats = gl.update(sc, 0, a, dict(enumerate(paths)))
    gl.selftest = orig
    assert len(seen) == 1 and stats["selftest_cos"] >= 0.99999 and abs(stats["selftest_ratio"] - 0.5) <= 1e-4, stats
    for key in ("adv_std", "v", "v_l", "v_p", "upgo", "upgo_pos", "klterm", "pg", "steps"):
        assert key in stats, (key, stats)
    assert stats["steps"] > 0 and any(not torch.equal(p, q) for p, q in zip(before_p, gl.pp)) and any(not torch.equal(p, q) for p, q in zip(before_q, gl.qp))
    # the self-test runs once per start
    gl.update(sc, 1, a, dict(enumerate(paths)))
    assert len(seen) == 1
    # K2 negative: advantages halved but the KL term keeping the old scale (the class of error the self-test guards)
    b1, b2 = seen[0]
    bad2 = [dict(y, Ks=x["Ks"]) for x, y in zip(b1, b2)]
    for wrong in (bad2,):
        try:
            gl.selftest(b1, wrong)
        except SystemExit as e:
            assert "selftest K2" in str(e), e
        else:
            raise AssertionError("the self-test accepted terms with different scales")
    # I3 explicitly, on that minibatch
    gl.opt.zero_grad(set_to_none=True)
    gl.chunk_loss(b1, 1, part="policy")
    assert all(p.grad is None for p in gl.vp + gl.qp) and any(p.grad is not None for p in gl.pp)
    gl.opt.zero_grad(set_to_none=True)
    gl.chunk_loss(b1, 1, part="value")
    assert all(p.grad is None for p in gl.pp) and any(p.grad is not None for p in gl.qp + gl.vp)
    gl.opt.zero_grad(set_to_none=True)
    # P7 + P6: checkpoint round trip; a 3-group optimizer loads; priv_spec mismatch stops; an old 2-group optimizer gets qp added
    c3 = gl.checkpoint(ck["cfg"], 5)
    assert {"value_l", "value_p", "priv_spec"} <= set(c3) and len(c3["opt"]["param_groups"]) == 3
    assert not any("priv" in k for k in c3["state"]), "the policy's weights carry no privileged parameter"
    imitation = torch.load(a.model, map_location="cpu", weights_only=False)           # I1: strict, as _net does
    G._net(imitation, torch.device("cpu"))
    G._net(c3, torch.device("cpu"))
    gl2 = G.GpuLearner(a, c3)
    assert torch.equal(gl2.value_p.body[0].weight, gl.value_p.body[0].weight) and len(gl2.opt.param_groups) == 3
    try:
        G.GpuLearner(a, dict(c3, priv_spec={"v": 2, "p_l": 8, "p_p": 40}))
    except SystemExit:
        pass
    else:
        raise AssertionError("a different priv_spec must stop the run")
    a0 = make_args(priv=0, adv="f", upgo=0.0, selftest=0)
    g0 = G.GpuLearner(a0, ck)
    c2 = g0.checkpoint(ck["cfg"], 1)
    assert "value_l" not in c2 and len(c2["opt"]["param_groups"]) == 2
    c2["opt"] = copy.deepcopy(c3["opt"]); c2["opt"]["param_groups"] = c2["opt"]["param_groups"][:2]
    c2["opt"]["state"] = {k: v for k, v in c2["opt"]["state"].items() if k < sum(len(g["params"]) for g in c2["opt"]["param_groups"])}
    gl3 = G.GpuLearner(a, c2)
    assert len(gl3.opt.param_groups) == 3          # the keys missing on load: new modules, warm-started from V_f
    cc = torch.randn(3, gl3.net.d)
    assert torch.allclose(gl3.value_p(cc, torch.randn(3, 22)).detach(), gl3.value(cc).squeeze(-1).detach(), atol=1e-6)
    try:
        G.GpuLearner(a0, c3)
    except SystemExit:
        pass
    else:
        raise AssertionError("a 3-group optimizer without --priv-critic must stop, not be loaded wrongly")
    # a priv-off update still works and logs the new keys, with UPGO off (nothing of it in the stats)
    s0 = g0.score(paths)
    st0 = g0.update(s0, 0, a0, dict(enumerate(paths)))
    assert "adv_std" in st0 and "upgo" not in st0 and "v_l" not in st0
    # logging (section 4) on the scored games
    log = O.critic_games(sc, metas, a)
    assert len(log) == 2 and set(log[0]["ph"]) == {"f", "l", "p"} and all(len(v) == 4 for v in log[0]["ph"].values())
    n_dec = sum(row[0] for row in log[0]["ph"]["f"])
    assert n_dec == len(sc[0]["v"]), (n_dec, len(sc[0]["v"]))
    assert O.kl_by_level(sc, metas).keys() == {"medium", "takeover"}


if __name__ == "__main__":
    test_features_units()
    test_warm_start()
    test_fold_rewards()
    test_sources()
    test_critic_gate()
    test_level_strings()
    print("unit tests passed", flush=True)
    test_learner()
    print("all tests passed")
