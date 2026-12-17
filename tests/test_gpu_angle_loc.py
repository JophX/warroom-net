"""(4 Nov) gpu_learner scores an angle_loc model exactly as play does (imitate.Policy._click_then_angle; every point clamped
into the map, c64cd47).

The actor's Policy (online.Scored, CPU, built and stepped as online.play does) plays the observations of a real game and keeps
each draw's log-probability as it adds it; the learner tapes the game (gpu_learner.record_rows, the stub replay; pickled, as it
travels) and scores it in pass 1 (encoder, LSTM and heads in batches, both games in one batch).

1. Coverage: constructs whose rotation is read at a click clamped onto the map's edge, cells drawn by their rotation mass on the
   edge, point orders on the edge, clicks redrawn after a failed test, cell redraws, the fallback, constructs with nothing
   legal; two temperatures, neither 1.
2. Parity (CPU): every decision's |log-probability learner - played| <= 1e-5. A decision over it must be float32 arithmetic and
   not scoring: the learner scored each of play's draws once, each within 1e-5 of the one play added, and each total is the
   float32 sum of its terms, within that sum's rounding bound gamma_(n-1) sum |x| (Higham 2002, ch. 4). At |log-probability|
   64-128 one float32 step is 7.6e-6, so a sum of 32 draws there (a fallback) can be 1e-5 off its own terms.
3. The check has teeth: the learner reading the cell centres unclamped, the click unclamped, T 1 in the rotation mass, or the
   mass over every bin instead of the legal ones, moves some decision by more than 1e-3.
4. On a GPU (when there is one): the same within 1e-4 (float32 kernels: 1.5e-5 measured, 4 Nov, from the heads every model has).

The games: "natural", the game's own placement rules (bot/place_rules.json), T 0.8 (the RL default); "rim", stand-in rules on
the outer ring of click cells, the only cells left to any point order (playable_cells cut to that ring), so every cell centre
and most clicks are clamped into the map, T 1.3. By the frame: "some" (a third of the bins pass at a point, by where it is, so
most drawn clicks fail: redraws), "exact" (only cell centres pass, so every drawn click fails: the fallback) or "none" (nothing
legal: one click, one rotation, no mass).

Needs the model and a game file (skipped without them); WR_ANG_MODEL and WR_ANG_GAME override the defaults below.
Run: python -m pytest tests/test_gpu_angle_loc.py -q -s
"""
import copy
import math
import os
import pickle
import sys
import zlib
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import bridge, pack  # noqa: E402
from bot import gpu_learner as G  # noqa: E402
from bot import imitate as I  # noqa: E402
from bot import online as O  # noqa: E402
from bot import place_rules as PR  # noqa: E402
from bot.policy_flags import roll_flags  # noqa: E402

MODEL = os.environ.get("WR_ANG_MODEL", r"C:\WarRoomBot\models\v6_s3w_ang\last.pt")
GAME = os.environ.get("WR_ANG_GAME", r"C:\WarRoomBot\gpu_run_v6demo2\roll_in\g10076.wrp")
MAP = "!1v1 cxn 3 oils"
GAMES = (("natural", 0.8, 7), ("rim", 1.3, 11))       # name, temperature, seed
TOL, TOL_GPU = 1e-5, 1e-4
U = 2.0 ** -24                                       # float32's unit roundoff
LG = I.LOC_GRID
STEP = 2 * math.pi / I.ANGLE_BINS

pytestmark = pytest.mark.skipif(not (os.path.isfile(MODEL) and os.path.isfile(GAME)), reason="needs the angle_loc model and a game file")


def gamma(k: int) -> float:
    return k * U / (1 - k * U)


class Played(O.Scored):
    """online.Scored keeping each term it adds to its log-probability: every draw's, the unit pointer's sum as one."""

    def begin(self, trace=None):
        super().begin(trace)
        self.terms, self.uterm = [], None

    def _sample(self, logits, temp=None):
        a = super()._sample(logits, temp)
        self.terms.append(float(torch.log_softmax(logits.float() / (temp or self.temp), -1)[a]))
        return a

    def _decode(self, ctx, ents, um, gen=None, temp: float = 1.0, greedy: bool = False, max_units: int = 32, forbid=None):
        seq, x = super()._decode(ctx, ents, um, gen=gen, temp=temp, greedy=greedy, max_units=max_units, forbid=forbid)
        if um.any():
            rows = self.trace[-1]
            k = len(rows)
            logits, mask = self.net.unit_teacher(ctx, ents, um, seq[:, :k], forbid=forbid)
            lg = torch.log_softmax(logits[0].float().masked_fill(~mask[0], -1e9) / temp, -1)
            chosen = rows + ([ents.shape[1]] if k < max_units else [])
            self.uterm = float(lg[torch.arange(len(chosen)), torch.as_tensor(chosen)].sum())
        return seq, x


def ring(margin: float = I.LOC_MARGIN) -> np.ndarray:
    """playable_cells cut to its outer ring: the cells straddling the map's edge (their centres are clamped into the map)."""
    e = (np.arange(LG + 1) / LG) * (1 + 2 * margin) - margin
    axis = (e[1:] > 0.0) & (e[:-1] < 1.0)
    rim = np.zeros(LG, bool)
    rim[np.flatnonzero(axis)[[0, -1]]] = True
    return ((axis[:, None] & axis[None, :]) & (rim[:, None] | rim[None, :])).reshape(-1)


class RimRules:
    """place_rules.Legal stand-in for the rim game: "some", "exact" or "none" (docstring) by the observation's frame, nothing
    else, so the learner's replay masks as play did."""
    KINDS = ("some", "exact", "none")

    def __init__(self, map_name=None):
        c = np.arange(LG * LG)
        mg = I.LOC_MARGIN
        cx = np.clip(((c % LG) + 0.5) / LG * (1 + 2 * mg) - mg, 0.0, 1.0)       # the centres as Policy._angle_bins_legal sends them
        cy = np.clip(((c // LG) + 0.5) / LG * (1 + 2 * mg) - mg, 0.0, 1.0)
        self.centres = set(zip(cx.tolist(), cy.tolist()))

    @staticmethod
    def kind(obs) -> str:
        return RimRules.KINDS[(int(obs.header["frame"]) // 30) % 3]

    def __call__(self, obs, tmpl, angle, xs, ys):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        k = int(round(angle / STEP)) % I.ANGLE_BINS
        kind = self.kind(obs)
        if kind == "none":
            return np.zeros(len(xs), bool)
        if kind == "exact":
            return np.array([(x, y) in self.centres for x, y in zip(xs.tolist(), ys.tolist())], bool) & (k % 2 == 0)
        return (np.floor(xs * 512) + np.floor(ys * 512) + k) % 3 == 0


def play(rows_in: list, T: float, seed: int):
    """online.play's loop on the game's observations: the tape the learner builds from what the actor sends, play's terms."""
    plan = I.pick_plan(MAP, "USA", "USA", rng=np.random.default_rng(seed), general="USA")
    pol = Played(MODEL, device="cpu", seed=seed, temperature=T, map_name=MAP, **roll_flags(True), plan=plan)
    rows, terms = [], []
    for x in rows_in:
        obs = pickle.loads(zlib.decompress(x["obs"]))
        first = O.snapshot(pol) if plan and not rows else None
        pol.begin()
        pol.act(obs)
        rows.append({"obs": x["obs"], "trace": pol.trace, "lp": float(pol.lp), "core": pol.c is not None, "f": obs.header["frame"],
                     "reward": 0.0})
        if first:
            rows[-1]["state0"] = first
        if pol.c is not None:
            terms.append((pol.terms, pol.uterm))
    n = torch.get_num_threads()
    tape = G.record_rows(GAME, rows, MODEL, dict(device="cpu", temperature=T, map_name=MAP, upgrade_mask=True, button_rules=True,
                                                 legal_menu=True))      # GpuLearner.pol_args
    torch.set_num_threads(n)
    return pickle.loads(pickle.dumps(tape, pickle.HIGHEST_PROTOCOL)), terms


@pytest.fixture(scope="module")
def games():
    rows_in = pack.unpack_game(open(GAME, "rb").read(), bridge.Observation)
    out = {}
    for name, T, seed in GAMES:
        with pytest.MonkeyPatch.context() as mp:
            if name == "rim":
                mp.setattr(PR, "Legal", RimRules)
                mp.setattr(I, "playable_cells", ring)
            out[name] = play(rows_in, T, seed)
    return out


def score(tapes: list, dev: str):
    """gpu_learner pass 1 on these tapes in one batch: each decision's log-probability (float64 of the float32), and every term
    of it, {(tape, decision): {draw: log-probability, -1: the unit pointer's}}."""
    where = {id(d): (t, i) for t, tp in enumerate(tapes) for i, d in enumerate(tp["decs"])}
    terms = {}
    orig = G._score

    def scored(net, decs, *a):
        got = []
        res = orig(net, decs, *a, draws=got)
        for di, si, v in got:
            per = terms.setdefault(where[id(decs[di])], {})
            assert si not in per, "a draw scored twice"
            per[si] = v
        return res

    fp = torch.backends.mha.get_fastpath_enabled()
    try:
        G._setup(dev)
        net, value = G._net(torch.load(MODEL, map_location="cpu", weights_only=False), dev)
        gl = object.__new__(G.GpuLearner)
        gl.a, gl.dev = SimpleNamespace(chunk=64), torch.device(dev)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(G, "_score", scored)
            lp, _v, _st = gl._pass1(net, value, tapes, False)
    finally:
        torch.backends.mha.set_fastpath_enabled(fp)      # _setup turns it off for the learner; play runs with it on
    return [x.astype(np.float64) for x in lp], terms


def check(games: dict, lp: list, terms: dict, tol: float):
    """Docstring 2, at tol. Returns the worst |learner - played| per game, the worst draw's by kind, and the decisions over tol
    (game, decision, gap, terms, float32 sum error of play's total and of the learner's)."""
    worst, kinds, over = {}, Counter(), []
    for t, (name, _T, _s) in enumerate(GAMES):
        tape, pterms = games[name]
        L, P = lp[t], tape["played"]
        assert len(L) == len(P) == len(pterms) == len(tape["decs"])
        for i, d in enumerate(tape["decs"]):
            pd, pu = pterms[i]
            n = len(d["samples"])
            where = f"{name} decision {i}"
            assert len(pd) == n, f"{where}: the tape has {n} draws, play made {len(pd)}"
            got = terms.get((t, i), {})
            assert set(got) == set(range(n)) | ({-1} if pu is not None else set()), f"{where}: the learner scored {sorted(got)}"
            xl, xp = [got[k] for k in range(n)], list(pd)
            for k, s in enumerate(d["samples"]):
                x = abs(xl[k] - xp[k])
                assert x <= tol, f"{where}, draw {k} ({s[0]}): learner {xl[k]}, played {xp[k]}"
                kinds[s[0]] = max(kinds[s[0]], x)
            if pu is not None:      # the unit pointer's steps (<= 33) are a float32 sum on both sides
                x = abs(got[-1] - pu)
                assert x <= tol + gamma(32) * (abs(got[-1]) + abs(pu)), f"{where}, unit pointer: learner {got[-1]}, played {pu}"
                kinds["units"] = max(kinds["units"], x)
                xl.append(got[-1])
                xp.append(pu)
            # each total is the float32 sum of these terms and of nothing else: within its rounding bound
            g = gamma(len(xl) - 1)
            el, ep = abs(L[i] - math.fsum(xl)), abs(P[i] - math.fsum(xp))
            assert el <= g * sum(map(abs, xl)), f"{where}: the learner's {L[i]} is not the float32 sum of its draws, {math.fsum(xl)}"
            assert ep <= g * sum(map(abs, xp)), f"{where}: the played {P[i]} is not the float32 sum of play's draws, {math.fsum(xp)}"
            gap = abs(L[i] - P[i])
            worst[name] = max(worst.get(name, 0.0), gap)
            if gap > tol:
                over.append((name, i, gap, len(xl), ep, el))
    return worst, kinds, over


def report(dev, tol, games, worst, kinds, over):
    nk = {n: Counter(s[0] for d in games[n][0]["decs"] for s in d["samples"]) for n, _T, _s in GAMES}
    print(f"\n{dev}: " + "; ".join(f"{n} T {T}: {len(games[n][0]['decs'])} decisions ({nk[n]['angle_at']} rotations, "
                                    f"{nk[n]['loc_mass']} cells by mass), max |learner - played| {worst[n]:.3g}" for n, T, _s in GAMES))
    print("  worst draw by kind: " + ", ".join(f"{k} {v:.2g}" for k, v in sorted(kinds.items())))
    print(f"  over {tol:g}: " + (", ".join(f"{n} {i} ({g:.3g}; {m} terms; float32 sum error of play's total {ep:.2g}, the learner's "
                                          f"{el:.2g})" for n, i, g, m, ep, el in over) or "none"))


def test_the_games_cover_the_angle_loc_paths(games):
    nat, rim = games["natural"][0], games["rim"][0]
    kn = Counter(s[0] for d in nat["decs"] for s in d["samples"])
    kr = Counter(s[0] for d in rim["decs"] for s in d["samples"])
    assert kn["angle_at"] > 0 and kn["loc_mass"] > 0, kn
    assert kr["angle_at"] > 0 and kr["loc_mass"] > 0 and kr["loc"] > 0, kr
    on = ring()
    clicks = [(x, y) for d in rim["decs"] for _ci, x, y in d["angles"]]
    assert sum(x in (0.0, 1.0) or y in (0.0, 1.0) for x, y in clicks) > 0, "no rotation read at a click clamped onto the edge"
    assert all(on[s[3]] for d in rim["decs"] for s in d["samples"] if s[0] in ("loc", "loc_mass")), "a cell off the ring"
    assert sum(1 < len(d["angles"]) < 13 for d in rim["decs"]) > 0, "no click redrawn after a failed test (and then passed)"
    assert sum(len(d["angles"]) == 13 for d in rim["decs"]) > 0, "no fallback (12 clicks failed, the cell centre)"
    assert sum(bool(d["angles"]) and not d["masses"] for d in rim["decs"]) > 0, "no construct with nothing legal"
    assert sum(sum(s[0] == "loc_mass" for s in d["samples"]) >= 2 for d in rim["decs"]) > 0, "no cell redrawn"
    for tape, (_n, T, _s) in zip((nat, rim), GAMES):
        assert {x[4] for d in tape["decs"] for x in d["masses"]} == {T}
        assert {s[4] for d in tape["decs"] for s in d["samples"] if s[0] in ("angle_at", "loc_mass")} == {T}


def test_learner_scores_as_played_cpu(games):
    lp, terms = score([games[n][0] for n, _T, _s in GAMES], "cpu")
    report("cpu", TOL, games, *check(games, lp, terms, TOL))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_learner_scores_as_played_gpu(games):
    lp, terms = score([games[n][0] for n, _T, _s in GAMES], "cuda")
    report("cuda", TOL_GPU, games, *check(games, lp, terms, TOL_GPU))


def test_the_check_has_teeth(games):
    tape = games["rim"][0]
    bins = I.ANGLE_BINS
    unclamp = lambda v: ((2 + 0.5) / LG * (1 + 2 * I.LOC_MARGIN) - I.LOC_MARGIN if v == 0.0 else
                         (LG - 3 + 0.5) / LG * (1 + 2 * I.LOC_MARGIN) - I.LOC_MARGIN if v == 1.0 else v)

    def mutated(f):
        t = copy.deepcopy(tape)
        for d in t["decs"]:
            f(d)
        return t

    def t_one(d):
        d["masses"] = [(ci, pre, cells, legal, 1.0) for ci, pre, cells, legal, _T in d["masses"]]

    def click(d):
        d["angles"] = [(ci, unclamp(x), unclamp(y)) for ci, x, y in d["angles"]]

    def every_bin(d):
        d["masses"] = [(ci, pre, cells, np.packbits(np.ones((len(cells), bins), bool), axis=1), T) for ci, pre, cells, _l, T in d["masses"]]

    names = ("T 1 in the mass", "the click unclamped", "the mass over every bin")
    lp, _ = score([mutated(f) for f in (t_one, click, every_bin)], "cpu")
    moved = {nm: float(np.abs(x - tape["played"]).max()) for nm, x in zip(names, lp)}

    def unclamped(cells, mg):
        return torch.stack([((cells % LG).double() + 0.5) / LG * (1 + 2 * mg) - mg,
                            ((cells // LG).double() + 0.5) / LG * (1 + 2 * mg) - mg], 1).float()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(G, "_cell_points", unclamped)
        lp, _ = score([tape], "cpu")
    moved["the cell centres unclamped"] = float(np.abs(lp[0] - tape["played"]).max())
    print("\nmoved by: " + ", ".join(f"{k} {v:.3g}" for k, v in moved.items()))
    for k, v in moved.items():
        assert v > 1e-3, f"{k}: the check does not see it ({v:.3g})"
