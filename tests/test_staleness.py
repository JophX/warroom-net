"""The staleness cap of the rolling learner (DESIGN_NOTES 2 Nov, Part B item 3; bot/gpu_learner.py GpuLearner._cap, lag, _mark,
_is_stats) on synthetic tapes, CPU only: no game, no file from a run.

(a) Games within the cap (lag 0, 1, 2 and one without a version): score(), the pass-2 gradients and update() (its stats and every
    parameter after it) are bit-for-bit those of the learner before the cap (git 3fd0ded), with the default flags and with UPGO, the V_P
    advantage, minibatches, --gpu-mb 2 and --kl-in-loss 0. The tape code (record_rows, Recorder) is pinned by transport.tape_code_md5
    (TAPE_MD5): the cap left it alone; 6e17ca4 changed it on purpose (angle_loc models), so the pin is that commit's.
(b) Games over the cap (lag 3, 4, 5) in the same batch: no entry in score(), no tape, their prefetch cancelled; the games kept are learned
    exactly as the learner before the cap learns that subset alone (so a dropped game is in no loss term, the value heads included), and
    the --check rescore skips them. The lag counts policy updates only (value-only, all-dropped and skipped iterations do not age a game),
    also across a restart from last.pt.
(c) The importance weights logged are exp(log-probability under the current weights - 'played', the behaviour log-probability on the
    tape): another imitation reference changes nothing, 'played' + d scales them by exp(-d), a game played with the current weights has
    weight 1; in the loss the ratio reads 'old' (= played), and the reference enters the KL term only.

    python tests/test_staleness.py      (or: python -m pytest tests/test_staleness.py)
"""
from __future__ import annotations

import atexit
import concurrent.futures as cf
import copy
import importlib.util
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")

from bot import gpu_learner as G  # noqa: E402
from bot import online as O  # noqa: E402
from bot.imitate import DELAY_BINS, LOC_GRID, MAP_GRID, TEMPLATE, E, Net, S, T, mlp  # noqa: E402

BEFORE = "8d612d42ddd40a9a77f61e0f3057b89e2519fb95"      # bot/gpu_learner.py before the cap (the blob of commit 3fd0ded; a blob id survives a rebase)
# transport.tape_code_md5() (record_rows + Recorder source) as of 6e17ca4, which changed the tape code on purpose: the kinds
# angle_at and loc_mass, Recorder._cells_by_rotation_mass / _angle_point and begin's angles and masses (angle_loc models)
TAPE_MD5 = "2e3fd2d8035805bda866e66debc47128"
CFG = dict(n_tmpl=8, n_upg=4, d=32, layers=1, heads=2, memory=True, pointer=True)
IT = 10                 # the learner's iteration in (a) and (b): its weights are version 10 (= after update 9)
CONFIG2 = dict(upgo=1.0, adv_critic="p", minibatch=3, gpu_mb=2, kl_in_loss=0)
_FX: dict = {}
REPORT: list = []


# ---------------------------------------------------------------- synthetic weights, tapes, metas

def _weights(seed: int, base: dict | None = None, scale: float = 0.02) -> dict:
    """A small Net + value head; with base: base + scale * noise (one 'version' of the weights)."""
    torch.manual_seed(seed)
    net, value = Net(**CFG), mlp(CFG["d"], CFG["d"], 1)
    if base is not None:
        net.load_state_dict(base["state"])
        value.load_state_dict(base["value"])
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in list(net.parameters()) + list(value.parameters()):
                if p.requires_grad:
                    p.add_(scale * torch.randn(p.shape, generator=g))
    sd = lambda m: {k: v.detach().clone() for k, v in m.state_dict().items()}
    return {"cfg": dict(CFG), "state": sd(net), "value": sd(value)}


def _mask(rng, dim: int, a: int, p: float = 0.6):
    m = rng.random(dim) < p
    m[a] = True
    return None if m.all() else m


def _dec(rng, n: int) -> dict:
    """One decision as Recorder writes it: the encoder input, the heads calls, every draw (head, call, mask, choice, temperature, size)."""
    ent = rng.normal(0.0, 1.0, (n, S.ENTITY_FLOATS)).astype(np.float32)
    ent[:, E("template")] = rng.integers(0, CFG["n_tmpl"], n)
    ent[:, E("relation")] = rng.integers(0, 4, n)
    ent[:, E("x")], ent[:, E("y")] = rng.random(n), rng.random(n)
    ent[:, E("antimask")] = rng.integers(0, 16, n)
    sc = rng.normal(0.0, 1.0, S.SCALARS).astype(np.float32)
    sc[S.SCALAR.index("faction")], sc[S.SCALAR.index("enemy_faction")] = rng.integers(0, 40, 2)
    enc = {"ent": ent, "valid": np.ones(n, bool), "umask": rng.random(n) < 0.5, "scalars": sc,
           "planes": rng.integers(0, 256, (S.PLANES, MAP_GRID, MAP_GRID), dtype=np.uint8), "prev": np.array(rng.integers(0, T + 1), np.int64),
           "gap": np.array(rng.random() * 5.0, np.float32), "won": np.array(rng.integers(0, 2), np.int64)}
    typ = int(rng.integers(0, T))
    samples, calls = [("type", -1, _mask(rng, T, typ), typ, 0.8, T)], []
    nd, nt, nu, L2 = len(DELAY_BINS), CFG["n_tmpl"], CFG["n_upg"], LOC_GRID ** 2
    for ci in range(int(rng.integers(1, 3))):
        tmpl = int(rng.integers(0, nt)) if typ in TEMPLATE else -1
        hot = sorted(int(x) for x in rng.choice(n, size=int(rng.integers(0, min(3, n) + 1)), replace=False))
        calls.append((typ, tmpl, hot, None, True))
        samples.append(("delay", ci, None, int(rng.integers(0, nd)), 0.8, nd))
        if rng.random() < 0.5:
            x = int(rng.integers(0, nt))
            samples.append(("tmpl", ci, _mask(rng, nt, x), x, 0.8, nt))
        if rng.random() < 0.3:
            samples.append(("upg", ci, None, int(rng.integers(0, nu)), 0.8, nu))
        if rng.random() < 0.5:
            x = int(rng.integers(0, n))
            samples.append(("target", ci, _mask(rng, n, x), x, 0.8, n))
        if rng.random() < 0.2:
            x = int(rng.integers(0, L2))
            samples.append(("loc", ci, _mask(rng, L2, x, 0.3), x, 0.8, L2))
    if rng.random() < 0.2:
        samples.append(("uniform", -1, None, 0, 0.8, 5))
    units = None
    if rng.random() < 0.5:      # the unit pointer: rows in ascending order, then END
        umk = rng.random(n) < 0.6
        umk[0] = True
        ok = np.flatnonzero(umk)
        rows = sorted(int(x) for x in rng.choice(ok, size=int(rng.integers(1, min(4, len(ok)) + 1)), replace=False))
        units = (0, umk, rows, [], 0.8, 32)
    return {"enc": enc, "calls": calls, "subs": [], "samples": samples, "units": units}


def _game(seed: int, path: str, n: int, won, init: bool) -> dict:
    rng = np.random.default_rng(seed)
    decs = [_dec(rng, int(rng.integers(3, 13))) for _ in range(n)]
    reward = np.zeros(n, np.float32)
    reward[-1] = 1.0 if won is True else -1.0      # a time-out is -1 (--timeout-reward)
    st = (rng.normal(0, 0.1, CFG["d"]).astype(np.float32), rng.normal(0, 0.1, CFG["d"]).astype(np.float32)) if init else None
    return {"path": path, "decs": decs, "played": np.zeros(n), "reward": reward, "init": st, "f": np.cumsum(rng.integers(30, 900, n)).astype(np.int64),
            "rows": n, "rec_s": 0.0, "src": "remote", "load_s": 0.0}


def _meta(t: dict, v, won, g: int) -> dict:
    """A rolling game's result as roll._child writes it (the fields the learner reads): its version v, level, AI, samples, length, times."""
    length = float(t["f"][-1]) / 60.0 + 1.0
    smp = lambda s: [[float(x), 3.0 + s, 5.0 + s, 1000.0 + 10.0 * x, 50.0 * x] for x in np.arange(0.0, length, 30.0)]
    return {"path": t["path"], "v": v, "md5": None, "level": ("medium_nocheat+oil", "hard_nocheat+oil")[g % 2], "ai": {"no_cheat": True, "oil": True},
            "max_s": 2400, "length_s": length, "won": won, "t_start": 1000.0 + g, "t_done": 1000.0 + g + 7.0 * length, "g": g, "host": "i",
            "samples": {"bot": smp(0), "foe": smp(1)}}


def _games(specs: list, g0: int, wmap: dict):
    """specs: (v, won, init state, decisions) per game. 'played' = the log-probability under the weights wmap[v], one game at a time, as
    the actor recorded it (a game without a version: version IT - 1's weights)."""
    f = _FX
    tapes, metas = [], []
    for j, (v, won, init, n) in enumerate(specs):
        g = g0 + j
        t = _game(1000 + g, os.path.join(f["run"], "roll_in", f"g{g}.pkl"), n, won, init)
        net, value = G._net(wmap[IT - 1 if v is None else v], f["scorer"].dev)
        t["played"] = np.asarray(f["scorer"]._pass1(net, value, [t], False)[0][0], np.float64)
        tapes.append(t)
        metas.append(_meta(t, v, won, g))
    return tapes, metas


def _args(model: str, **kw):
    a = O.build_parser().parse_args(["train", "--run", _FX["run"], "--map", "m", "--map-name", "mn", "--model", model, "--chunk", "8",
                                     "--lr", "1e-3", "--value-lr", "1e-3"])
    a.value_only, a.it = False, IT
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def fx() -> dict:
    if "ver" in _FX:
        return _FX
    tmp = tempfile.mkdtemp(prefix="test_staleness_")
    atexit.register(shutil.rmtree, tmp, True)
    run = os.path.join(tmp, "run")
    os.makedirs(os.path.join(run, "ckpts"))
    _FX.update(tmp=tmp, run=run, ref=os.path.join(tmp, "ref.pt"), ref2=os.path.join(tmp, "ref2.pt"))
    ref = _weights(1)
    torch.save(ref, _FX["ref"])                 # the imitation model: the KL anchor
    torch.save(_weights(2), _FX["ref2"])        # another one (c)
    ver = {v: _weights(100 + v, ref) for v in range(IT - 5, IT + 1)}
    for v, w in ver.items():                    # the bytes the actors loaded (roll.load_played: the replay check)
        torch.save({**w, "iter": v - 1}, os.path.join(run, "ckpts", f"v{v:04d}.pt"))
    _FX["ver"] = ver
    _FX["ck"] = {**ver[IT], "iter": IT - 1}     # the learner at iteration IT: version IT, no optimizer state yet
    _FX["scorer"] = G.GpuLearner(_args(_FX["ref"]), dict(_FX["ck"]))
    # V_L and V_P as a last.pt carries them: built without them, each learner warm-starts its own with a random p_in (the outputs equal V_f,
    # the gradients do not), and two learners could not be compared
    ck0 = _FX["scorer"].checkpoint(_FX["scorer"].cfg, IT - 1)
    _FX["ck"].update({k: ck0[k] for k in ("value_l", "value_p", "priv_spec")})
    # (a): five games within the cap; (b) adds three over it (lag 3, 4, 5), interleaved
    _FX["tapes_a"], _FX["metas_a"] = _games([(IT, True, False, 17), (IT - 1, False, True, 12), (IT - 2, None, False, 20), (None, False, False, 9),
                                             (IT, False, False, 14)], 100, ver)
    _FX["tapes_x"], _FX["metas_x"] = _games([(IT - 3, True, False, 11), (IT - 4, False, False, 10), (IT - 5, None, False, 13)], 200, ver)
    return _FX


# ---------------------------------------------------------------- helpers

def _old():
    """bot/gpu_learner.py as it was before the cap, imported under another name (it shares bot.online, bot.imitate, bot.priv)."""
    if "old" not in _FX:
        _FX["old"] = None
        try:
            src = subprocess.run(["git", "-C", ROOT, "cat-file", "blob", BEFORE], capture_output=True, check=True).stdout.decode("utf-8")
            d = os.path.join(fx()["tmp"], "before")
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, "gpu_learner_before.py")
            with open(p, "w", encoding="utf-8", newline="") as f:
                f.write(src)
            spec = importlib.util.spec_from_file_location("gpu_learner_before", p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["gpu_learner_before"] = mod      # inspect.getsource finds a class's file through sys.modules
            saved = list(sys.path)
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.path[:] = saved      # it puts its own parent folder first
            _FX["old"] = mod
        except (OSError, subprocess.CalledProcessError) as e:
            _FX["old_err"] = repr(e)
    if _FX["old"] is None:
        import pytest
        pytest.skip(f"no learner from before the cap: git cat-file blob {BEFORE} failed ({_FX.get('old_err')})")
    return _FX["old"]


def _inject(mod, tapes) -> None:
    """The tapes as bot.transport / roll.RollPool leave them: built, in PRE."""
    for t in tapes:
        fut = cf.Future()
        fut.set_result(copy.deepcopy(t))
        mod.PRE[t["path"]] = fut


def _no_rebuild(paths, *a, **k):
    assert not paths, f"a tape was built from a game file: {paths}"      # GpuLearner.tape calls it with [] when every tape is ready
    return []


def _score(L, mod, paths, metas=None) -> dict:
    """L.score with record_all patched to fail: every tape must come from PRE or L.tapes, never from a game file."""
    saved = mod.record_all
    mod.record_all = _no_rebuild
    try:
        return L.score(paths, metas)
    finally:
        mod.record_all = saved


def _cut(scored: dict, metas: list) -> None:
    for k, s in scored.items():      # as online.train
        s["cut"] = metas[k]["won"] is None and metas[k]["length_s"] is None


def _items(L, scored: dict, seed: int = 0, old_shift: float = 0.0, lref_shift: float = 0.0) -> list:
    """Pass-2 chunks as update()'s make_items builds them, with fixed random advantages and returns."""
    rng = np.random.default_rng(seed)
    out = []
    for s in scored.values():
        for path, seg, n0, cnt, snap in s["chunks"]:
            sl = slice(n0, n0 + cnt)
            r = lambda: rng.normal(0.0, 1.0, cnt).astype(np.float32)
            it_ = {"path": path, "seg": seg, "n0": n0, "cnt": cnt, "state": snap, "old": s["played"][sl] + old_shift, "adv": r(), "R_f": r(),
                   "upgo": r(), "lref": s["lref"][sl] + lref_shift, "Ks": np.ones(cnt, np.float32)}
            if L.use_priv:
                tp = L.tapes[path]
                it_.update(R_l=r(), R_p=r(), pl=tp["priv_l"][sl], pp=tp["priv_p"][sl], pmask=np.ones(cnt, np.float32))
            out.append(it_)
    return out


def _grad(L, items: list, part: str = "all", mb: int = 1):
    L.opt.zero_grad(set_to_none=True)
    n, st = L.chunk_loss(items, mb, part)
    g = L._flat(L.pp + L.vp + L.qp).clone()
    L.opt.zero_grad(set_to_none=True)
    return g, dict(st), n


def _same_scored(new: dict, old: dict, keymap: dict) -> None:
    assert sorted(new) == sorted(keymap), (sorted(new), sorted(keymap))
    for kn, ko in keymap.items():
        x, y = new[kn], old[ko]
        assert set(x) == set(y), set(x) ^ set(y)
        for key in x:
            if key == "chunks":
                assert len(x[key]) == len(y[key])
                for c1, c2 in zip(x[key], y[key]):
                    assert c1[:4] == c2[:4] and (c1[4] is None) == (c2[4] is None), (c1[:4], c2[:4])
                    if c1[4] is not None:
                        assert all(torch.equal(p, q) for p, q in zip(c1[4], c2[4])), ("chunk state", c1[:4])
            elif isinstance(x[key], np.ndarray):
                assert x[key].dtype == y[key].dtype and np.array_equal(x[key], y[key]), (kn, key)
            else:
                assert x[key] == y[key], (kn, key, x[key], y[key])


def _same_stats(new: dict, old: dict) -> None:
    """update()'s stats; the timings (*_s) aside, and the new is_* keys (c)."""
    ko = {k for k in old if not k.endswith("_s")}
    kn = {k for k in new if not k.endswith("_s") and not k.startswith("is_")}
    assert kn == ko, kn ^ ko
    bad = {k: (new[k], old[k]) for k in ko if new[k] != old[k]}
    assert not bad, bad


def _params(L) -> dict:
    out = {}
    for name in ("net", "value", "value_l", "value_p"):
        m = getattr(L, name)
        if m is not None:
            out.update({f"{name}.{k}": v.detach().clone() for k, v in m.state_dict().items()})
    return out


def _same_params(L1, L2) -> int:
    p1, p2 = _params(L1), _params(L2)
    assert p1.keys() == p2.keys()
    bad = [k for k in p1 if not torch.equal(p1[k], p2[k])]
    assert not bad, bad[:5]
    return len(p1)


def _moved(L, ck: dict) -> tuple:
    net = max(float((v.float() - ck["state"][k].float()).abs().max()) for k, v in L.net.state_dict().items())
    val = max(float((v - ck["value"][k]).abs().max()) for k, v in L.value.state_dict().items())
    return net, val


def _later(fut, tape, s: float = 60.0) -> None:
    """A hang guard: a prefetch the learner wrongly waited for would complete after s seconds (and the test fail, not hang)."""
    def go():
        try:
            fut.set_result(tape)
        except cf.InvalidStateError:      # cancelled, as it should be
            pass
    th = threading.Timer(s, go)
    th.daemon = True
    th.start()


# ---------------------------------------------------------------- (a) games within the cap: as before, bit for bit

def _pair(kw: dict, tag: str) -> dict:
    if tag in _FX:
        return _FX[tag]
    f, OLD = fx(), _old()
    paths, metas = [t["path"] for t in f["tapes_a"]], f["metas_a"]
    a_o, a_n = _args(f["ref"], **kw), _args(f["ref"], **kw)
    Lo, Ln = OLD.GpuLearner(a_o, dict(f["ck"])), G.GpuLearner(a_n, dict(f["ck"]))
    _inject(OLD, f["tapes_a"])
    so = _score(Lo, OLD, paths, metas)
    _inject(G, f["tapes_a"])
    sn = _score(Ln, G, paths, metas)
    _same_scored(sn, so, {k: k for k in so})
    mb = getattr(a_n, "gpu_mb", 1)
    go, sto, n_o = _grad(Lo, _items(Lo, so), "all", mb)
    gn, stn, n_n = _grad(Ln, _items(Ln, sn), "all", mb)
    assert torch.equal(go, gn) and sto == stn and n_o == n_n, (float((go - gn).abs().max()), sto, stn)
    so0 = {k: dict(s) for k, s in so.items()}
    _cut(so, metas)
    _cut(sn, metas)
    uo = Lo.update(so, IT, a_o, dict(enumerate(paths)))
    un = Ln.update(sn, IT, a_n, dict(enumerate(paths)))
    _same_stats(un, uo)
    n_t = _same_params(Ln, Lo)
    moved = _moved(Ln, f["ck"])
    assert moved[0] > 0 and moved[1] > 0, moved      # the update did move both, so "identical" is not vacuous
    assert Ln.roll_stats["stale_dropped"] == 0 and Ln.roll_stats["lag_hist"] == {"0": 2, "1": 1, "2": 1} and Ln.roll_stats["lag_unknown"] == 1
    _FX[tag] = dict(Lo=Lo, Ln=Ln, so=so, so0=so0, sn=sn, uo=uo, un=un, paths=paths)
    REPORT.append(f"(a) {tag}: {len(sn)} games (lag 0, 0, 1, 2, none), {sum(len(s['lp']) for s in sn.values())} decisions: score() identical "
                  f"(lp, lref, v, v_l, v_p, chunk states, check); pass-2 gradient over {gn.numel()} parameters max|diff| "
                  f"{float((go - gn).abs().max())}; update() stats identical (steps {un['steps']}, pg {un['pg']}, clip {un['clip']}, kl_old {un['kl_old']}); "
                  f"{n_t} tensors identical after the update (policy moved by up to {moved[0]:.2e}, V_f by {moved[1]:.2e})")
    return _FX[tag]


def test_a_fresh_identical_to_before_default_flags():
    _pair({}, "a_default")


def test_a_fresh_identical_to_before_upgo_vp_minibatch():
    _pair(CONFIG2, "a_config2")


def test_a_tape_code_unchanged():
    # Pinned to the tape code of 6e17ca4 (an intended change: angle_loc kinds, see TAPE_MD5), no longer to the source of 3fd0ded
    # (BEFORE). The PC takes a host's tape only when the host's md5 equals its own (transport.load_tape_or_build), else rebuilds it.
    from bot import transport
    got = transport.tape_code_md5()
    assert got == TAPE_MD5, (f"record_rows + Recorder changed: tape_code_md5 {got}, pinned {TAPE_MD5} (6e17ca4). Hosts on other "
                             "code ship tapes the PC rejects (rebuilt here); if intended, deploy bot/gpu_learner.py and re-pin TAPE_MD5")
    REPORT.append(f"(a) record_rows + Recorder source as pinned at 6e17ca4 (transport.tape_code_md5 {TAPE_MD5})")


# ---------------------------------------------------------------- (b) games over the cap: excluded

def _b() -> dict:
    if "b" in _FX:
        return _FX["b"]
    f, OLD, A = fx(), _old(), _pair({}, "a_default")
    ta, tx = f["tapes_a"], f["tapes_x"]
    tapes = [ta[0], tx[0], ta[1], tx[1], ta[2], ta[3], tx[2], ta[4]]
    metas = [f["metas_a"][0], f["metas_x"][0], f["metas_a"][1], f["metas_x"][1], f["metas_a"][2], f["metas_a"][3], f["metas_x"][2], f["metas_a"][4]]
    paths = [t["path"] for t in tapes]
    keep, drop = [0, 2, 4, 5, 7], [1, 3, 6]
    a = _args(f["ref"])      # no max_staleness: the default MAX_STALENESS = 2, as online.py without the flag
    assert getattr(a, "max_staleness", G.MAX_STALENESS) == 2
    L = G.GpuLearner(a, dict(f["ck"]))
    _inject(G, [tapes[k] for k in keep])
    futs = [cf.Future() for _ in drop]                 # the dropped games' prefetch: built, queued, being built
    futs[0].set_result(copy.deepcopy(tapes[drop[0]]))
    futs[2].set_running_or_notify_cancel()
    for fut, k in zip(futs, drop):
        G.PRE[paths[k]] = fut
        if not fut.done():
            _later(fut, copy.deepcopy(tapes[k]))
    t0 = time.time()
    out = _score(L, G, paths, metas)
    wait = time.time() - t0
    assert wait < 30.0, f"score took {wait:.1f} s: it waited for a dropped game's prefetch (completed after 60 s)"
    assert sorted(out) == keep, sorted(out)
    _same_scored(out, A["so0"], {k: j for j, k in enumerate(keep)})      # the old learner on the five kept games alone
    dropped = {paths[k] for k in drop}
    assert L.dropped == dropped and not dropped & set(L.tapes) and not dropped & set(G.PRE)
    assert futs[1].cancelled() and not futs[2].cancelled()
    rs = L.roll_stats
    summ = lambda ks: {"n": len(ks), "wln": [sum(metas[k]["won"] is True for k in ks), sum(metas[k]["won"] is False for k in ks), sum(metas[k]["won"] is None for k in ks)],
                       "len_med": round(float(np.median([metas[k]["length_s"] for k in ks])), 1),
                       "wall_med": round(float(np.median([metas[k]["t_done"] - metas[k]["t_start"] for k in ks])), 1)}
    want = {"max_staleness": 2, "lag_hist": {"0": 2, "1": 1, "2": 1, "3": 1, "4": 1, "5": 1}, "lag_unknown": 1, "stale_dropped": 3,
            "stale_prefetch": {"built": 1, "cancelled": 1, "running": 1}, "stale_drop": summ(drop), "stale_keep": summ(keep)}
    assert {k: rs[k] for k in want} == want, {k: rs.get(k) for k in want}
    assert L.lag_of == {paths[k]: IT - metas[k]["v"] for k in keep if metas[k]["v"] is not None}
    _cut(out, metas)
    ub = L.update(out, IT, a, dict(enumerate(paths)))
    _same_stats(ub, A["uo"])                                                   # = the old learner on the kept games alone
    assert {k: v for k, v in ub.items() if k.startswith("is_")} == {k: v for k, v in A["un"].items() if k.startswith("is_")}
    n_t = _same_params(L, A["Lo"])                                            # so the dropped games moved nothing, value heads included
    assert ub["chunks"] == sum(len(out[k]["chunks"]) for k in keep)
    assert IT not in L.no_pol_update and L._last_it == IT
    # online.train's --check rescore after the update: the games learned only, from the tapes in memory
    after_n = _score(L, G, paths)
    after_o = _score(A["Lo"], OLD, A["paths"])
    assert sorted(after_n) == keep
    for j, k in enumerate(keep):
        assert np.array_equal(after_n[k]["lp"], after_o[j]["lp"])
    assert IT not in L.no_pol_update
    _FX["b"] = dict(L=L, out=out, ub=ub, paths=paths, metas=metas)
    REPORT.append(f"(b) cap 2 at iteration {IT}: lag_hist {rs['lag_hist']}, lag_unknown 1, stale_dropped {rs['stale_dropped']}, "
                  f"stale_prefetch {rs['stale_prefetch']}; score() keys {sorted(out)} (dropped {drop}); no tape, not in PRE; "
                  f"score waited {wait:.2f} s; stale_drop {rs['stale_drop']}, stale_keep {rs['stale_keep']}")
    REPORT.append(f"(b) the 5 kept games: score(), update() stats and all {n_t} tensors after the update identical to the learner before the "
                  f"cap run on those 5 alone; --check rescore: keys {sorted(after_n)}, lp identical, no tape rebuilt")
    return _FX["b"]


def test_b_over_cap_excluded():
    _b()


def test_b_lag_counts_policy_updates_only():
    f, B = fx(), _b()
    L, a = B["L"], B["L"].a
    # iteration 11: every game over the cap (lag 3, 4): nothing scored, so online.train calls no update: 11 left the policy as it was
    a.it = 11
    t11, m11 = _games([(IT - 2, False, False, 6), (IT - 3, True, False, 6)], 300, f["ver"])
    _inject(G, t11)
    assert _score(L, G, [t["path"] for t in t11], m11) == {}
    assert L.roll_stats["stale_dropped"] == 2 and L.roll_stats["lag_hist"] == {"3": 1, "4": 1} and 11 in L.no_pol_update
    # iteration 12: skipped (too few games came back: online.train calls neither score nor update)
    # iteration 13: version 11 = the weights after update 10, the current policy (11 and 12 did not move it)
    a.it = 13
    w = {11: L.checkpoint(L.cfg, 10), 10: f["ver"][10], 9: f["ver"][9], 8: f["ver"][8]}
    t13, m13 = _games([(11, True, False, 9), (10, False, False, 10), (9, None, False, 8), (8, False, False, 7)], 400, w)
    _inject(G, t13)
    p13 = [t["path"] for t in t13]
    out = _score(L, G, p13, m13)
    assert sorted(out) == [0, 1, 2], sorted(out)
    assert L.roll_stats["lag_hist"] == {"0": 1, "1": 1, "2": 1, "3": 1}      # roll.py's it - v: 2, 3, 4, 5 (it would drop three of four)
    assert {11, 12, 13} <= L.no_pol_update
    # a value-only update (the critic warm-up) leaves the policy as it was: 13 stays a no-update iteration
    pol0 = {k: v.clone() for k, v in L.net.state_dict().items()}
    val0 = {k: v.clone() for k, v in L.value.state_dict().items()}
    a.value_only = True
    _cut(out, m13)
    st = L.update(out, 13, a, dict(enumerate(p13)))
    a.value_only = False
    assert st["steps"] > 0 and 13 in L.no_pol_update
    assert all(torch.equal(pol0[k], v) for k, v in L.net.state_dict().items())
    assert any(not torch.equal(val0[k], v) for k, v in L.value.state_dict().items())
    g0 = st["is_by_lag"]["0"]
    assert abs(g0["mean"] - 1.0) < 1e-4 and abs(g0["max"] - 1.0) < 1e-4, g0      # version 11 is the current policy: weight 1
    lags = [L.lag(14, v) for v in (13, 12, 11, 10, 9, 8)]
    assert lags == [0, 0, 0, 1, 2, 3], lags
    # last.pt carries it: a restart computes the same lags
    ck = L.checkpoint(L.cfg, 13)
    assert ck["no_pol_update"] == [11, 12, 13] and ck["scored_it"] == 13 and ck["iter"] == 13
    L2 = G.GpuLearner(_args(f["ref"]), ck)
    assert L2.no_pol_update == {11, 12, 13} and L2._last_it == 13 and [L2.lag(14, v) for v in (13, 12, 11, 10, 9, 8)] == lags
    L2._mark(12)                                       # an iteration scored before is left as it is
    assert L2.no_pol_update == {11, 12, 13} and L2._last_it == 13
    # iteration 14 skipped, the run stopped at its end and restarted: 14 is still counted as no update
    ck14 = L2.checkpoint(L2.cfg, 14)
    L3 = G.GpuLearner(_args(f["ref"]), ck14)
    assert L3._last_it == 13
    assert [L3.lag(15, 14), L3.lag(15, 10)] == [0, 1]      # before iteration 15's score() (roll.py's take): the lags score() will see
    L3._mark(15)
    assert L3.no_pol_update == {11, 12, 13, 14, 15} and [L3.lag(15, 14), L3.lag(15, 10)] == [0, 1]
    # a last.pt from before the cap (no such keys): every iteration counts as an update, the lag is roll.py's it - v
    L4 = G.GpuLearner(_args(f["ref"]), {k: v for k, v in ck.items() if k not in ("no_pol_update", "scored_it")})
    assert L4.no_pol_update == set() and L4._last_it == 13 and L4.lag(14, 10) == 4
    # a fresh start (the imitation model, no iter; online.train's it0 = 0)
    L5 = G.GpuLearner(_args(f["ref"]), dict(f["ver"][IT]))
    assert L5._last_it == -1
    L5._mark(0)
    assert L5.no_pol_update == {0} and L5.lag(1, 0) == 0
    # an update whose games score() did not score this iteration (iteration 14 skipped, 15 updated): 14 moved nothing, 15 did
    st15 = L.update(out, 15, a, dict(enumerate(p13)))
    assert st15["steps"] > 0 and L._last_it == 15 and 14 in L.no_pol_update and 15 not in L.no_pol_update
    assert [L.lag(16, v) for v in (16, 15, 14, 13, 12, 11, 10)] == [0, 1, 1, 1, 1, 1, 2]
    REPORT.append(f"(b) lag = updates that moved the policy: it11 all dropped -> no update; it12 skipped; it13 lag_hist {{'0': 1, '1': 1, '2': 1, '3': 1}} "
                  f"(roll.py it - v 2, 3, 4, 5); it13 value-only: policy bit-for-bit unchanged, lag-0 weight mean {g0['mean']} max {g0['max']}; "
                  f"lag(14, v=13..8) {lags}; same after a restart (no_pol_update {ck['no_pol_update']}, scored_it 13), "
                  f"a skipped it14 survives a restart and counts before it15's score(); an old last.pt gives it - v; "
                  f"an update with no score() of its own marks the gap (lag(16, v=16..10) [0, 1, 1, 1, 1, 1, 2])")


def test_b_cap_rule():
    f = fx()
    L = G.GpuLearner(_args(f["ref"]), dict(f["ck"]))
    metas = [{"path": f"p{j}", "v": v, "won": None, "length_s": 100.0} for j, v in enumerate([IT, IT - 2, IT - 3, None, IT + 1])]
    paths = [m["path"] for m in metas]
    got = {}
    for cap in (-1, 0, 2, 3):
        L.a.max_staleness = cap
        got[cap] = L._cap(IT, paths, metas)
        assert L.roll_stats["lag_unknown"] == 2 and L.roll_stats["max_staleness"] == cap      # no version, and one newer than the learner's
    assert got == {-1: [0, 1, 2, 3, 4], 0: [0, 3, 4], 2: [0, 1, 3, 4], 3: [0, 1, 2, 3, 4]}, got
    assert L.lag(IT, IT + 1) is None and L.lag(IT, None) is None and L.lag(None, IT) is None
    assert G.MAX_STALENESS == 2
    REPORT.append(f"(b) cap rule, lags [0, 2, 3, none, newer]: kept {got} (-1 = off); MAX_STALENESS {G.MAX_STALENESS}")


# ---------------------------------------------------------------- (c) importance weights: played on the tape v the current policy

def _c() -> dict:
    if "c" in _FX:
        return _FX["c"]
    f = fx()
    paths, metas = [t["path"] for t in f["tapes_a"]], f["metas_a"]
    L1, L2 = G.GpuLearner(_args(f["ref"]), dict(f["ck"])), G.GpuLearner(_args(f["ref2"]), dict(f["ck"]))
    _inject(G, f["tapes_a"])
    s1 = _score(L1, G, paths, metas)
    _inject(G, f["tapes_a"])
    s2 = _score(L2, G, paths, metas)
    _FX["c"] = dict(L1=L1, L2=L2, s1=s1, s2=s2, paths=paths, metas=metas)
    return _FX["c"]


def test_c_is_weights_from_played_not_reference():
    C = _c()
    L1, L2, s1, s2 = C["L1"], C["L2"], C["s1"], C["s2"]
    pd = dict(enumerate(C["paths"]))
    i1, i2 = L1._is_stats(s1, L1.a, pd), L2._is_stats(s2, L2.a, pd)
    x = np.exp(np.concatenate([np.asarray(s["lp"], np.float64) - s["played"] for s in s1.values()]))
    want = (round(float(x.mean()), 5), round(float(x.max()), 5), round(float((np.abs(x - 1.0) > L1.a.clip).mean()), 5))
    assert (i1["is_mean"], i1["is_max"], i1["is_clip0"]) == want, (i1, want)
    dref = max(float(np.abs(s1[k]["lref"] - s2[k]["lref"]).max()) for k in s1)
    assert dref > 1e-2 and all(np.array_equal(s1[k]["lp"], s2[k]["lp"]) for k in s1)
    assert i1 == i2                                    # another imitation reference: the same weights
    A = _pair({}, "a_default")
    assert {k: v for k, v in A["un"].items() if k.startswith("is_")} == i1      # what update() logged in (a)
    d = 0.1
    i3 = L1._is_stats({k: {**s, "played": s["played"] + d} for k, s in s1.items()}, L1.a, pd)
    assert abs(i3["is_mean"] - i1["is_mean"] * math.exp(-d)) < 2e-5 * max(1.0, i1["is_mean"]), (i3["is_mean"], i1["is_mean"])
    per = {k: float(np.abs(np.asarray(s1[k]["lp"], np.float64) - s1[k]["played"]).max()) for k in s1}
    for k, m in enumerate(C["metas"]):
        assert (per[k] < 1e-4) if m["v"] == IT else (per[k] > 1e-2), (k, m["v"], per[k])
    g0 = i1["is_by_lag"]["0"]
    assert abs(g0["mean"] - 1.0) < 1e-4 and abs(g0["max"] - 1.0) < 1e-4 and g0["clip0"] == 0.0, g0
    REPORT.append(f"(c) is_mean {i1['is_mean']} is_max {i1['is_max']} is_clip0 {i1['is_clip0']} = exp(lp - played) by hand; "
                  f"another reference (lref differs by up to {dref:.2f}): identical; played + {d}: is_mean {i3['is_mean']} = {i1['is_mean']} x e^-{d}; "
                  f"by lag {i1['is_by_lag']}; max|lp - played| per game {[f'{per[k]:.1e}' for k in sorted(per)]} (versions {[m['v'] for m in C['metas']]})")


def test_c_ratio_reads_old_not_reference():
    C = _c()
    L1, s1 = C["L1"], C["s1"]
    a = L1.a
    N = sum(len(s["lp"]) for s in s1.values())
    a.kl_in_loss = 0
    try:
        g0, st0, n0 = _grad(L1, _items(L1, s1), "policy")
        gr, str_, _ = _grad(L1, _items(L1, s1, lref_shift=0.7), "policy")
        go, sto, _ = _grad(L1, _items(L1, s1, old_shift=0.05), "policy")
        a.kl_in_loss = 1
        _, k0, _ = _grad(L1, _items(L1, s1), "policy")
        _, kr, _ = _grad(L1, _items(L1, s1, lref_shift=0.7), "policy")
    finally:
        a.kl_in_loss = 1
    assert torch.equal(g0, gr) and st0 == str_                       # the PPO term does not read the reference
    dg = float((g0 - go).abs().max())
    assert dg > 0 and st0["kl_old"] != sto["kl_old"]                  # it reads 'old' = played
    assert all(k0[x] == kr[x] for x in ("pg", "kl_old", "clip")) and k0["klterm"] != kr["klterm"]      # the reference: the KL term only
    want = -sum(float(np.sum(np.asarray(s["lp"], np.float64) - s["played"])) for s in s1.values())
    assert n0 == N and abs(st0["kl_old"] - want) < 1e-3, (st0["kl_old"], want)
    i1 = L1._is_stats(s1, a, dict(enumerate(C["paths"])))
    assert int(round(float(st0["clip"]))) == int(round(i1["is_clip0"] * N)), (st0["clip"], i1["is_clip0"] * N)
    REPORT.append(f"(c) chunk_loss: ratio = exp(lp - old), old = played: lref + 0.7 -> policy gradient identical (kl-in-loss 0), pg/kl_old/clip "
                  f"identical and klterm {k0['klterm']:.4f} -> {kr['klterm']:.4f} (kl-in-loss 1); old + 0.05 -> gradient differs by up to {dg:.2e}; "
                  f"kl_old {st0['kl_old']:.6f} v -sum(lp - played) {want:.6f} over {N} decisions; clipped at the start {int(round(float(st0['clip'])))} = is_clip0 x N")


TESTS = [test_a_fresh_identical_to_before_default_flags, test_a_fresh_identical_to_before_upgo_vp_minibatch, test_a_tape_code_unchanged,
         test_b_over_cap_excluded, test_b_lag_counts_policy_updates_only, test_b_cap_rule,
         test_c_is_weights_from_played_not_reference, test_c_ratio_reads_old_not_reference]


if __name__ == "__main__":
    t_all = time.time()
    bad = 0
    for fn in TESTS:
        t0 = time.time()
        n = len(REPORT)
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.time() - t0:.1f} s)", flush=True)
        except BaseException as e:      # pytest.skip raises a BaseException
            if type(e).__name__ == "Skipped":
                print(f"SKIP {fn.__name__}: {e}", flush=True)
                continue
            bad += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {fn.__name__}", flush=True)
        for line in REPORT[n:]:
            print("    " + line, flush=True)
    print(f"{len(TESTS) - bad} of {len(TESTS)} passed in {time.time() - t_all:.1f} s (torch {torch.__version__}, CPU)", flush=True)
    sys.exit(1 if bad else 0)
