"""actfast-1011 profiler: one bot.rl_actor game with timers around its parts (no change to the tree's code; wrappers only).

    ACTFAST_PROF_OUT=<json> [ACTFAST_CAPTURE=<pt>] [ACTFAST_SHADOW=1] python tools/actfast/prof_game.py <rl_actor args...>

Buckets (wall = perf_counter, cpu = this thread's CPU time):
  seat0       online.play's act closure for the main bot (everything it does per decision)
  pol_act     Scored.act inside it (masks + forward)
  net0        outermost Net method calls of the main bot's net (encode, remember, type_logits, heads, sub_at, angle_at*, unit_*)
  obsb0       imitate.observation_batch for the main bot
  rec         Segmenter.row (the tape replay through the stub recorder + segment emit)
  seat1       the opponent's act (league); net1 its net calls
  observe     env.observe (engine wait + parse); parse = bridge.parse_slot
  loop        everything else in the game loop (two_seats polling)
Children: the engine's CPU (utime+stime of descendant processes, sampled every 2 s).
ACTFAST_CAPTURE: every 3rd main-bot encode input batch is saved (torch.save list of dicts) for offline benchmarks.
ACTFAST_SHADOW=1 (an --int8 game): a float32 copy replays every decision's draws from the same LSTM state; logs lp_int8 - lp_fp32.
"""
import json
import os
import sys
import threading
import time

import torch

OUT = os.environ["ACTFAST_PROF_OUT"]
CAP = os.environ.get("ACTFAST_CAPTURE", "")
SHADOW = os.environ.get("ACTFAST_SHADOW", "") == "1"
T = {}
CTX = ["loop"]
DEPTH = [0]
CAPTURED = []
NCALL = [0]
SH = {"diff": [], "type_kl": [], "n": 0, "err": 0, "last_err": "", "s": None}
NETS = {}       # id(net) -> seat label


def add(k, w, c, n=1):
    t = T.setdefault(k, [0.0, 0.0, 0])
    t[0] += w
    t[1] += c
    t[2] += n


def timed(name, fn, ctx=None):
    def w(*a, **k):
        prev = CTX[0]
        if ctx:
            CTX[0] = ctx
        w0, c0 = time.perf_counter(), time.thread_time()
        try:
            return fn(*a, **k)
        finally:
            add(name, time.perf_counter() - w0, time.thread_time() - c0)
            CTX[0] = prev
    w.__wrapped_prof__ = fn
    return w


sys.path.insert(0, os.environ["PYTHONPATH"].split(":")[0])
from bot import imitate as I, online as O, segment as SG, bridge as B, eval_games as EG, rl_actor as RA  # noqa: E402

# the nets' compute: outermost calls only, by seat (the stub recorder's net is not a Net)
for m in ("encode", "remember", "type_logits", "heads", "sub_at", "angle_at", "angle_at_points", "unit_decode", "unit_teacher"):
    f0 = getattr(I.Net, m)

    def mk(f0, m):
        def w(self, *a, **k):
            if DEPTH[0]:
                return f0(self, *a, **k)
            DEPTH[0] += 1
            w0, c0 = time.perf_counter(), time.thread_time()
            try:
                if CAP and m == "encode" and CTX[0] == "seat0":
                    NCALL[0] += 1
                    if NCALL[0] % 3 == 0 and len(CAPTURED) < 400:
                        CAPTURED.append({kk: (v.detach().clone() if torch.is_tensor(v) else v) for kk, v in a[0].items()})
                return f0(self, *a, **k)
            finally:
                DEPTH[0] -= 1
                lab = "net0" if CTX[0] in ("seat0", "pol_act") else ("net1" if CTX[0] == "seat1" else "net_" + CTX[0])
                add(lab, time.perf_counter() - w0, time.thread_time() - c0)
                add(lab + "." + m, time.perf_counter() - w0, time.thread_time() - c0)
        return w
    setattr(I.Net, m, mk(f0, m))

_ob = I.observation_batch


def obsb(*a, **k):
    w0, c0 = time.perf_counter(), time.thread_time()
    try:
        return _ob(*a, **k)
    finally:
        add("obsb0" if CTX[0] in ("seat0", "pol_act") else "obsb_" + CTX[0], time.perf_counter() - w0, time.thread_time() - c0)


I.observation_batch = obsb

_sact = O.Scored.act


def sact(self, obs):
    if not SHADOW:
        return timed("pol_act", _sact, "seat0")(self, obs)
    st0 = self.state
    if SH["s"] is None:
        prev = CTX[0]
        CTX[0] = "shadow"
        try:
            # the float twin from the game's start (online.play takes the same snapshot for the recorder's start)
            kw = dict(PKW)
            SH["s"] = O.Scored(MODEL[0], **kw)
            O.restore(SH["s"], O.snapshot(self))
        except Exception as e:
            SH["err"] += 1
            SH["last_err"] = repr(e)[:300]
            SH["s"] = False
        finally:
            CTX[0] = prev
    out = timed("pol_act", _sact, "seat0")(self, obs)
    s = SH["s"]
    if s:
        w0 = time.perf_counter()
        prev = CTX[0]
        CTX[0] = "shadow"
        try:
            # same input state; the float twin's own books follow the same draws (replay_one), its state is overwritten each time
            # (the test run's LATEST never changes: no hot swap to follow)
            s.state = st0
            tr = list(self.trace)
            s.replay_one(obs, tr)
            if self.c is not None:
                SH["diff"].append(float(self.lp) - float(s.lp))
            SH["n"] += 1
        except Exception as e:
            SH["err"] += 1
            SH["last_err"] = repr(e)[:300]
        finally:
            CTX[0] = prev
            add("shadow", time.perf_counter() - w0, 0.0)
    return out


O.Scored.act = sact
PKW = {}
MODEL = [None]
_play = O.play


def play(job):
    a, model, g, path = job
    MODEL[0] = model
    hook = getattr(a, "seg_hook", None)
    if hook is not None:
        _row = hook.row
        hook.row = timed("rec", _row)
        _inst = getattr(hook, "install", None)

        def inst(pol):
            PKW.update(hook.kw)
            if _inst is not None:
                _inst(pol)
        hook.install = inst
    return _play(job)


O.play = play
_one = EG.one


def one(drill, out, tag, policy, *a, **k):
    pol2 = k.get("policy2")
    if pol2 is not None:
        k["policy2"] = timed("seat1", pol2, "seat1")
    return _one(drill, out, tag, timed("seat0", policy, "seat0"), *a, **k)


EG.one = one
O.one = one
for cls_name in ("Env", "TcpEnv"):
    cls = getattr(B, cls_name, None)
    if cls is not None:
        cls.observe = (lambda f0: (lambda self, *a, **k: timed("observe", f0)(self, *a, **k)))(cls.observe)
        cls.act = (lambda f0: (lambda self, *a, **k: timed("env_act", f0)(self, *a, **k)))(cls.act)
B.parse_slot = timed("parse", B.parse_slot)

# the engine's CPU: descendants of this process, sampled
KIDS = {}
STOP = [False]


def kids_cpu():
    tick = os.sysconf("SC_CLK_TCK")
    me = os.getpid()
    while not STOP[0]:
        try:
            pp = {}
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    with open(f"/proc/{d}/stat") as f:
                        s = f.read()
                    r = s[s.rindex(")") + 2:].split()
                    pp[int(d)] = (int(r[1]), s[s.index("(") + 1:s.rindex(")")], (int(r[11]) + int(r[12])) / tick)
                except (OSError, ValueError):
                    pass
            desc, frontier = set(), {me}
            while frontier:
                nxt = {p for p, v in pp.items() if v[0] in frontier and p not in desc}
                desc |= nxt
                frontier = nxt
            for p in desc:
                KIDS[p] = (pp[p][1], pp[p][2])
        except Exception:
            pass
        time.sleep(2.0)


th = threading.Thread(target=kids_cpu, daemon=True)
th.start()
t0w, t0c = time.perf_counter(), time.process_time()
rc = 1
try:
    rc = RA.main(sys.argv[1:])
finally:
    STOP[0] = True
    wall, cpu = time.perf_counter() - t0w, time.process_time() - t0c
    by = {}
    for p, (comm, c) in KIDS.items():
        by[comm] = by.get(comm, 0.0) + c
    import numpy as np
    d = np.asarray(SH["diff"], np.float64)
    res = {"wall": wall, "proc_cpu": cpu, "buckets": {k: {"wall": round(v[0], 3), "cpu": round(v[1], 3), "n": v[2]} for k, v in sorted(T.items())},
           "children_cpu": {k: round(v, 2) for k, v in by.items()}, "rc": rc,
           "shadow": {"n": SH["n"], "err": SH["err"], "last_err": SH["last_err"], "decisions": int(d.size),
                      "mean_lp_diff": float(d.mean()) if d.size else None, "mean_abs": float(np.abs(d).mean()) if d.size else None,
                      "p50_abs": float(np.percentile(np.abs(d), 50)) if d.size else None,
                      "p99_abs": float(np.percentile(np.abs(d), 99)) if d.size else None,
                      "rho_mean": float(np.exp(-d).mean()) if d.size else None}}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    if CAP and CAPTURED:
        torch.save(CAPTURED, CAP)
    print("actfast_prof:", json.dumps({k: res[k] for k in ("wall", "proc_cpu", "children_cpu")}), flush=True)
sys.exit(rc)
