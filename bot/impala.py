"""System 3's learner (docs/RL_PIPELINE.md): IMPALA on the PC's GPU (Espeholt et al. 2018, "IMPALA: Scalable Distributed Deep-RL with
Importance Weighted Actor-Learner Architectures", ICML, arXiv:1802.01561).

  actors (bot/rl_actor.py, one game per dispatcher task) -- segments of T decisions --> host spool -- ONE ssh stream per host
  (bot/stream.py) --> SegQueue (RAM, bounded by count and bytes) --> prefetch thread (decode, collate into pinned memory, copy on a side
  CUDA stream) --> learner step on whatever has arrived (V-trace) --> publish thread (a versioned checkpoint to every host at once,
  bot/broadcast.py, then LATEST.json) --> the actors hot-swap between segments (bot/segment.Segmenter)

Per step: a batch of up to --batch segments (never waiting for a straggler: at most --wait-s for the first one, then what is there),
in micro-batches of --mb segments (GPU memory), gradients summed, one AdamW step. Per segment:
  * the policy's memory starts from the LSTM state the actor stored at the segment's start (IMPALA; R2D2's stored state, Kapturowski et
    al. 2019) and steps with the Segmenter's stick flags (stick_lstm): a books_kept model (cfg hist "kept") does not advance its LSTM on a
    decision that sent nothing or that the game refused, which gpu_learner.forward's nn.LSTM over every decision does not reproduce
  * the imitation reference (the KL anchor) carries its own LSTM state from the episode's previous segment (as gpu_learner._pass1 does
    over a whole game); without it (the previous segment dropped, a restart) it starts from the actor's state, counted (ref_fallback)
  * V-trace targets and policy-gradient advantages (bot/vtrace.py, Sec. 4.1-4.2) with rho_bar = c_bar = 1, the semi-Markov discounts of
    online.gae (gamma^(dt/decision_s)); bootstrap from the value at the next segment's first decision, 0 after a terminal step (won, lost,
    timed out: the time-out is -1 like a loss, the rule), V(x_{n-1}) at a cut (engine death; online.gae's rule)
  * loss = -sum pg_adv * log pi  +  vc * 0.5 * sum (v_s - V)^2 (the critic on the detached core, as gpu_learner)  +  the KL-to-imitation
    term (online.kl_loss_term, its ratio rho * exp(lp - lp.detach()))  [+ c_U * UPGO (AlphaStar), off by default], / decisions
  * the plan pseudo-rewards (bot/plan_reward.py; AlphaStar, Vinyals et al. 2019, Methods: "separate value functions and losses are
    computed for each pseudo-reward"): per stream k (build order, built units, upgrades) its own critic V_k (an MLP on the detached core,
    like V), its own V-trace on the stream's rewards with the same rho and c, and its policy-gradient term weighted w_k (--pseudo-w,
    AlphaStar's 4 : 6 : 6 scaled by 1/16, so that a game won is always worth more than a game lost), on the decisions of games where the
    stream is active (segment header pseudo_on) only; no UPGO for them (detailed-architecture.txt: win-loss only)
Staleness: lag = learner SGD steps - the step of the weights the segment was played with (or frozen_until, the last step at which the
policy still equalled its model, when that is later: a critic-only warm-up's steps do not move the policy); a segment over --max-lag is
dropped (counted, consumed). Exactly once: a segment is acknowledged to its host only after a checkpoint that counts it as consumed is on disk (last.pt holds,
per host, the contiguous consumed watermark and the consumed ids above it); a restart resumes each stream at watermark + 1 and skips the ids
above it that were consumed. Nothing is lost (an unacked segment is re-sent), nothing is learned twice.

Real RL training (lr > 0 or value-lr > 0) needs explicit approval: refused without --approved "<approval note>".

  python -m bot.impala --run C:\\WarRoomBot\\rl\\smoke1 --model M.pt --hosts hostc,hostd,hosta,hostb --remote-run /scratch/user/rl/smoke1
      --tree /scratch/user/gate/trees/<sha12> --lr 0 --value-lr 0 --max-minutes 10      (through tools/train_local.py rl)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch import _VF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import broadcast as BC  # noqa: E402
from bot import netbudget as NB  # noqa: E402
from bot import gpu_learner as G  # noqa: E402
from bot import graph_enc as GE  # noqa: E402
from bot import learner_lock as LL  # noqa: E402
from bot import online as O  # noqa: E402
from bot import plan_reward as PR  # noqa: E402
from bot import segment as S  # noqa: E402
from bot.imitate import mlp  # noqa: E402
from bot import stream as ST  # noqa: E402
from bot import value_dump as VDUMP  # noqa: E402
from bot import vtrace as VT  # noqa: E402

HOST_PY = "/scratch/user/venv/bin/python3"
HOST_HOME = "/scratch/user"
# (6 Nov) the weights on the hosts: block 1's last two publishes failed in a Wi-Fi outage and every host played v2150 silently until
# the next block. A host that missed a publish is pushed the last published version again every PUBLISH_RETRY_S until it holds it; while
# one is more than PUB_ALARM_BEHIND publishes behind, HOST-WEIGHTS-STALE is raised in util_monitor's alerts.log; the end of a run
# publishes its last version, retried up to FINAL_PUBLISH_S
PUBLISH_RETRY_S, PUB_ALARM_BEHIND, FINAL_PUBLISH_S = 20.0, 2, 300.0
ALERTS = os.path.join(os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot"), "alerts.log")    # as bot/rl_actors.py, tools/util_monitor.py


# ======================================================================================================== bookkeeping
class Ledger:
    """Per host: the consumed sequence ids, as a contiguous watermark w (every seq <= w is consumed) plus the ids above it."""

    def __init__(self, saved: dict | None = None):
        self.lock = threading.Lock()
        self.w: dict = {}
        self.extra: dict = {}
        for h, x in (saved or {}).items():
            self.w[h] = int(x["w"])
            self.extra[h] = {int(s) for s in x.get("extra", [])}

    def consumed(self, host: str, seq: int) -> bool:
        with self.lock:
            return seq <= self.w.get(host, 0) or seq in self.extra.get(host, ())

    def mark(self, host: str, seq: int) -> None:
        with self.lock:
            w = self.w.get(host, 0)
            if seq <= w:
                return
            ex = self.extra.setdefault(host, set())
            ex.add(seq)
            while w + 1 in ex:
                w += 1
                ex.discard(w)
            self.w[host] = w

    def state(self) -> dict:
        with self.lock:
            return {h: {"w": self.w.get(h, 0), "extra": sorted(self.extra.get(h, ()))} for h in set(self.w) | set(self.extra)}


class Raw:
    __slots__ = ("host", "seq", "blob", "t_rx", "v")

    def __init__(self, host, seq, blob, t_rx, v=None):
        self.host, self.seq, self.blob, self.t_rx, self.v = host, seq, blob, t_rx, v     # v: the header's policy version (None = unread)


def fresh_unsent(stat: dict, fresh):
    """A host's unsent segments the learner will still learn: from its stream server's unsent_v ([[v, n], ...], v -1 = unknown: counted)
    those with fresh(v). A server without unsent_v (older code): every unsent one counts. None before the host's first stat line."""
    stat = stat or {}
    uv = stat.get("unsent_v")
    if uv is None:
        return None if stat.get("unsent") is None else int(stat["unsent"])
    return sum(int(n) for v, n in uv if int(v) < 0 or fresh(int(v)))


class SegQueue:
    """The segments that arrived and wait for the learner, bounded by count and bytes (RAM: the commit-charge rule). put() blocks (for at
    most `timeout`) while it is full: the stream's reader stops, its credit runs out and the host's server holds the files on its disk, so
    the backpressure reaches the hosts and never the PC's memory."""

    def __init__(self, max_n: int, max_bytes: int):
        self.max_n, self.max_bytes = int(max_n), int(max_bytes)
        self.q: collections.deque = collections.deque()
        self.bytes = 0
        self.cv = threading.Condition()
        self.peak_n = self.peak_bytes = 0
        self.full_waits = 0

    def put(self, item: Raw, timeout: float) -> bool:
        n = len(item.blob)
        t_end = time.time() + timeout
        with self.cv:
            waited = False
            while self.q and (len(self.q) >= self.max_n or self.bytes + n > self.max_bytes):
                left = t_end - time.time()
                if left <= 0:
                    return False
                if not waited:
                    self.full_waits += 1
                    waited = True
                self.cv.wait(left)
            self.q.append(item)
            self.bytes += n
            self.peak_n, self.peak_bytes = max(self.peak_n, len(self.q)), max(self.peak_bytes, self.bytes)
            self.cv.notify_all()
            return True

    def take(self, n: int, wait_s: float) -> list:
        """Up to n items: waits at most wait_s for the first one, then takes what is there (no waiting for stragglers)."""
        t_end = time.time() + wait_s
        with self.cv:
            while not self.q:
                left = t_end - time.time()
                if left <= 0:
                    return []
                self.cv.wait(left)
            out = []
            while self.q and len(out) < n:
                it = self.q.popleft()
                self.bytes -= len(it.blob)
                out.append(it)
            self.cv.notify_all()
            return out

    def count_by_host(self, keep) -> dict:
        """host -> how many queued items keep(item) is true for (the learner's fresh backlog per host)."""
        with self.cv:
            items = list(self.q)
        out: dict = {}
        for it in items:
            if keep(it):
                out[it.host] = out.get(it.host, 0) + 1
        return out

    def unget(self, items: list) -> None:
        """Items taken but not used now (a second segment of one episode in a batch) go back to the front, in order."""
        with self.cv:
            for it in reversed(items):
                self.q.appendleft(it)
                self.bytes += len(it.blob)
            self.cv.notify_all()

    def depth(self) -> tuple[int, int]:
        with self.cv:
            return len(self.q), self.bytes


PHASES = (0.0, 300.0, 600.0, 1200.0)          # game seconds: [0, 5 min), [5, 10), [10, 20), [20 min, end)


def auc(x, y) -> float | None:
    """Mann-Whitney AUC of scores x for labels y (bool), midranks for ties; None without both classes."""
    x, y = np.asarray(x, np.float64), np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), np.float64)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


OOM_ERRORS = tuple({getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError), torch.cuda.OutOfMemoryError})


class CriticMonitor:
    """Game-level quality of each critic (DESIGN_NOTES, 1 Nov, the critic gate's definitions): per game and per phase of its decisions' game
    time, the mean V of the critic BEFORE the step that learns those decisions (so out of sample), against the game's return G (+1 a win, -1 a
    loss or a time-out). AUC = Mann-Whitney of the phase means, won v not won; EV = 1 - sum (G - Vbar)^2 / sum (G - Gbar)^2; bias = mean
    (Vbar - G). Cut episodes (no end seen) are dropped. The last `window` games.
    (5 Nov) with `path`, every finished game is one line there as it ends ({"ep", "G", "step", "t", and per critic its [sum V, n, sum V^2] per
    phase}), so tools/critic_g1.py can compute G1's paired intervals (DESIGN_NOTES §4: EV from each game's SSE / n) and a crash loses
    nothing (rlnp0's warm-up kept its 300 games in memory only); a new monitor on the same path starts from its last `window` rows."""

    def __init__(self, names, window: int = 300, max_open: int = 4000, path: str | None = None):
        self.names, self.window, self.max_open = tuple(names), int(window), int(max_open)
        self.open: collections.OrderedDict = collections.OrderedDict()
        self.done: collections.deque = collections.deque(maxlen=self.window)
        self.path, self.reloaded = path, 0
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                        e = {nm: np.asarray(r[nm], np.float64).reshape(len(PHASES), 3) for nm in self.names}
                    except (ValueError, KeyError, TypeError):
                        continue                     # a line cut by a crash, or a row of other critics
                    self.done.append((float(r["G"]), e))
                    self.reloaded += 1

    def add(self, ep: str, tau, vals: dict) -> None:
        e = self.open.get(ep)
        if e is None:
            e = self.open[ep] = {nm: np.zeros((len(PHASES), 3), np.float64) for nm in self.names}
            while len(self.open) > self.max_open:
                self.open.popitem(last=False)
        ph = np.searchsorted(np.asarray(PHASES), np.asarray(tau, np.float64), side="right") - 1
        for nm, v in vals.items():
            np.add.at(e[nm][:, 0], ph, np.asarray(v, np.float64))
            np.add.at(e[nm][:, 1], ph, 1.0)
            np.add.at(e[nm][:, 2], ph, np.asarray(v, np.float64) ** 2)

    def finish(self, ep: str, G: float, step: int | None = None) -> None:
        e = self.open.pop(ep, None)
        if e is not None:
            self.done.append((float(G), e))
            if self.path:
                row = {"ep": ep, "G": float(G), "step": step, "t": round(time.time(), 1), **{nm: e[nm].tolist() for nm in self.names}}
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

    def drop(self, ep: str) -> None:
        self.open.pop(ep, None)

    def summary(self) -> dict:
        out = {"games": len(self.done), "wins": sum(1 for G, _ in self.done if G > 0)}
        for nm in self.names:
            per = {}
            for k, lo in enumerate(PHASES):
                rows = [(G, e[nm][k, 0] / e[nm][k, 1]) for G, e in self.done if e[nm][k, 1] > 0]
                if not rows:
                    continue
                g, v = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
                var = float(((g - g.mean()) ** 2).sum())
                a_ = auc(v, g > 0)
                per[f"{int(lo // 60)}m+"] = {"n": len(rows), "auc": None if a_ is None else round(a_, 3),
                                            "ev": round(1.0 - float(((g - v) ** 2).sum()) / var, 3) if var > 0 else None,
                                            "bias": round(float((v - g).mean()), 3)}
            out[nm] = per
        return out


class Seg:
    __slots__ = ("raw", "h", "body", "n", "boot", "done", "cut", "lag0")

    def __init__(self, raw: Raw, h: dict, body: dict, lag0: int):
        self.raw, self.h, self.body = raw, h, body
        self.n, self.boot, self.done, self.cut = int(body["n"]), bool(body["boot"]), bool(h["done"]), bool(h["cut"])
        self.lag0 = lag0


FP16_MAX = 60000.0


def half_state(sd: dict) -> dict:
    """(6 Nov, net budget) The state dict as it goes to the hosts with --publish-fp16: float32 tensors rounded to float16 (half the bytes,
    and the delta against the previous version is smaller still), any tensor with a value beyond float16's range left float32; other dtypes
    as they are. The actors' load_state_dict copies the float16 values into their float32 parameters; the learner keeps its float32 weights."""
    out = {}
    for k, t in sd.items():
        if t.dtype == torch.float32 and t.numel() and float(t.abs().max()) < FP16_MAX:
            out[k] = t.to(torch.float16)
        else:
            out[k] = t
    return out


def content_md5(*sds) -> str:
    """md5 over the tensors of state dicts (name, dtype, shape, bytes; sorted names): the weights' identity, whatever file holds them."""
    h = hashlib.md5()
    for sd in sds:
        for k in sorted(sd):
            t = sd[k].detach().cpu().contiguous()
            h.update(k.encode())
            h.update(str(t.dtype).encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


# ======================================================================================================== the forward
def stick_lstm_loop(net, x: torch.Tensor, stick: torch.Tensor, h0: torch.Tensor, c0: torch.Tensor):
    """The memory core over B segments x L steps (x [B, L, d] float32) with the actor's recurrence: the state goes on to step t+1 only where
    stick[:, t] (the step was kept), else step t+1 starts from step t's own input state:
        (h_out(t), c_out(t)) = lstm_cell(x_t, (h_in(t), c_in(t))),   h_in(t+1) = h_out(t) if stick[t] else h_in(t)   (c likewise)
    stick all True is nn.LSTM over the sequence (gpu_learner.forward). Returns (y = h_out [B, L, d], h_in [B, L, d], c_in [B, L, d])."""
    l = net.lstm
    w_ih, w_hh, b_ih, b_hh = l.weight_ih_l0, l.weight_hh_l0, l.bias_ih_l0, l.bias_hh_l0
    h, c = h0, c0
    ys, hin, cin = [], [], []
    for t in range(x.shape[1]):
        hin.append(h)
        cin.append(c)
        h1, c1 = _VF.lstm_cell(x[:, t], (h, c), w_ih, w_hh, b_ih, b_hh)
        ys.append(h1)
        s = stick[:, t:t + 1]
        h = torch.where(s, h1, h)
        c = torch.where(s, c1, c)
    return torch.stack(ys, 1), torch.stack(hin, 1), torch.stack(cin, 1)


def stick_lstm(net, x: torch.Tensor, stick: torch.Tensor, h0: torch.Tensor, c0: torch.Tensor, host=None):
    """stick_lstm_loop with the kept runs on cuDNN (5 Nov, perf: ~2000 lstm_cell launches a step were the learner's floor). A segment's
    steps split at its non-kept steps: a kept step moves the state, a non-kept one is a leaf, lstm_cell(x_t, state) with the state unchanged.
    Round r takes every segment's r-th run of kept steps in one packed cuDNN nn.LSTM call (the same cell, so the same values to float32
    rounding, with autograd through it), then its r-th leaf in one lstm_cell call: max(non-kept steps + 1) rounds, not L steps.
    host = (stick [B, L] numpy bool, lens): the flags on the host (no sync); None = the per-step loop. The last step of a segment is a
    leaf (its flag gates only padding). h_in / c_in are returned only at each segment's last step [B, L, d] (zeros elsewhere): the
    one place a caller reads them (ref_keep, the bootstrap decision's input state)."""
    if host is None:
        return stick_lstm_loop(net, x, stick, h0, c0)
    stk, lens = host
    B, L, d = x.shape
    dev = x.device
    l = net.lstm
    w_ih, w_hh, b_ih, b_hh = l.weight_ih_l0, l.weight_hh_l0, l.bias_ih_l0, l.bias_hh_l0
    sched = []
    for b in range(B):
        runs, cur = [], []
        for t in range(lens[b] - 1):
            if stk[b, t]:
                cur.append(t)
            else:
                runs.append((cur, t))
                cur = []
        runs.append((cur, lens[b] - 1))
        sched.append(runs)
    h, c = h0, c0
    ob, ot, ov = [], [], []                    # outputs (segment, step, value), scattered once
    hb, hv, cv = [], [], []                    # the state before each segment's last step
    d_ = lambda v: G._h2d(np.asarray(v, np.int64), dev)
    for r in range(max(len(s) for s in sched)):
        act = [b for b in range(B) if len(sched[b]) > r]
        rs = [b for b in act if sched[b][r][0]]
        if rs:
            lr = [len(sched[b][r][0]) for b in rs]
            Lm = max(lr)
            ti = np.zeros((len(rs), Lm), np.int64)
            for i, b in enumerate(rs):
                ti[i, :lr[i]] = sched[b][r][0]
            rs_d = d_(rs)
            xr = x[rs_d[:, None], d_(ti)]
            y, (hn, cn) = l(G._pack(xr, lr, dev), (h.index_select(0, rs_d)[None], c.index_select(0, rs_d)[None]))
            yp = G._unpack(y, Lm)
            ii = np.array([i for i, n in enumerate(lr) for _ in range(n)])
            jj = np.array([j for n in lr for j in range(n)])
            ob.append(d_(np.asarray(rs)[ii]))
            ot.append(d_(ti[ii, jj]))
            ov.append(yp[d_(ii), d_(jj)])
            h = h.index_copy(0, rs_d, hn[0])
            c = c.index_copy(0, rs_d, cn[0])
        a_d = d_(act)
        lt = d_([sched[b][r][1] for b in act])
        ha, ca = h.index_select(0, a_d), c.index_select(0, a_d)
        last = [i for i, b in enumerate(act) if len(sched[b]) == r + 1]
        if last:
            li = d_(last)
            hb.append(d_([act[i] for i in last]))
            hv.append(ha.index_select(0, li))
            cv.append(ca.index_select(0, li))
        h1, _ = _VF.lstm_cell(x[a_d, lt], (ha, ca), w_ih, w_hh, b_ih, b_hh)
        ob.append(a_d)
        ot.append(lt)
        ov.append(h1)
    y = torch.zeros(B, L, d, device=dev, dtype=x.dtype).index_put((torch.cat(ob), torch.cat(ot)), torch.cat(ov))
    lastt = d_([n - 1 for n in lens])
    hb = torch.cat(hb)
    hin = torch.zeros(B, L, d, device=dev, dtype=x.dtype).index_put((hb, lastt[hb]), torch.cat(hv))
    cin = torch.zeros(B, L, d, device=dev, dtype=x.dtype).index_put((hb, lastt[hb]), torch.cat(cv))
    return y, hin, cin


class MB:
    """One micro-batch on the device: its segments' decisions (segment-major) with the encoder batches already copied (prefetch)."""
    __slots__ = ("segs", "decs", "lens", "groups", "gb", "pos", "st", "tt", "stick", "stick_np", "h0", "c0", "idx", "nidx", "mask", "r", "g", "lam", "lmu",
                 "tensors", "n_learn", "boot_at", "n_nonstick", "pr", "pon", "pon_any", "priv", "tau", "graphed")


def seg_forward(net, mb: MB, dev, h0, c0, stick=None):
    """lp [D] (summed log-probability of each decision's draws), the cores c_all [D, d], and the memory's input states (h_in, c_in) [B, L, d]
    (None for a model without memory). gpu_learner.forward with the stick recurrence (stick_lstm) in place of nn.LSTM."""
    decs = mb.decs
    c_pre, keep = [], []
    eg = getattr(net, "_egraphs", None)
    for slot, (g, b) in enumerate(zip(mb.groups, mb.gb)):
        c, ents, m, xy = eg(b, slot) if eg is not None and mb.graphed and eg.usable(b) else net.encode(b)
        c_pre.append(c[:len(g)])          # the graphs' padded decisions (copies of the first) are dropped here
        keep.append((g, ents, m, xy, b["valid"]))
    c_all = torch.cat(c_pre)[mb.pos]
    hin = cin = None
    if getattr(net, "memory", False):
        B, L = len(mb.lens), max(mb.lens)
        x = torch.zeros(B, L, net.d, device=dev).index_put((mb.st, mb.tt), c_all.float())
        y, hin, cin = stick_lstm(net, x, mb.stick if stick is None else stick, h0, c0,
                                 host=(mb.stick_np, mb.lens) if stick is None and not os.environ.get("WR_STICK_LOOP") else None)
        c_all = c_all + y[mb.st, mb.tt].to(c_all.dtype)
    lp = torch.zeros(len(decs), device=dev)
    for g, ents, m, xy, valid in keep:
        gi = G._h2d(g, dev)
        lp = lp.index_add(0, gi, G._score(net, [decs[i] for i in g], c_all[gi], ents, m, xy, valid, dev))
    return lp, c_all, hin, cin


def build_mb(part: list, dev, d: int, a, enc_mb: int = 256) -> MB:
    """The micro-batch of segments `part` (host side, then copied on the current stream): encoder batches (gpu_learner._collate), the
    recurrence's flags and start states, and V-trace's per-step arrays [B, n_max] (rewards, discounts, behaviour log-probabilities, the
    index of each learned decision and of the value after it)."""
    mb = MB()
    mb.segs = part
    mb.decs = [x for s in part for x in s.body["decs"]]
    mb.lens = [len(s.body["decs"]) for s in part]
    D, B, L = len(mb.decs), len(part), max(mb.lens)
    order = sorted(range(D), key=lambda i: int(mb.decs[i]["enc"]["valid"].shape[0]))
    gr = bool(getattr(a, "enc_graphs", 0)) and torch.device(dev).type == "cuda"      # bot/graph_enc.py: the encoder as CUDA graphs
    if gr:      # groups of about GROUP_N decisions cut by entity rows (the fewer the rows, the smaller the padding), N and rows padded to buckets
        k = max(1, round(D / GE.GROUP_N))
        mb.groups = [order[D * j // k:D * (j + 1) // k] for j in range(k)]
    else:
        mb.groups = [order[i:i + enc_mb] for i in range(0, D, enc_mb)]
    mb.graphed = gr
    pos = np.empty(D, np.int64)
    pos[[i for g in mb.groups for i in g]] = np.arange(D)
    st = [b for b, ln in enumerate(mb.lens) for _ in range(ln)]
    tt = [t for ln in mb.lens for t in range(ln)]
    stick = np.zeros((B, L), bool)
    h0, c0 = np.zeros((B, d), np.float32), np.zeros((B, d), np.float32)
    nmax = max(s.n for s in part)
    idx, nidx = np.zeros((B, nmax), np.int64), np.zeros((B, nmax), np.int64)
    mask, r, g_, lam, lmu = (np.zeros((B, nmax), np.float32) for _ in range(5))
    pr, pon = np.zeros((B, nmax, PR.N_STREAMS), np.float32), np.zeros((B, PR.N_STREAMS), np.float32)    # the plan pseudo-rewards
    pF = int(getattr(a, "priv_F", 0) or 0)
    priv = np.zeros((D, pF), np.float32) if pF else None          # the privileged critic's inputs (bot/priv_critic.py), flat like the cores
    tau = np.zeros((B, nmax), np.float32)                          # each learned decision's game time (s): the critic monitor's phases
    off = 0
    boot_at = []
    mb.n_nonstick = 0
    for b, s in enumerate(part):
        body, n = s.body, s.n
        stick[b, :mb.lens[b]] = np.asarray(body["stick"], bool)[:mb.lens[b]]
        mb.n_nonstick += int((~stick[b, :mb.lens[b] - 1]).sum())      # the steps the Policy discarded (a books_kept model's)
        if body.get("state0") is not None:
            h0[b], c0[b] = body["state0"]
        idx[b, :n] = off + np.arange(n)
        nx = off + np.arange(1, n + 1)
        if not s.boot:
            nx[-1] = off + n - 1          # cut: V(x_{n-1}) (online.gae); done: gamma 0 makes it irrelevant
        nidx[b, :n] = nx
        mask[b, :n] = 1.0
        r[b, :n] = np.asarray(body["reward"], np.float32)[:n]
        if body.get("pseudo") is not None:
            pr[b, :n] = np.asarray(body["pseudo"], np.float32).reshape(-1, PR.N_STREAMS)[:n]
        pon[b] = np.asarray(s.h.get("pseudo_on") or [0] * PR.N_STREAMS, np.float32)[:PR.N_STREAMS]
        lmu[b, :n] = np.asarray(body["played"], np.float32)[:n]
        f = np.asarray(body["f"], np.int64)
        tau[b, :n] = f[:n] / 60.0
        if priv is not None and body.get("priv") is not None:
            priv[off:off + mb.lens[b]] = np.asarray(body["priv"], np.float32)[:mb.lens[b]]
        gg, ll = VT.step_discounts(f[:n], a.gamma, a.lam, a.decision_s, terminal_last=s.done, f_next=int(f[n]) if s.boot else None,
                                   f_prev=body.get("f_prev"), time_discount=bool(a.time_discount))
        g_[b, :n], lam[b, :n] = gg, ll
        boot_at.append(off + n if s.boot else None)
        off += mb.lens[b]
    mb.boot_at = boot_at
    mb.n_learn = int(mask.sum())
    mb.gb = [G._collate([mb.decs[i]["enc"] for i in g], dev,
                        *((GE.bucket(max(int(mb.decs[i]["enc"]["valid"].shape[0]) for i in g), GE.E_BUCKET), GE.bucket(len(g), GE.N_BUCKET)) if gr else ()))
             for g in mb.groups]
    h = lambda x, dt=None: G._h2d(x, dev, dt)
    mb.pos, mb.st, mb.tt, mb.stick, mb.stick_np = h(pos), h(st), h(tt), h(stick), stick
    mb.h0, mb.c0 = h(h0), h(c0)
    mb.idx, mb.nidx = h(idx), h(nidx)
    mb.mask, mb.r, mb.g, mb.lam, mb.lmu = h(mask), h(r), h(g_), h(lam), h(lmu)
    mb.pr, mb.pon, mb.pon_any = h(pr), h(pon), pon.any(0)          # pon_any: host-side, which streams any segment here has on
    mb.priv, mb.tau = (h(priv) if priv is not None else None), tau  # tau stays on the host (the monitor's phases)
    mb.tensors = [t for b in mb.gb for t in b.values()] + [mb.pos, mb.st, mb.tt, mb.stick, mb.h0, mb.c0, mb.idx, mb.nidx, mb.mask, mb.r, mb.g,
                                                          mb.lam, mb.lmu, mb.pr, mb.pon] + ([mb.priv] if mb.priv is not None else [])
    return mb


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stop_rule(nonfinite_run: int, kl_steps: list, stop_nonfinite: int, kl_stop: float) -> str:
    """The learner's own stop rules (a real run): '' or why."""
    if stop_nonfinite > 0 and nonfinite_run >= stop_nonfinite:
        return f"non-finite gradients in {nonfinite_run} steps in a row"
    if kl_stop > 0 and len(kl_steps) >= 5 and float(np.mean(kl_steps)) > kl_stop:
        return f"KL blow-up: mean log pi - log pi_ref {float(np.mean(kl_steps)):.3f} per decision over the last 5 steps > {kl_stop}"
    return ""


# ======================================================================================================== the learner
class Learner:
    def __init__(self, a, stream_argv_of=None, bc_argv_of=None, log=print):
        """stream_argv_of(host) -> f(start) -> argv, bc_argv_of(host, cmd) -> argv: the fake-host tests run both locally."""
        self.a, self.log = a, log
        vlr_p = float(a.value_lr if getattr(a, "value_lr_p", -1.0) < 0 else a.value_lr_p)      # V_P's own lr (--value-lr-p; < 0 = --value-lr)
        if (a.lr > 0 or a.value_lr > 0 or vlr_p > 0) and not (a.approved or "").strip():
            raise SystemExit("bot.impala: lr > 0 or value-lr > 0 is real RL training, which needs explicit approval: "
                             "pass --approved \"<approval note, with the date>\" (docs/RL_PIPELINE.md)")
        # one learner on the PC, on any device (bot/learner_lock.py): inherited from train_local rl, refused when another learner holds it
        self.lock = LL.acquire("bot.impala", out=a.run, wait_s=float(getattr(a, "wait_lock_s", 0.0) or 0.0), log=log)
        self.dev = torch.device("cuda:0" if a.device in ("cuda", "cuda:0") else a.device)
        # (smoke1, 4 Nov) on this PC's Windows driver every GB the CUDA caching allocator reserves is a GB of the process's commit charge
        # (measured: +1024 MB private per GB allocated, back on empty_cache): the GPU cap is the learner's commit budget, not only VRAM's
        G.GPU_CAP_GB = float(a.gpu_cap_gb)
        BC.set_rate(float(getattr(a, "publish_mbps", 0.0) or 0.0))
        G._setup(self.dev)
        os.makedirs(os.path.join(a.run, "weights"), exist_ok=True)
        ck = torch.load(a.model, map_location="cpu", weights_only=False)
        self.cfg = ck["cfg"]
        last = os.path.join(a.run, "last.pt")
        rk = torch.load(last, map_location="cpu", weights_only=False) if os.path.isfile(last) else None
        torch.manual_seed(a.seed)                 # the value head's start when the model has none (an imitation model)
        self.net, self.value = G._net(rk if rk is not None else ck, self.dev)
        # (5 Nov) a critic's start fitted offline on recent finished games of the policy it starts with (DESIGN_NOTES 5 Nov ~13:50, rec. 2:
        # PPO's value regression on stored rollouts, Schulman et al. 2017; Phasic Policy Gradient's value phase, Cobbe et al. 2021):
        # --value-init (V, tools/critic/critic_fit.py f_refit_<split>.pt) and --priv-init (V_P, pc_v1_<split>.pt). Each is applied ONCE per
        # file: the checkpoint records the md5 of the file the critic started from, so a restart with the same file keeps the critic it
        # trained since; a new file (or a resumed critic that came from no file) restarts that critic from the file, with fresh AdamW moments
        self.inits = dict(rk.get("inits") or {}) if rk is not None else {}
        self.reinit = set()
        vi = getattr(a, "value_init", "") or ""
        if vi:
            vm = file_md5(vi)
            if self.inits.get("value") != vm:
                self.value.load_state_dict(torch.load(vi, map_location="cpu", weights_only=False))     # strict: mlp(d, d, 1) of this d
                self.inits["value"] = vm
                if rk is not None:
                    self.reinit.add("value")
                log(f"[impala] V starts from {vi} (md5 {vm[:8]})" + (" in place of the resumed V" if rk is not None else ""))
            else:
                log(f"[impala] V: the resumed head (it started from {vi}, md5 {vm[:8]}, applied before)")
        self.ref, _ = G._net(ck, self.dev)
        for p in self.ref.parameters():
            p.requires_grad_(False)
        if int(getattr(a, "enc_graphs", 0)) and self.dev.type == "cuda":      # (5 Nov, perf) the encoder as CUDA graphs (bot/graph_enc.py)
            self.net._egraphs = GE.EncGraphs(self.net, self.dev, True, log)
            self.ref._egraphs = GE.EncGraphs(self.ref, self.dev, False, log, share=self.net._egraphs)
        if int(getattr(a, "recompute", 0) or 0):      # (5 Nov) the net's backward recomputes these (the reference runs without gradients)
            self.net.ckpt_encoder = self.net.ckpt_loc = True
        self.pp, self.vp = list(self.net.parameters()), list(self.value.parameters())
        # the plan pseudo-rewards' own critics (plan_reward.STREAMS), made after V so V's start is the one before them (same seed)
        self.pw = np.asarray([float(x) for x in str(a.pseudo_w).split(",")], np.float64)
        if self.pw.shape != (PR.N_STREAMS,) or (self.pw < 0).any():
            raise SystemExit(f"--pseudo-w: {PR.N_STREAMS} weights >= 0 ({', '.join(PR.STREAMS)}), got {a.pseudo_w!r}")
        self.pvalue = nn.ModuleList([mlp(self.net.d, self.net.d, 1) for _ in PR.STREAMS]).to(self.dev)
        if rk is not None and "pvalue" in rk:
            self.pvalue.load_state_dict(rk["pvalue"])
        self.pvp = list(self.pvalue.parameters())
        # (5 Nov) the privileged critic V_P (asymmetric actor-critic, Pinto et al. 2018; AlphaStar's value net reads the opponent's
        # observations): bot/priv.PrivCritic on the detached core plus both sides' ground truth (bot/priv_critic.py), warm-started equal to
        # V (zero columns for the new inputs). --priv-critic 1 trains it on its own V-trace targets; --adv-critic p makes it the win-loss
        # advantage's baseline (only after its gate: DESIGN_NOTES G1/G2); f keeps V, so V_P is a shadow that changes nothing the policy learns
        self.value_p, self.vpp = None, []
        a.priv_F = 0
        if getattr(a, "priv_critic", 0):
            from bot import adjudicate as ADJ
            from bot import priv as PV
            from bot import priv_critic as PCR
            a.priv_F = PCR.width(ADJ.Predictor())
            self.value_p = PV.PrivCritic(self.net.d, a.priv_F).to(self.dev)
            pi = getattr(a, "priv_init", "") or ""
            pm = file_md5(pi) if pi else None
            if rk is not None and "value_p" in rk and (pm is None or self.inits.get("value_p") == pm):
                self.value_p.load_state_dict(rk["value_p"])
                if pm is not None:
                    log(f"[impala] V_P: the resumed critic (it started from {pi}, md5 {pm[:8]}, applied before)")
            elif pm is not None:
                self.value_p.load_state_dict(torch.load(pi, map_location="cpu", weights_only=False))     # strict: PrivCritic(d, F)
                self.inits["value_p"] = pm
                if rk is not None and "value_p" in rk:
                    self.reinit.add("value_p")
                log(f"[impala] V_P starts from {pi} (md5 {pm[:8]})" + (" in place of the resumed V_P" if "value_p" in self.reinit else ""))
            else:
                self.value_p.warm_start(self.value)
            self.vpp = list(self.value_p.parameters())
        elif getattr(a, "adv_critic", "f") != "f":
            raise SystemExit("--adv-critic p needs --priv-critic 1")
        if getattr(a, "priv_init", "") and self.value_p is None:
            raise SystemExit("--priv-init needs --priv-critic 1")
        groups = [{"params": self.pp, "lr": a.lr}, {"params": self.vp, "lr": a.value_lr}, {"params": self.pvp, "lr": a.value_lr}]
        late = self.value_p is not None and rk is not None and "value_p" not in rk     # a run resumed with V_P new: its group after the load
        if self.value_p is not None and not late:
            groups.append({"params": self.vpp, "lr": vlr_p})
        self.opt = torch.optim.AdamW(groups, weight_decay=0.0)
        if rk is not None and "opt" in rk:
            self.opt.load_state_dict(rk["opt"])
            for g, lr in zip(self.opt.param_groups, (a.lr, a.value_lr, a.value_lr, vlr_p)):
                g["lr"] = lr
        if late:
            self.opt.add_param_group({"params": self.vpp, "lr": vlr_p, "weight_decay": 0.0})
        for nm, ps in (("value", self.vp), ("value_p", self.vpp)):      # a critic restarted from a file: its old moments belong to other weights
            if nm in self.reinit:
                for p_ in ps:
                    self.opt.state.pop(p_, None)
        self.vlr_p = vlr_p
        self.vdump = VDUMP.Dump(a.run, a.dump_values) if getattr(a, "dump_values", 0) > 0 else None      # --dump-values: bot/value_dump.py
        self.critic_mon = CriticMonitor(("V", "V_P") if self.value_p is not None else ("V",), window=getattr(a, "critic_window", 300),
                                        path=os.path.join(a.run, "critic_games.jsonl"))
        self.steps = int(rk["steps"]) if rk is not None else 0
        # (5 Nov) the policy's own lag. A critic-only warm-up (lr 0) counts steps without moving the policy, so its segments are on-policy at
        # the first policy step, while steps - v called rlnp0's backlog 600 steps stale (dropped at --max-lag 256). frozen_until = the last
        # step at which the policy still equalled the model it started from (every step before it had lr 0); lag = steps - max(v, it)
        # (assumes the segments come from this run's own published versions, as the actors' LATEST.json does; --frozen-lag 0 = steps - v)
        if not int(getattr(a, "frozen_lag", 1)):
            self.frozen_until = None
        elif content_md5(self.net.state_dict()) == content_md5(self.ref.state_dict()):
            self.frozen_until = self.steps
        else:
            self.frozen_until = rk.get("frozen_until") if rk is not None else None
        self.ledger = Ledger(rk.get("ledger") if rk is not None else None)
        self.code, self.cfg_md5 = S.code_md5(), S.cfg_md5(self.cfg)
        self.md5_start = content_md5(self.net.state_dict(), self.value.state_dict())
        self.cur_md5 = None                      # the weights' content md5 while no step can have changed them (the replay check)
        self.zero_lr = a.lr == 0 and a.value_lr == 0 and (self.value_p is None or vlr_p == 0)
        self.local = bool(getattr(a, "local", False))
        if self.local:                           # 7 Nov: local mode = one pseudo host on this PC, nothing over the network
            a.hosts, a.remote_run = "pc", a.run
            if stream_argv_of is None:
                stream_argv_of = lambda h: (lambda start: [sys.executable, "-u", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bot", "stream.py"), "serve", "--spool",
                                                           self.spool(h), "--from", str(start), "--stat-s", "5"])
        elif not (a.hosts and a.remote_run and a.tree):
            raise SystemExit("impala: --hosts, --remote-run and --tree are required unless --local")
        self.hosts = [h for h in a.hosts.split(",") if h]
        self.queue = SegQueue(a.queue_n, int(a.queue_mb * 2 ** 20))
        self.ready: collections.deque = collections.deque()
        self.ready_cv = threading.Condition()
        self.halt = threading.Event()
        self.wlock = threading.Lock()            # the weights: opt.step v the publish snapshot
        self.carry: collections.OrderedDict = collections.OrderedDict()      # ep -> (next k, h, c): the reference's own memory
        self.c = Counter()
        self.lags: Counter = Counter()
        self.peaks: collections.deque = collections.deque(maxlen=5000)     # (t, peak allocated MB, peak reserved MB) per step
        self._stepped = False
        self.seg_per_step: Counter = Counter()   # segments per SGD step (--min-batch)
        self.lat_rx, self.lat_learn, self.seg_wall = [], [], []
        self.check_abs: list = []                # |lp - played| per learned decision of segments played with the current weights
        self.diag = {"stick": [], "plain": []}   # books_kept: the stick recurrence v nn.LSTM over every decision (gpu_learner.forward)
        self.diag_left = int(a.diag_batches)
        # the stop rules of a real run (the run plan, 4 Nov): non-finite gradients in --stop-nonfinite steps in a row, or the
        # per-decision log pi - log pi_ref (k1, on the played actions) over --kl-stop as a mean of the last 5 steps: a KL blow-up
        self.nonfinite_run, self.kl_steps = 0, collections.deque(maxlen=5)
        # steps of the last registered version: a resumed run counts --register-every from where it resumed (5 Nov: reg_last 0 on a
        # resume at step 1289 registered v1298 at once and then nothing until v1498)
        self.reg_last = self.steps
        self.model_md5 = file_md5(a.model) if a.register_every > 0 else None
        self.gpu_samples: list = []
        self.status_rows: list = []
        self.pub: list = []
        self.host_v: dict = {}                   # host -> the version its LATEST.json names (from our own successful pushes)
        self.last_pub = None                     # {"v", "md5", "local"}: the last version published (what a host that missed it is sent)
        self.alarms: dict = {}
        for k in ("stale_dropped", "stale_on_receipt", "republished", "republish_failed"):
            self.c[k] += 0                       # keys made before the stream threads count into them (no dict growth under status())
        self.t0 = time.time()
        self.stream_argv_of, self.bc_argv_of = stream_argv_of, bc_argv_of
        self.side = torch.cuda.Stream(self.dev) if self.dev.type == "cuda" else None
        self.clients: dict = {}
        self.first_err: dict = {}

    # ---------------------------------------------------------------- paths on a host
    def rrun(self, host: str) -> str:
        return self.a.remote_run.format(host=host)

    def spool(self, host: str) -> str:
        return f"{self.rrun(host)}/spool_{host}"

    # ---------------------------------------------------------------- streams in
    def on_frame(self, host, seq, blob, info) -> None:
        if self.ledger.consumed(host, seq):
            self.c["dup_consumed"] += 1           # re-sent after a restart: learned before the checkpoint
            return
        try:
            v = int(S.header_of(blob).get("v") or 0)
        except Exception:
            v = None                              # screen() rejects it, counted
        # (6 Nov) a segment already over --max-lag when it arrives is dropped here, consumed and counted, so it never waits in the queue
        # (block 2 began with block 1's 2217 unsent segments in front of the fresh ones: the queue filled with them and held the actors)
        if v is not None and self.lag_of(v) > self.a.max_lag:
            self.c["stale_dropped"] += 1
            self.c["stale_on_receipt"] += 1
            self.ledger.mark(host, seq)
            return
        it = Raw(host, seq, blob, info["t_rx"], v)
        while not self.halt.is_set():
            if self.queue.put(it, timeout=1.0):
                self.c["arrived"] += 1
                self.c["arrived_bytes"] += len(blob)
                return

    def on_missing(self, host, seq) -> None:
        self.c["lost_missing"] += 1
        self.ledger.mark(host, seq)

    def start_streams(self) -> None:
        a = self.a
        for h in self.hosts:
            start = self.ledger.state().get(h, {"w": 0})["w"] + 1
            if self.stream_argv_of is not None:
                cl = ST.StreamClient(h, cmd_of=lambda s: s, on_frame=self.on_frame, start=start, window=a.window,
                                     argv_of=self.stream_argv_of(h), log=self.log, backoff=(1, 10), on_missing=self.on_missing)
            else:
                tree, sp = a.tree, self.spool(h)
                cmd_of = (lambda tree, sp: lambda s: (f"cd {shlex.quote(tree)} && export HOME={HOST_HOME} PYTHONPATH={shlex.quote(tree)} && "
                                                      f"exec nice -n 19 {a.host_py} -u -m bot.stream serve --spool {shlex.quote(sp)} --from {s} "
                                                      f"--stat-s 5" + (" --zwire" if getattr(a, "wire_z", 0) else "")))(tree, sp)
                cl = ST.StreamClient(h, cmd_of=cmd_of, on_frame=self.on_frame, start=start, window=a.window, log=self.log,
                                     on_missing=self.on_missing)
            self.clients[h] = cl
            cl.start()

    # ---------------------------------------------------------------- prefetch
    def reject(self, r: Raw, why: str, h=None) -> None:
        self.c[f"rejected_{why}"] += 1
        self.ledger.mark(r.host, r.seq)
        if why not in self.first_err:
            self.first_err[why] = {"host": r.host, "seq": r.seq, "ep": (h or {}).get("ep"), "k": (h or {}).get("k")}
            self.log(f"[impala] segment {r.host}#{r.seq} rejected ({why}): {self.first_err[why]}")

    def screen(self, r: Raw):
        """A raw segment -> Seg, or None (rejected, or stale: consumed, counted). (5 Nov) The header's checks (code, cfg, chain, staleness)
        come before the body is decoded: the body is a pickle of ~2900 numpy arrays (23 ms a segment, 15 ms of it holding the GIL), and a
        py-spy --gil profile of rlnp0's policy block had the prefetch thread holding the GIL 63% of the time while the train step waited
        for it (GPU 35-48%); a stale or deferred segment no longer pays it."""
        try:
            h = S.header_of(r.blob)
        except Exception as e:
            self.reject(r, "decode")
            self.first_err.setdefault("decode_msg", repr(e)[:200])
            return None
        if h.get("code") != self.code:
            return self.reject(r, "code", h)
        if h.get("cfg") != self.cfg_md5:
            return self.reject(r, "cfg", h)
        if int(h.get("chain_bad") or 0):
            return self.reject(r, "chain", h)       # a recurrence the stick flags cannot express: never guessed
        lag = self.lag_of(int(h.get("v") or 0))
        if lag > self.a.max_lag:
            self.c["stale_dropped"] += 1
            self.lags[lag] += 1
            self.ledger.mark(r.host, r.seq)
            return None
        try:
            h, body = S.decode(r.blob)
        except Exception as e:
            self.reject(r, "decode")
            self.first_err.setdefault("decode_msg", repr(e)[:200])
            return None
        n, decs = int(body.get("n", 0)), body.get("decs") or []
        if n < 1 or len(decs) != n + (1 if body.get("boot") else 0) or len(body.get("reward", ())) != n or len(body.get("stick", ())) != len(decs):
            return self.reject(r, "shape", h)
        if body.get("pseudo") is not None and np.asarray(body["pseudo"]).shape != (n, PR.N_STREAMS):
            return self.reject(r, "shape", h)
        if body.get("pseudo") is not None and not np.all(np.isfinite(np.asarray(body["pseudo"], np.float64))):
            return self.reject(r, "pseudo_nonfinite", h)
        if self.a.priv_F and body.get("priv") is not None:
            pv = np.asarray(body["priv"], np.float32)
            if pv.shape != (len(decs), self.a.priv_F):
                return self.reject(r, "priv_shape", h)
            if not np.all(np.isfinite(pv)):
                return self.reject(r, "priv_nonfinite", h)
        return Seg(r, h, body, lag)

    def prefetch(self) -> None:
        a = self.a
        try:
            while not self.halt.is_set():
                with self.ready_cv:
                    while len(self.ready) >= a.ahead and not self.halt.is_set():
                        self.ready_cv.wait(0.5)
                if self.halt.is_set():
                    return
                raws = self.queue.take(a.batch, wait_s=a.wait_s)
                if not raws:
                    continue
                t0 = time.time()
                segs, back, seen = [], [], set()
                t_acc, waited = time.time(), 0.0
                while True:
                    for r in raws:
                        try:
                            ep = S.header_of(r.blob).get("ep")
                        except Exception:
                            ep = None                # screen() rejects it
                        if ep is not None and ep in seen:   # its previous segment is in this batch (the reference's carried state is not
                            back.append(r)                  # there yet): back to the queue, its body not decoded (5 Nov: 8.7 a second were)
                            continue
                        s = self.screen(r)
                        if s is None:
                            continue
                        seen.add(s.h["ep"])
                        segs.append(s)
                    # (5 Nov, rlz0 pilot) a step of Adam moves every weight by about lr whatever its batch holds: steps of 1 segment, taken
                    # when the actors were slowed by gates, moved the policy as far per segment as 16-segment steps did per 16. --min-batch
                    # waits (at most --min-batch-wait-s) until a step holds that many usable segments (a deferred second segment of an
                    # episode does not count; it is held here and goes back to the queue's front with the step), so the policy moves by data,
                    # not by how the data arrived. --min-batch 0: one take, as before
                    if len(segs) >= min(a.min_batch, a.batch) or self.halt.is_set() or time.time() - t_acc >= a.min_batch_wait_s:
                        break
                    tw = time.time()
                    raws = self.queue.take(a.batch - len(segs), wait_s=1.0)
                    waited += time.time() - tw
                if a.min_batch and len(segs) < min(a.min_batch, a.batch):
                    self.c["batch_under_min"] += 1
                if back:
                    self.c["deferred"] += len(back)
                    self.queue.unget(back)
                if not segs:
                    continue
                t0 += waited
                for tries in range(6):               # (5 Nov) out of CUDA memory while the step holds its peak: empty the cache, wait, again
                    try:
                        if self.side is not None:
                            with torch.cuda.stream(self.side):
                                mbs = [build_mb(segs[i:i + a.mb], self.dev, self.net.d, a, a.enc_mb) for i in range(0, len(segs), a.mb)]
                                ev = torch.cuda.Event()
                                ev.record(self.side)
                        else:
                            mbs = [build_mb(segs[i:i + a.mb], self.dev, self.net.d, a, a.enc_mb) for i in range(0, len(segs), a.mb)]
                            ev = None
                        break
                    except OOM_ERRORS:
                        if tries == 5:
                            raise
                    mbs = ev = None
                    self.c["oom_prefetch"] += 1
                    torch.cuda.empty_cache()
                    time.sleep(1.0 + tries)
                self.c["prefetch_s"] += time.time() - t0
                with self.ready_cv:
                    self.ready.append((segs, mbs, ev))
                    self.ready_cv.notify_all()
        except BaseException as e:                  # the learner must see it, not a silent stall
            import traceback
            self.first_err["prefetch"] = traceback.format_exc()[-1500:]
            self.log(f"[impala] prefetch died: {e!r}")
            self.halt.set()

    def next_batch(self, timeout: float):
        with self.ready_cv:
            t_end = time.time() + timeout
            while not self.ready:
                left = t_end - time.time()
                if left <= 0 or self.halt.is_set():
                    return None
                self.ready_cv.wait(left)
            b = self.ready.popleft()
            self.ready_cv.notify_all()
            return b

    # ---------------------------------------------------------------- the reference's carried memory
    def ref_start(self, mb: MB):
        h0, c0 = mb.h0.clone(), mb.c0.clone()
        for b, s in enumerate(mb.segs):
            ep, k = s.h["ep"], int(s.h["k"])
            got = self.carry.get(ep)
            if got is not None and got[0] == k:
                h0[b], c0[b] = got[1], got[2]
                self.c["ref_carried"] += 1
            elif k > 0:
                self.c["ref_fallback"] += 1         # the actor's state: the previous segment was dropped or learned before a restart
        return h0, c0

    def ref_keep(self, mb: MB, hin, cin) -> None:
        for b, s in enumerate(mb.segs):
            ep = s.h["ep"]
            if s.boot and hin is not None:
                t = s.n                             # the bootstrap decision opens the next segment: its input state is that segment's start
                self.carry[ep] = (int(s.h["k"]) + 1, hin[b, t].detach().clone(), cin[b, t].detach().clone())
                self.carry.move_to_end(ep)
            else:
                self.carry.pop(ep, None)
        while len(self.carry) > 4096:
            self.carry.popitem(last=False)

    def lag_of(self, v: int, steps: int | None = None) -> int:
        """Policy steps between version v (the learner's step count when it was published) and `steps` (default now): the steps up to
        frozen_until did not move the policy (lr 0), so they do not count."""
        s_ = self.steps if steps is None else steps
        return s_ - max(int(v), int(self.frozen_until)) if self.frozen_until is not None else s_ - int(v)

    # ---------------------------------------------------------------- one step
    def train(self, segs: list, mbs: list, ev) -> dict:
        """One SGD step on the segments (_step). (5 Nov) A CUDA out-of-memory error in it no longer ends the run (rlnp0's warm-up died of one
        at step 749: a 526 MB gather under the 3.5 GB cap, 743 MB reserved and unused): the step's gradients are dropped, the reference's
        carried memory and the counters the step touched go back to their values before it, the cache is emptied and the same segments go
        again in micro-batches of half the size, down to 1; a batch that does not fit one segment at a time is consumed unlearned
        (oom_skipped_segments). The sum of gradients over the segments is the same whatever the micro-batches. An OOM after the optimizer
        step began is raised (the weights would be half updated). Each step's peak allocated and reserved VRAM go in its result."""
        dev = self.dev
        saved = {s.h["ep"]: self.carry.get(s.h["ep"]) for s in segs}
        c0 = {k: self.c[k] for k in ("ref_carried", "ref_fallback", "diag_nonstick_steps")}
        size = max(len(mb.segs) for mb in mbs)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        while True:
            self._stepped, t_try = False, time.time()
            try:
                r = self._step(segs, mbs, ev)
                break
            except OOM_ERRORS as e:
                if self._stepped:
                    raise
                err = (str(e).splitlines() or [""])[0][:200]
            mbs = ev = None                          # the failed pass's tensors go with its frames, outside the except
            self.opt.zero_grad(set_to_none=True)
            for ep, v in saved.items():
                if v is None:
                    self.carry.pop(ep, None)
                else:
                    self.carry[ep] = v
            for k, v in c0.items():
                self.c[k] = v
            self.seg_per_step[len(segs)] -= 1
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            self.c["oom"] += 1
            self.c["oom_s"] += time.time() - t_try
            if size <= 1:
                for s in segs:
                    self.ledger.mark(s.raw.host, s.raw.seq)
                self.c["oom_skipped_segments"] += len(segs)
                self.log(f"[impala] CUDA out of memory with one segment per micro-batch: {len(segs)} segments consumed unlearned ({err})")
                self.oom_streak = getattr(self, "oom_streak", 0) + 1
                if self.oom_streak >= 3:     # 6 Nov: the graph capture ate the cap and 0 steps/s went on silently; stop loudly instead
                    raise RuntimeError(f"ALARM: {self.oom_streak} steps in a row out of memory even at one segment per micro-batch "
                                       f"({self.c['oom_skipped_segments']} segments consumed unlearned): stopping; last error: {err}")
                return {"segs": len(segs), "decisions": 0, "s": time.time() - t_try, "grad_p": float("nan"), "grad_v": float("nan"),
                        "peak_mb": None, "reserved_mb": None, "oom_skipped": True}
            size = max(1, size // 2)
            self.log(f"[impala] CUDA out of memory in a step ({err}): the same {len(segs)} segments again in micro-batches of {size}")
            mbs = [build_mb(segs[i:i + size], dev, self.net.d, self.a, self.a.enc_mb) for i in range(0, len(segs), size)]
        self.oom_streak = 0
        r["peak_mb"] = r["reserved_mb"] = None
        if dev.type == "cuda":
            r["peak_mb"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 20)
            r["reserved_mb"] = round(torch.cuda.max_memory_reserved(dev) / 2 ** 20)
            self.peaks.append((time.time() - self.t0, r["peak_mb"], r["reserved_mb"]))
        return r

    def _step(self, segs: list, mbs: list, ev) -> dict:
        a, dev = self.a, self.dev
        t0 = time.time()
        if ev is not None:
            cur = torch.cuda.current_stream(dev)
            cur.wait_event(ev)
            for mb in mbs:
                for t in mb.tensors:
                    t.record_stream(cur)
        n_total = sum(mb.n_learn for mb in mbs)
        self.seg_per_step[len(segs)] += 1
        s_before = self.steps
        self.opt.zero_grad(set_to_none=True)
        acc: dict = {}                              # device scalars, read once per step (each float() is a stream sync)

        def add(k, v):
            acc[k] = acc[k] + v.detach().double() if k in acc else v.detach().double()
        chk, dstk, dpln, mon = [], [], [], []
        check_ok = self.cur_md5 is not None
        for mb in mbs:
            # the reference first (bot/graph_enc.py: its encoder graph shares the policy's pool, so it must not run between the policy's
            # forward and its backward); it does not depend on the policy's forward
            with torch.no_grad():
                h0r, c0r = self.ref_start(mb)
                lref, _, hin_r, cin_r = seg_forward(self.ref, mb, dev, h0r, c0r)
                self.ref_keep(mb, hin_r, cin_r)
            lp, c, _, _ = seg_forward(self.net, mb, dev, mb.h0, mb.c0)
            V = self.value(c.detach().float()).squeeze(-1)
            Vp = self.value_p(c.detach().float(), mb.priv) if self.value_p is not None else None     # the privileged critic, [D]
            with torch.no_grad():
                Vd = V.detach()
                lpi = lp.detach()[mb.idx]
                vt = VT.vtrace(mb.lmu, lpi, mb.r, mb.g, mb.lam, Vd[mb.idx], Vd[mb.nidx], mb.mask, a.rho_bar, a.c_bar, a.pg_rho_bar)
                Vpd = Vp.detach() if Vp is not None else None
                vtp = VT.vtrace(mb.lmu, lpi, mb.r, mb.g, mb.lam, Vpd[mb.idx], Vpd[mb.nidx], mb.mask, a.rho_bar, a.c_bar, a.pg_rho_bar)                     if Vp is not None else None
            use_p = vtp is not None and a.adv_critic == "p"
            Vb = Vpd if use_p else Vd                   # the baseline the policy's advantages (and UPGO) use
            m = mb.mask
            lpl = lp[mb.idx]
            pg = -((vtp if use_p else vt)["pg_adv"] * lpl * m).sum()
            vl = 0.5 * (((vt["vs"] - V[mb.idx]) ** 2) * m).sum()
            loss = pg + a.vc * vl
            add("pg", pg)
            add("v_loss", vl)
            if vtp is not None:
                vlp = 0.5 * (((vtp["vs"] - Vp[mb.idx]) ** 2) * m).sum()
                loss = loss + a.vc * vlp
                add("v_loss_p", vlp)
                add("V_P", (Vpd[mb.idx] * m).sum())
                add("adv2_p", (vtp["pg_adv"] ** 2 * m).sum())
            # the critic monitor: each critic's values before this step, per game and phase. (5 Nov, perf) kept on the device and read
            # once after the micro-batches (a .cpu() per micro-batch was a host sync each); fed to the monitor in the same order
            mon.append((mb, Vd[mb.idx].float(), Vpd[mb.idx].float() if Vpd is not None else None))
            if a.kl > 0:
                ratio = vt["rho"] * torch.exp(lpl - lpl.detach())
                klt = (O.kl_loss_term(lpl, lref[mb.idx], ratio, a, 1.0) * m).sum()
                loss = loss + klt
                add("kl_term", klt)
                add("kl_lp_lref", ((lpl.detach() - lref[mb.idx]) * m).sum())
            add("adv2_win", (vt["pg_adv"] ** 2 * m).sum())
            for k, name in enumerate(PR.STREAMS):         # the plan pseudo-rewards: each stream its own critic and V-trace
                if not mb.pon_any[k] or (self.pw[k] <= 0 and a.pseudo_vc <= 0):
                    continue
                mk = m * mb.pon[:, k:k + 1]
                Vk = self.pvalue[k](c.detach().float()).squeeze(-1)
                with torch.no_grad():
                    Vkd = Vk.detach()
                    vk = VT.vtrace(mb.lmu, lpi, mb.pr[..., k], mb.g, mb.lam, Vkd[mb.idx], Vkd[mb.nidx], mk, a.rho_bar, a.c_bar, a.pg_rho_bar)
                pgk = -(vk["pg_adv"] * lpl * mk).sum()
                vlk = 0.5 * (((vk["vs"] - Vk[mb.idx]) ** 2) * mk).sum()
                loss = loss + float(self.pw[k]) * pgk + a.pseudo_vc * vlk
                add(f"pg_{name}", pgk)
                add(f"v_loss_{name}", vlk)
                add(f"adv2_{name}", (vk["pg_adv"] ** 2 * mk).sum())
                add(f"n_{name}", mk.sum())
                add(f"r_{name}", (mb.pr[..., k] * mk).sum())
                add(f"V_{name}", (Vkd[mb.idx] * mk).sum())
            if a.upgo > 0:
                with torch.no_grad():
                    Gu = VT.upgo_returns(mb.r, mb.g, Vb[mb.idx], Vb[mb.nidx], m)
                    au = torch.clamp(torch.exp(vt["log_rho"]), max=1.0) * (Gu - Vb[mb.idx])
                pgu = -(au * lpl * m).sum()
                loss = loss + a.upgo * pgu
                add("upgo", pgu)
            (loss / max(1, n_total)).backward()
            with torch.no_grad():
                add("rho", (vt["rho"] * m).sum())
                add("rho_over_bar", ((torch.exp(vt["log_rho"]) > a.rho_bar).float() * m).sum())
                add("V", (Vd[mb.idx] * m).sum())
                add("vs", (vt["vs"] * m).sum())
                add("reward", (mb.r * m).sum())
                if check_ok:      # (5 Nov, perf) -1 where not checked, dropped on the host: x[sel] on the device was a host sync
                    sel = G._h2d(np.array([s.h.get("md5") == self.cur_md5 for s in mb.segs]), dev)[:, None] & (m > 0)
                    chk.append(torch.where(sel, (lpi - mb.lmu).abs(), torch.full_like(lpi, -1.0)).flatten())
                if self.diag_left > 0 and getattr(self.net, "memory", False):
                    lpp, _, _, _ = seg_forward(self.net, mb, dev, mb.h0, mb.c0, stick=torch.ones_like(mb.stick))
                    dstk.append((lpi - mb.lmu).abs()[m > 0])
                    dpln.append((lpp[mb.idx] - mb.lmu).abs()[m > 0])
                    self.c["diag_nonstick_steps"] += mb.n_nonstick
        if self.diag_left > 0:
            self.diag_left -= 1
        # one read for the critic monitor's values and the replay check (row-major, as the masked selection gave them)
        ns = [v.numel() for _mb, v, _vp in mon] + [v.numel() for _mb, _v, v in mon if v is not None]
        host = torch.cat([v.flatten() for _mb, v, _vp in mon] + [v.flatten() for _mb, _v, v in mon if v is not None]
                         + [x.float() for x in chk]).cpu().numpy() if mon or chk else np.zeros(0, np.float32)
        parts = np.split(host, np.cumsum(ns)) if ns else [host]
        vfs, vps, rest = parts[:len(mon)], parts[len(mon):len(ns)], parts[-1]
        vps = iter(vps)
        for (mb, vd_, vp_), vf_np in zip(mon, vfs):
            vf_np = vf_np.reshape(vd_.shape)
            vp_np = next(vps).reshape(vp_.shape) if vp_ is not None else None
            for b, sg in enumerate(mb.segs):
                n_, ep_ = sg.n, sg.h["ep"]
                vals = {"V": vf_np[b, :n_]}
                if vp_np is not None:
                    vals["V_P"] = vp_np[b, :n_]
                self.critic_mon.add(ep_, mb.tau[b, :n_], vals)
                if self.vdump is not None:
                    self.vdump.add(sg, mb.tau[b], vals)
                if sg.done:
                    self.critic_mon.finish(ep_, float(np.asarray(sg.body["reward"], np.float64)[:n_].sum()), step=self.steps)
                elif sg.cut:
                    self.critic_mon.drop(ep_)
        if chk:
            x = rest[rest != -1.0]
            if x.size:
                self.check_abs.append(x)
        if dstk:
            self.diag["stick"].append(torch.cat(dstk).float().cpu().numpy())
            self.diag["plain"].append(torch.cat(dpln).float().cpu().numpy())
        gp = nn.utils.clip_grad_norm_(self.pp, a.max_grad)
        gv = nn.utils.clip_grad_norm_(self.vp, a.max_grad)
        gpv = nn.utils.clip_grad_norm_(self.pvp, a.max_grad)          # 0 when no stream was on (no gradients)
        gvp = nn.utils.clip_grad_norm_(self.vpp, a.max_grad) if self.vpp else torch.zeros(())      # the privileged critic
        step_ok = bool(torch.isfinite(gp)) and bool(torch.isfinite(gv)) and bool(torch.isfinite(gpv)) and bool(torch.isfinite(gvp))
        lag_now = []
        self._stepped = True
        with self.wlock:
            if step_ok:
                self.opt.step()
                self.steps += 1
                if a.lr == 0 and self.frozen_until is not None and self.frozen_until == s_before:
                    self.frozen_until = self.steps      # lr 0: the policy is still the model's
                self.nonfinite_run = 0
                if not self.zero_lr:
                    self.cur_md5 = None
            else:
                self.c["skipped_nonfinite"] += 1
                self.nonfinite_run += 1
        self.opt.zero_grad(set_to_none=True)
        if acc:
            ks = list(acc)
            vals = dict(zip(ks, torch.stack([acc[k] for k in ks]).tolist()))
            for k, v in vals.items():
                self.c["sum_" + k] += v
            if "kl_lp_lref" in vals:
                self.kl_steps.append(vals["kl_lp_lref"] / max(1, n_total))
        now = time.time()
        for s in segs:
            self.ledger.mark(s.raw.host, s.raw.seq)
            lag = self.lag_of(int(s.h.get("v") or 0), s_before)    # policy steps between the weights it was played with and the learner's
            self.lags[lag] += 1
            lag_now.append(lag)
            off = self.clients[s.raw.host].stats.get("clock_off") if s.raw.host in self.clients else None
            if off is not None and s.h.get("t_emit") is not None:
                self.lat_rx.append(s.raw.t_rx - (float(s.h["t_emit"]) + off))
                self.lat_learn.append(now - (float(s.h["t_emit"]) + off))
            if s.h.get("t_first") is not None and s.h.get("t_emit") is not None:
                self.seg_wall.append(float(s.h["t_emit"]) - float(s.h["t_first"]))
            self.c["seg_bytes"] += len(s.raw.blob)
        self.c["learned_segments"] += len(segs)
        self.c["learned_decisions"] += n_total
        self.c["episodes_done"] += sum(1 for s in segs if s.done)
        self.c["episodes_cut"] += sum(1 for s in segs if s.cut)
        self.c["train_s"] += time.time() - t0
        return {"segs": len(segs), "decisions": n_total, "s": time.time() - t0, "grad_p": float(gp), "grad_v": float(gv)}

    # ---------------------------------------------------------------- weights out
    def snapshot(self):
        with self.wlock:
            st = {k: v.detach().to("cpu", copy=True) for k, v in self.net.state_dict().items()}
            vl = {k: v.detach().to("cpu", copy=True) for k, v in self.value.state_dict().items()}
            return self.steps, st, vl

    def publish(self) -> dict:
        a = self.a
        t0 = time.time()
        v, st, vl = self.snapshot()
        f32 = (st, vl)
        fp16 = bool(getattr(a, "publish_fp16", 0))
        if fp16:
            st, vl = half_state(st), half_state(vl)
        md5 = content_md5(st, vl)
        local = os.path.join(a.run, "weights", f"{md5}.pt")
        if not os.path.isfile(local):
            tmp = local + ".tmp"
            torch.save({"cfg": self.cfg, "state": st, "value": vl}, tmp)
            os.replace(tmp, local)
            if fp16 and a.register_every > 0:      # the registry keeps the learner's own float32 weights, not the rounded ones the actors play
                tmp = local + ".f32.tmp"
                torch.save({"cfg": self.cfg, "state": f32[0], "value": f32[1]}, tmp)
                os.replace(tmp, local[:-3] + ".f32.pt")
            olds = sorted((os.path.getmtime(os.path.join(a.run, "weights", f)), f) for f in os.listdir(os.path.join(a.run, "weights"))
                          if f.endswith(".pt"))
            for _, f in olds[:-8]:
                try:
                    os.remove(os.path.join(a.run, "weights", f))
                except OSError:
                    pass
        prev = self.last_pub["local"] if self.last_pub and self.last_pub["local"] != local else (self.last_pub or {}).get("prev")
        self.last_pub = {"v": v, "md5": md5, "local": local, "prev": prev}
        res = self.push_to(self.hosts, v, md5, local, prev)
        with self.wlock:
            if (self.zero_lr or self.steps == v) and not fp16:      # fp16: the actors' weights are not the learner's, no replay check against them
                self.cur_md5 = md5
        row = {"v": v, "md5": md5, "s": round(time.time() - t0, 2), "ok": sorted(h for h, r in res.items() if r["ok"]),
               "skipped": sorted(h for h, r in res.items() if r.get("skipped")), "failed": {h: r["err"][-120:] for h, r in res.items() if not r["ok"]},
               "push_s": {h: r["s"] for h, r in res.items()}, "t": round(time.time() - self.t0, 1)}
        self.pub.append(row)
        self.log(f"[impala] published v{v} md5 {md5[:8]} in {row['s']} s: ok {row['ok']} (skipped {row['skipped']})"
                 + (f" FAILED {row['failed']}" if row["failed"] else ""))
        self.weights_alarm()
        return row

    def push_to(self, hosts: list, v: int, md5: str, local: str, prev: str = None) -> dict:
        """weights/<md5>.pt and then LATEST.json (v, md5) on these hosts (bot/broadcast.py push); host_v follows every success."""
        a = self.a
        if self.local:                           # the weights file is already in <run>/weights; the actors read LATEST.json beside it
            latest = {"v": v, "md5": md5, "path": local, "t": round(time.time(), 3), "run": os.path.basename(a.run)}
            tmp = os.path.join(a.run, f"LATEST.json.tmp.{os.getpid()}")
            with open(tmp, "w") as f:
                json.dump(latest, f)
            os.replace(tmp, os.path.join(a.run, "LATEST.json"))
            for h in hosts:
                self.host_v[h] = v
            return {h: {"ok": True, "s": 0.0, "err": ""} for h in hosts}

        def after(h):
            rr = self.rrun(h)
            latest = json.dumps({"v": v, "md5": md5, "path": f"{rr}/weights/{md5}.pt", "t": round(time.time(), 3), "run": os.path.basename(a.run)})
            return (f"printf %s {shlex.quote(latest)} > {rr}/LATEST.json.tmp.$$ && mv -f {rr}/LATEST.json.tmp.$$ {rr}/LATEST.json && "
                    f"{{ ls -1t {rr}/weights/*.pt 2>/dev/null | tail -n +6 | xargs -r rm -f; true; }}")
        res: dict = {}
        by_host: dict = {}
        for h in hosts:
            by_host.setdefault(f"{self.rrun(h)}/weights/{md5}.pt", []).append(h)
        for dest, hs in by_host.items():
            kw = {"argv_of": self.bc_argv_of} if self.bc_argv_of is not None else {}
            if getattr(a, "delta_publish", 0) and prev and os.path.isfile(prev):      # lossless delta against the previous version (bot/broadcast.py)
                kw["base"] = lambda h, prev=prev: (prev, f"{self.rrun(h)}/weights/{os.path.basename(prev)}")
            res.update(BC.push(hs, local, dest, after=after, timeout=900, **kw))
        for h, r in res.items():
            if r["ok"]:
                self.host_v[h] = v
        return res

    def hosts_behind(self) -> list:
        """The hosts whose LATEST.json does not name the last published version (a push to them failed)."""
        if self.last_pub is None:
            return []
        return [h for h in self.hosts if self.host_v.get(h) != self.last_pub["v"]]

    def pubs_behind(self) -> dict:
        """host -> how many published versions are newer than the one it holds (0: up to date)."""
        vs = sorted({int(r["v"]) for r in self.pub})
        return {h: sum(1 for v in vs if self.host_v.get(h) is None or v > self.host_v[h]) for h in self.hosts}

    def republish(self, hs: list) -> dict:
        """The last published version again, to the hosts that missed it only."""
        lp = self.last_pub
        t0 = time.time()
        res = self.push_to(hs, lp["v"], lp["md5"], lp["local"], lp.get("prev"))
        ok = sorted(h for h, r in res.items() if r["ok"])
        self.c["republished"] += len(ok)
        self.c["republish_failed"] += len(res) - len(ok)
        if ok:
            self.log(f"[impala] republished v{lp['v']} md5 {lp['md5'][:8]} in {round(time.time() - t0, 2)} s to {ok}"
                     + (f"; still behind {sorted(set(hs) - set(ok))}" if len(ok) < len(hs) else ""))
        self.weights_alarm()
        return res

    def weights_alarm(self) -> None:
        """RAISE / CLEAR HOST-WEIGHTS-STALE in alerts.log (util_monitor's) on a change: a host more than PUB_ALARM_BEHIND publishes behind."""
        late = {h: n for h, n in self.pubs_behind().items() if n > PUB_ALARM_BEHIND}
        text = ", ".join(f"{h} holds v{self.host_v.get(h)} ({n} publishes behind)" for h, n in sorted(late.items()))
        on = bool(late)
        if bool(self.alarms.get("HOST-WEIGHTS-STALE")) == on:
            return
        was = self.alarms.get("HOST-WEIGHTS-STALE")
        self.alarms["HOST-WEIGHTS-STALE"] = text if on else None
        name = os.path.basename(os.path.normpath(self.a.run))
        line = (f"RAISE HOST-WEIGHTS-STALE learner {name} at v{self.last_pub['v']}: {text}; the actors there play stale weights" if on
                else f"CLEAR HOST-WEIGHTS-STALE (was: {was})")
        try:
            with open(ALERTS, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {line}\n")
        except OSError:
            pass
        self.log(f"[impala] {line}")

    def final_publish(self) -> None:
        """The run's last version on every host before it ends, a host that misses it retried every PUBLISH_RETRY_S up to FINAL_PUBLISH_S
        (the next block's actors start from what the hosts hold)."""
        try:
            self.publish()
            t_end = time.time() + FINAL_PUBLISH_S
            while self.hosts_behind() and time.time() < t_end:
                time.sleep(PUBLISH_RETRY_S)
                self.republish(self.hosts_behind())
            if self.hosts_behind():
                self.log(f"[impala] final publish: {self.hosts_behind()} still behind v{self.last_pub['v']} after {FINAL_PUBLISH_S:.0f} s")
        except Exception as e:
            self.c["publish_errors"] += 1
            self.log(f"[impala] final publish failed: {e!r}")

    def register(self, row: dict) -> dict:
        """A published version into the model registry (the canonical tools/register_model.py: kind intermediate, parent the init model's
        file md5, a copy in its archive), and a line in <run>/registered.jsonl (the SPRT check's queue). A failure is logged, never fatal."""
        a = self.a
        path = os.path.join(a.run, "weights", f"{row['md5']}.pt")
        if getattr(a, "publish_fp16", 0):
            path = path[:-3] + ".f32.pt"
        name = f"{a.register_name or 'rl_' + os.path.basename(os.path.normpath(a.run))}_s{row['v']}"
        fmd5 = file_md5(path)
        cmd = [sys.executable, a.register_tool, path, "--name", name, "--parent", self.model_md5, "--kind", "intermediate",
               "--recipe", f"rl=impala lr={a.lr} value_lr={a.value_lr} value_lr_p={self.vlr_p} kl={a.kl} upgo={a.upgo} steps={row['v']} batch={a.batch}",
               "--why", f"system 3 RL version (steps {row['v']}, run {os.path.basename(os.path.normpath(a.run))})"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
            rc, out = p.returncode, (p.stdout + p.stderr)[-300:]
        except Exception as e:
            rc, out = -1, repr(e)[:300]
        rec = {"v": row["v"], "md5": row["md5"], "file_md5": fmd5, "name": name, "path": path,
               "archive": f"{a.register_archive.rstrip('/')}/{name}__{fmd5[:8]}.pt", "rc": rc, "out": out, "t": round(time.time(), 1)}
        with open(os.path.join(a.run, "registered.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.reg_last = int(row["v"])
        self.c["registered" if rc == 0 else "register_failed"] += 1
        self.log(f"[impala] registered v{row['v']} as {name}: rc {rc}" + ("" if rc == 0 else f" {out[-160:]!r}"))
        return rec

    def publisher(self) -> None:
        """A publish every --publish-s; between them, a host that missed the last one is sent it again every PUBLISH_RETRY_S (6 Nov)."""
        t_next = time.time() + self.a.publish_s
        while True:
            wait = t_next - time.time()
            if self.hosts_behind():
                wait = min(wait, PUBLISH_RETRY_S)
            if self.halt.wait(max(0.0, wait)):
                return
            try:
                if time.time() >= t_next:
                    t_next = time.time() + self.a.publish_s * NB.publish_factor()      # the daily byte budget stretches the interval (bot/netbudget.py)
                    row = self.publish()
                    if self.a.register_every > 0 and row["v"] - self.reg_last >= self.a.register_every:
                        self.register(row)
                elif self.hosts_behind():
                    self.republish(self.hosts_behind())
            except Exception as e:
                self.c["publish_errors"] += 1
                self.log(f"[impala] publish failed: {e!r}")

    # ---------------------------------------------------------------- checkpoint (then the acks)
    def checkpoint(self) -> None:
        a = self.a
        t0 = time.time()
        cpu = lambda sd: {k: v.detach().cpu() for k, v in sd.items()}
        led = self.ledger.state()
        ck = {"cfg": self.cfg, "state": cpu(self.net.state_dict()), "value": cpu(self.value.state_dict()), "pvalue": cpu(self.pvalue.state_dict()),
              **({"value_p": cpu(self.value_p.state_dict())} if self.value_p is not None else {}),
              "opt": self.opt.state_dict(), "inits": dict(self.inits),
              "steps": self.steps, "frozen_until": self.frozen_until, "ledger": led, "model": a.model, "t": time.time()}
        tmp = os.path.join(a.run, "last.pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, os.path.join(a.run, "last.pt"))
        for h, cl in self.clients.items():         # only now may the hosts delete what this checkpoint consumed
            w = led.get(h, {"w": 0})["w"]
            if w:
                cl.ack(w)
        self.c["ckpt_s"] += time.time() - t0
        self.c["ckpts"] += 1

    # ---------------------------------------------------------------- GPU sampling and status
    def gpu_sampler(self) -> None:
        while not self.halt.wait(5.0):
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
                u, mu = [float(x) for x in o.split(",")]
                self.gpu_samples.append((time.time() - self.t0, u, mu))
            except Exception:
                pass

    def status(self, final: bool = False) -> dict:
        el = time.time() - self.t0
        qn, qb = self.queue.depth()
        prev = self.status_rows[-1] if self.status_rows else {"t": 0.0, "learned_segments": 0, "rx_bytes": 0, "steps": 0, "learned_decisions": 0}
        rx = sum(cl.stats["bytes"] for cl in self.clients.values())
        dt = max(1e-6, el - prev["t"])
        lags = sorted(self.lags.elements())
        pct = lambda xs, q: (round(float(np.percentile(xs, q)), 2) if len(xs) else None)
        gs = [u for t, u, _ in self.gpu_samples if t > el - 60]
        hosts = {}
        q_fresh = self.queue.count_by_host(lambda it: it.v is None or self.lag_of(it.v) <= self.a.max_lag)
        for h, cl in self.clients.items():
            s = cl.stats.get("stat") or {}
            u_fresh = fresh_unsent(s, lambda v: self.lag_of(v) <= self.a.max_lag)
            hosts[h] = {"frames": cl.stats["frames"], "MB": round(cl.stats["bytes"] / 2 ** 20, 2), "connects": cl.stats["connects"],
                        "unsent": s.get("unsent"), "journal": s.get("journal"), "acked": s.get("acked"), "missing": cl.stats["missing"],
                        "dups": cl.stats["dups"], "bad_sum": cl.stats["bad_sum"],
                        "clock_off": None if cl.stats["clock_off"] is None else round(cl.stats["clock_off"], 3),
                        "stat_age": None if not s else round(time.time() - s.get("t_pc", time.time()), 1),
                        # (6 Nov) what the learner will still learn from this host: its queued and unsent segments inside the policy
                        # window (lag <= --max-lag); bot/rl_actors.py caps each host's games on it, so a stale pile never holds a game
                        "queued_fresh": q_fresh.get(h, 0), "unsent_fresh": u_fresh,
                        "fresh": q_fresh.get(h, 0) + (u_fresh or 0),
                        "weights_v": self.host_v.get(h)}
        row = {"t": round(el, 1), "steps": self.steps, "learned_segments": self.c["learned_segments"], "learned_decisions": self.c["learned_decisions"],
               "rx_bytes": rx, "seg_s": round((self.c["learned_segments"] - prev["learned_segments"]) / dt, 3),
               "dec_s": round((self.c["learned_decisions"] - prev["learned_decisions"]) / dt, 1),
               "rx_MB_s": round((rx - prev["rx_bytes"]) / 2 ** 20 / dt, 3), "steps_s": round((self.steps - prev["steps"]) / dt, 3),
               "queue_n": qn, "queue_MB": round(qb / 2 ** 20, 2), "ready": len(self.ready),
               "lag_p50": pct(lags, 50), "lag_p90": pct(lags, 90), "lag_max": lags[-1] if lags else None,
               "vram_step_peak_MB_60s": max((pk for t_, pk, _r in self.peaks if t_ > el - 60), default=None),
               "vram_step_reserved_MB_60s": max((rv for t_, _p, rv in self.peaks if t_ > el - 60), default=None),
               "gpu_util_60s": round(float(np.mean(gs)), 1) if gs else None, "hosts": hosts,
               "backlog_fresh": sum(x["fresh"] for x in hosts.values()),
               "weights": {"v": None if self.last_pub is None else self.last_pub["v"], "behind": self.pubs_behind()},
               "pseudo": self.pseudo_summary(),
               "critic": self.critic_mon.summary(),
               # the KL stop rule's own number (mean per-decision log pi - log pi_ref over the last 5 steps) and the run's per-decision means
               "kl_last5": round(float(np.mean(self.kl_steps)), 5) if self.kl_steps else None,
               "segments_per_step": dict(sorted(self.seg_per_step.items())),
               "per_decision": {k[4:]: round(v / max(1, self.c["learned_decisions"]), 6) for k, v in self.c.items()
                                if k in ("sum_pg", "sum_v_loss", "sum_kl_lp_lref", "sum_kl_term", "sum_reward", "sum_V")},
               "counts": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sorted(self.c.items()) if not k.startswith("sum_")}}
        self.status_rows.append(row)
        if not final:
            self.log(f"[impala] {int(el // 60)}:{int(el % 60):02d} step {self.steps} seg {row['learned_segments']} ({row['seg_s']}/s, {row['dec_s']} dec/s) "
                     f"rx {row['rx_MB_s']} MB/s queue {qn} ({row['queue_MB']} MB) ready {row['ready']} lag p50/p90/max {row['lag_p50']}/{row['lag_p90']}/"
                     f"{row['lag_max']} GPU {row['gpu_util_60s']}% backlog " + " ".join(f"{h}:{x['unsent']}" for h, x in hosts.items()))
        try:
            with open(os.path.join(self.a.run, "status.json.tmp"), "w") as f:
                json.dump(row, f, indent=1)
            os.replace(os.path.join(self.a.run, "status.json.tmp"), os.path.join(self.a.run, "status.json"))
        except OSError:
            pass
        return row

    def pseudo_summary(self) -> dict:
        """The plan pseudo-rewards as learned: per stream its weight, the share of learned decisions in games where it was on, the
        reward it handed out, the RMS of its V-trace advantage on those decisions, its critic's loss and mean value; and the win-loss
        advantage's RMS over every learned decision (the scale the pseudo terms are to stay well under)."""
        import math
        nd = max(1, self.c["learned_decisions"])
        out = {"win_adv_rms": round(math.sqrt(self.c.get("sum_adv2_win", 0.0) / nd), 5), "vc": self.a.pseudo_vc}
        for k, name in enumerate(PR.STREAMS):
            nk = self.c.get(f"sum_n_{name}", 0.0)
            out[name] = {"w": float(self.pw[k]), "on_share": round(nk / nd, 4), "reward_sum": round(self.c.get(f"sum_r_{name}", 0.0), 5),
                         "adv_rms": round(math.sqrt(self.c.get(f"sum_adv2_{name}", 0.0) / nk), 5) if nk else None,
                         "v_loss_mean": round(self.c.get(f"sum_v_loss_{name}", 0.0) / nk, 6) if nk else None,
                         "V_mean": round(self.c.get(f"sum_V_{name}", 0.0) / nk, 5) if nk else None}
        return out

    def summary(self) -> dict:
        a = self.a
        el = time.time() - self.t0
        lags = sorted(self.lags.elements())
        pct = lambda xs, qs: {f"p{q}": round(float(np.percentile(xs, q)), 3) for q in qs} if len(xs) else {}
        chk = np.concatenate(self.check_abs) if self.check_abs else np.zeros(0)
        dst = np.concatenate(self.diag["stick"]) if self.diag["stick"] else np.zeros(0)
        dpl = np.concatenate(self.diag["plain"]) if self.diag["plain"] else np.zeros(0)
        gs = [u for t, u, _ in self.gpu_samples if t > a.warmup_s]
        n = max(1, self.c["learned_decisions"])
        rx = sum(cl.stats["bytes"] for cl in self.clients.values())
        frames = sum(cl.stats["frames"] for cl in self.clients.values())
        md5_end = content_md5(self.net.state_dict(), self.value.state_dict())
        out = {"run": a.run, "model": a.model, "hosts": self.hosts, "seconds": round(el, 1), "steps": self.steps, "lr": a.lr, "value_lr": a.value_lr,
               "value_lr_p": self.vlr_p, "inits": dict(self.inits),
               "learned_segments": self.c["learned_segments"], "learned_decisions": self.c["learned_decisions"],
               "segments_per_s": round(self.c["learned_segments"] / max(1e-6, el), 4), "decisions_per_s": round(self.c["learned_decisions"] / max(1e-6, el), 2),
               "rx_MB": round(rx / 2 ** 20, 2), "rx_MB_per_s": round(rx / 2 ** 20 / max(1e-6, el), 4), "frames": frames,
               "seg_kB_mean": round(self.c["seg_bytes"] / max(1, self.c["learned_segments"]) / 1024, 1),
               "decisions_per_segment": round(self.c["learned_decisions"] / max(1, self.c["learned_segments"]), 2),
               "queue_peak_n": self.queue.peak_n, "queue_peak_MB": round(self.queue.peak_bytes / 2 ** 20, 2), "queue_full_waits": self.queue.full_waits,
               "queue_depth_samples": [(r["t"], r["queue_n"], r["queue_MB"]) for r in self.status_rows],
               "staleness_steps": {"hist": dict(sorted(Counter(lags).items())), **pct(lags, (50, 90, 99)), "max": lags[-1] if lags else None,
                                   "dropped_over_max_lag": self.c["stale_dropped"], "max_lag": a.max_lag, "frozen_until": self.frozen_until},
               "vram_step_peak_MB": {"alloc_max": max((pk for _t, pk, _r in self.peaks), default=None),
                                     "alloc_p50": round(float(np.median([pk for _t, pk, _r in self.peaks])), 1) if self.peaks else None,
                                     "reserved_max": max((rv for _t, _p, rv in self.peaks), default=None)},
               "oom": {"steps_retried": self.c["oom"], "segments_skipped": self.c["oom_skipped_segments"], "prefetch_retries": self.c["oom_prefetch"],
                       "seconds_lost": round(self.c["oom_s"], 1)},
               "latency_s": {"rx": pct(self.lat_rx, (50, 90, 99)), "to_learn": pct(self.lat_learn, (50, 90, 99)), "segment_wall": pct(self.seg_wall, (50, 90))},
               "gpu_util": {"mean_after_warmup": round(float(np.mean(gs)), 1) if gs else None, "samples": len(gs),
                            "p10": round(float(np.percentile(gs, 10)), 1) if gs else None, "p90": round(float(np.percentile(gs, 90)), 1) if gs else None,
                            "vram_peak_MB": max((mu for _, _, mu in self.gpu_samples), default=None),
                            "torch_peak_MB": round(torch.cuda.max_memory_allocated() / 2 ** 20) if self.dev.type == "cuda" else None},
               "train_s": round(self.c["train_s"], 1), "train_share": round(self.c["train_s"] / max(1e-6, el), 3), "prefetch_s": round(self.c["prefetch_s"], 1),
               "replay_check": {"decisions": int(chk.size), "max_abs": round(float(chk.max()), 7) if chk.size else None,
                                "mean_abs": round(float(chk.mean()), 8) if chk.size else None, "p99": round(float(np.percentile(chk, 99)), 7) if chk.size else None,
                                "over_1e-3": int((chk > 1e-3).sum())},
               "books_kept_diag": {"hist": self.cfg.get("hist"), "decisions": int(dst.size),
                                   "stick_recurrence": {"max_abs": round(float(dst.max()), 6) if dst.size else None, "mean_abs": round(float(dst.mean()), 7) if dst.size else None},
                                   "plain_lstm_every_decision": {"max_abs": round(float(dpl.max()), 6) if dpl.size else None,
                                                                 "mean_abs": round(float(dpl.mean()), 7) if dpl.size else None,
                                                                 "over_1e-3": int((dpl > 1e-3).sum())}},
               "loss_means": {k[4:]: round(v / n, 6) for k, v in self.c.items() if k.startswith("sum_")},
               "pseudo": self.pseudo_summary(), "critic": self.critic_mon.summary(), "priv_critic": int(getattr(a, "priv_critic", 0)),
               "adv_critic": getattr(a, "adv_critic", "f"),
               "segments_per_step": dict(sorted(self.seg_per_step.items())), "min_batch": a.min_batch,
               "counts": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sorted(self.c.items()) if not k.startswith("sum_")},
               "publishes": self.pub, "weights_md5_start": self.md5_start, "weights_md5_end": md5_end,
               "weights_unchanged": md5_end == self.md5_start, "first_errors": self.first_err,
               "hosts_end": self.status_rows[-1]["hosts"] if self.status_rows else {}, "ledger": self.ledger.state()}
        return out

    # ---------------------------------------------------------------- the loop
    def run(self) -> dict:
        a = self.a
        stop_file = os.path.join(a.run, "STOP")
        if os.path.exists(stop_file):
            os.remove(stop_file)
        self.publish()                               # v0 (or the resumed weights): LATEST.json on every host before an actor reads it
        self.start_streams()
        th = [threading.Thread(target=self.prefetch, daemon=True, name="prefetch"),
              threading.Thread(target=self.publisher, daemon=True, name="publish")]
        if self.dev.type == "cuda":
            th.append(threading.Thread(target=self.gpu_sampler, daemon=True, name="gpu"))
        for t in th:
            t.start()
        t_end = self.t0 + a.max_minutes * 60 if a.max_minutes > 0 else float("inf")
        t_stat = t_ck = time.time()
        why = ""
        try:
            while True:
                if time.time() >= t_end:
                    why = f"--max-minutes {a.max_minutes}"
                    break
                if os.path.exists(stop_file):
                    why = "STOP file"
                    break
                if a.max_steps > 0 and self.steps >= a.max_steps:
                    why = f"--max-steps {a.max_steps}"
                    break
                if self.halt.is_set():
                    why = "a thread died: " + "; ".join(f"{k}: {v[-300:]}" for k, v in self.first_err.items() if k == "prefetch")
                    break
                b = self.next_batch(timeout=1.0)
                if b is not None:
                    r = self.train(*b)
                    if self.steps % 20 == 0:
                        self.log(f"[impala] step {self.steps}: {r['segs']} segments, {r['decisions']} decisions in {r['s']:.2f} s, "
                                 f"peak VRAM {r.get('peak_mb')} MB allocated, {r.get('reserved_mb')} MB reserved")
                    why = stop_rule(self.nonfinite_run, list(self.kl_steps), a.stop_nonfinite, a.kl_stop)
                    if why:
                        break
                now = time.time()
                if now - t_stat >= a.stat_s:
                    t_stat = now
                    self.status()
                if now - t_ck >= a.ckpt_s:
                    t_ck = now
                    self.checkpoint()
        finally:
            self.halt.set()
            for t in th:
                t.join(30)
            self.checkpoint()                       # what was learned is consumed: its acks go out on the streams still open
            time.sleep(1.0)
            for cl in self.clients.values():
                cl.stop()
            if why.startswith(("--max-steps", "--max-minutes", "STOP file")):
                self.final_publish()                # a clean stop: the hosts hold the run's last version (never after a stop rule's blow-up)
            self.status(final=True)
            out = self.summary()
            out["stop"] = why
            with open(os.path.join(a.run, "summary.json"), "w") as f:
                json.dump(out, f, indent=1, default=str)
            self.log(f"[impala] done ({why}): {out['steps']} steps, {out['learned_segments']} segments ({out['segments_per_s']}/s), "
                     f"{out['rx_MB']} MB ({out['rx_MB_per_s']} MB/s), GPU {out['gpu_util']['mean_after_warmup']}%, weights unchanged "
                     f"{out['weights_unchanged']}, replay check max {out['replay_check']['max_abs']}; {os.path.join(a.run, 'summary.json')}")
            self.lock.release()                     # an owned lock only (under train_local rl the launcher's is inherited, not released)
        return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m bot.impala", description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="the learner's folder on the PC (last.pt, weights/, status.json, summary.json)")
    ap.add_argument("--model", required=True, help="the start and the KL anchor (an imitation model)")
    ap.add_argument("--local", action="store_true", help="LOCAL MODE (7 Nov, no home network): ONE pseudo host 'pc', its spool <run>/spool_pc is read "
                    "by a local `bot.stream serve` (no ssh), the published weights are only LATEST.json in --run (actors on this PC: bot/local_actors.py); "
                    "--hosts/--remote-run/--tree are not needed")
    ap.add_argument("--hosts", default="")
    ap.add_argument("--remote-run", default="", help="the run's folder on every host ({host} is replaced): LATEST.json, weights/, spool_<host>/")
    ap.add_argument("--tree", default="", help="the code on the hosts (v7_gate push_tree: /scratch/user/gate/trees/<sha12>)")
    ap.add_argument("--host-py", default=HOST_PY)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16, help="segments per step at most (whatever has arrived, up to this)")
    ap.add_argument("--mb", type=int, default=1, help="segments per forward/backward. Measured 5 Nov, v7 model, 16 x 64-decision segments "
                                                     "(tools/learner_bench.py): 1 -> 3.9 segments/s, peak 1.33 GB; 2 -> 6.9/s, 2.40 GB; 3 with "
                                                     "--recompute 1 -> 8.8/s, 2.43 GB; 4 does not fit --gpu-cap-gb 3.5 (docs/RL_PIPELINE.md)")
    ap.add_argument("--enc-mb", type=int, default=256)
    ap.add_argument("--enc-graphs", type=int, default=0, help="1: the encoder of a one-group micro-batch as CUDA graphs (bot/graph_enc.py, 5 Nov); "
                    "0 or WARROOM_ENC_GRAPHS=0: eager")
    ap.add_argument("--recompute", type=int, default=0,
                    help="1: the encoder layers and the location head recomputed in the backward (the same values): about a third less GPU "
                         "memory per segment for ~8%% more time, so a bigger --mb fits --gpu-cap-gb (tools/learner_bench.py, 5 Nov)")
    ap.add_argument("--ahead", type=int, default=2, help="batches the prefetch thread prepares ahead")
    ap.add_argument("--wait-s", type=float, default=2.0, help="the longest wait for a batch's first segment")
    ap.add_argument("--min-batch", type=int, default=0, help="segments a step waits for (at most --min-batch-wait-s) before it learns; "
                    "0 = whatever has arrived (before 5 Nov). A real run sets it to --batch: an Adam step moves the weights by about lr "
                    "whatever the batch, so small batches move the policy further per segment")
    ap.add_argument("--min-batch-wait-s", type=float, default=120.0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--value-lr", type=float, default=0.0)
    ap.add_argument("--approved", default="", help="lr > 0: explicit approval (quoted, with the date); refused without")
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95, help="V-trace's lambda (the c_t factor; 1 = the paper's main case), as online --lam")
    ap.add_argument("--decision-s", type=float, default=20.0)
    ap.add_argument("--time-discount", type=int, default=1)
    ap.add_argument("--rho-bar", type=float, default=1.0)
    ap.add_argument("--c-bar", type=float, default=1.0)
    ap.add_argument("--pg-rho-bar", type=float, default=1.0)
    ap.add_argument("--vc", type=float, default=1.0, help="the value loss weight (0.5 (v_s - V)^2 per decision)")
    ap.add_argument("--kl", type=float, default=0.10)
    ap.add_argument("--kl-est", choices=("k1", "k3"), default="k1")
    ap.add_argument("--upgo", type=float, default=0.0, help="AlphaStar's UPGO on the win-loss stream; only after the critic gate "
                    "(DESIGN_NOTES G2: Hard [0,300) AUC >= 0.70, |bias| <= 0.10): with a flat critic it is a Monte-Carlo return")
    ap.add_argument("--priv-critic", type=int, default=0, help="1: train the privileged critic V_P (bot/priv_critic.py inputs, the actors' "
                    "segments carry them) next to V; the critic monitor reports both")
    ap.add_argument("--adv-critic", choices=("f", "p"), default="f", help="the win-loss advantage's baseline: f = V (bot view), p = V_P "
                    "(only after its gate, DESIGN_NOTES G1)")
    ap.add_argument("--dump-values", type=int, default=0, help="N > 0: write V, V_P and own-state counts per decision of the first N segments scored "
                    "to <run>/value_dump/ (bot/value_dump.py; diagnostics only)")
    ap.add_argument("--critic-window", type=int, default=300, help="games in the critic monitor's window")
    ap.add_argument("--value-lr-p", type=float, default=-1.0, help="V_P's own lr (its AdamW group); < 0 = --value-lr. DESIGN_NOTES 5 Nov ~13:50 "
                    "rec. 3: 1e-4 (an offline-fitted V_P kept G2 online at 1e-4 and 1e-5; at 1e-3 it lost the early game's ranking)")
    ap.add_argument("--priv-init", default="", help="with --priv-critic 1: V_P's start, a fitted bot/priv.PrivCritic state (tools/critic/critic_fit.py "
                    "--models pc_v1 --save-models DIR: pc_v1_<split>.pt) in place of warm_start(V); applied once per file (the checkpoint "
                    "records its md5: a restart with the same file keeps the trained V_P, a new file restarts V_P from it with fresh moments)")
    ap.add_argument("--value-init", default="", help="V's start, a fitted mlp(d, d, 1) state (critic_fit f_refit_<split>.pt); applied once "
                    "per file, as --priv-init")
    ap.add_argument("--pseudo-w", default=",".join(f"{w:g}" for w in PR.W_PG),
                    help=f"policy-gradient weights of the plan pseudo-rewards {PR.STREAMS} (bot/plan_reward.py: AlphaStar's 4 : 6 : 6 x 1/16); "
                    "a stream counts only in games the actors drew it in (rl_actor --pseudo-p)")
    ap.add_argument("--pseudo-vc", type=float, default=1.0, help="the pseudo-reward critics' loss weight (AlphaStar: 1.0 each)")
    ap.add_argument("--max-lag", type=int, default=256, help="SGD steps: a segment played with older weights is dropped (counted)")
    ap.add_argument("--queue-mb", type=float, default=256.0, help="the RAM queue's byte bound (smoke2: 213 kB per segment, 1200 segments)")
    ap.add_argument("--queue-n", type=int, default=4000)
    ap.add_argument("--window", type=int, default=16, help="frames in flight per host stream (credit)")
    ap.add_argument("--delta-publish", type=int, default=0, help="1: publish a lossless delta against the previous version to hosts that hold it (~0.4 of the bytes)")
    ap.add_argument("--wire-z", type=int, default=0, help="1: hosts send segments lzma-compressed (lossless, ~5x fewer bytes; bot/stream.py --zwire)")
    ap.add_argument("--publish-fp16", type=int, default=0, help="1: weights go to the hosts rounded to float16 (half the bytes; the actors expand them to float32 "
                                                                "on load, the learner keeps float32; V-trace corrects the difference via the logged behaviour log-probs)")
    ap.add_argument("--publish-s", type=float, default=60.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop (cleanly, as --max-minutes) once the learner's step count reaches this "
                    "(0 = no limit): a block measured in policy steps, not wall time")
    ap.add_argument("--frozen-lag", type=int, default=1, help="1: a segment's lag counts policy steps only (steps - max(v, frozen_until), the "
                    "last step at which the policy still equalled its model); 0: steps - v")
    ap.add_argument("--publish-mbps", type=float, default=0.0, help="the publishes' upload cap from the PC in MB/s over all hosts (bot/broadcast "
                    "set_rate; 0 = none). 5 Nov: 4 x 36 MB at once filled the uplink 32-80 s a minute and the hosts' ssh sessions dropped")
    ap.add_argument("--ckpt-s", type=float, default=120.0)
    ap.add_argument("--stat-s", type=float, default=10.0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--warmup-s", type=float, default=60.0)
    ap.add_argument("--diag-batches", type=int, default=10, help="batches with the books_kept diagnostic (an extra no-grad forward)")
    ap.add_argument("--gpu-cap-gb", type=float, default=2.0, help="the CUDA allocator's cap; on Windows it is also the learner's GPU share "
                    "of the commit charge (1 GB reserved = 1 GB committed). smoke2 (--mb 1): torch peak 1483 MB")
    ap.add_argument("--stop-nonfinite", type=int, default=3, help="stop after this many steps in a row with non-finite gradients (0 = never)")
    ap.add_argument("--kl-stop", type=float, default=0.0, help="stop when the mean per-decision log pi - log pi_ref of the last 5 steps is over "
                    "this (a KL blow-up; 0 = never)")
    ap.add_argument("--register-every", type=int, default=0, help="register a published version in the model registry every N steps (0 = never)")
    ap.add_argument("--register-tool", default=r"C:\Users\you\WarRoom\tools\register_model.py", help="the canonical registry's tool")
    ap.add_argument("--register-archive", default="C:/WarRoomBot/models", help="register_model's archive (for registered.jsonl)")
    ap.add_argument("--register-name", default="", help="name prefix (default rl_<run folder>); the version is _s<steps>")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    L = Learner(a)
    out = L.run()
    return 0 if out.get("stop", "").startswith(("--max-minutes", "--max-steps", "STOP")) else 1


if __name__ == "__main__":
    sys.exit(main())
