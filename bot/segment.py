"""Actor side of system 3 (docs/RL_PIPELINE.md): a game cut into fixed-length segments of T kept decisions while it is played (IMPALA's
unrolls, Espeholt et al. 2018, Sec. 3), each written to the host's spool the moment it is complete, with everything the learner needs:

  per decision   the tape (bot/gpu_learner.Recorder's record: encoder inputs, draws with their masks), recorded INLINE by replaying the
                 row through a stub-net Recorder right after the real Policy played it (the same Python, so the same masks), the behaviour
                 log-probability mu ("played"), the reward, the frame, and "stick": whether this decision's memory step is the input of the
                 next one (False when the Policy discarded the step: an order not sent, or one the game refused, imitate.Policy.act /
                 _books_refused for hist "kept" models; read from the identity of the Policy's LSTM state objects, never assumed)
  per segment    the LSTM state the segment starts from (the actor's own: IMPALA, and R2D2's stored state, Kapturowski et al. 2019),
                 the weights version and md5 it was played with, the bootstrap decision (the next segment's first: its value is V(x_T)),
                 first / done / cut flags, code and cfg md5s, timing

A game's last segment ends at the game's end: done (won, lost, timed out: the time-out is a loss, -1, the rule) with no bootstrap,
or cut (engine death: bootstrapped from the value there, online.gae's rule). Weights are swapped (hot) only between segments, before the
next segment's first decision is played, so every learned decision of a segment has the segment's version.

File format (spool/in/<episode>.<k:05d>.seg, written whole with a rename): one JSON header line, then zlib-1 of the pickled body.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import pickle
import time
import traceback
import zlib

import numpy as np

from bot import gpu_learner as G

FMT = 1


class SegRecorder(G.Recorder):
    """The pinned Recorder (TAPE_MD5) plus the units pointer's rule: Policy passes order= (units_decode "any") and end_bias= to
    net.unit_decode, which the old signature refuses (TypeError). Both are recorded with the decision, so the learner scores the drawn
    rows under the rule they were drawn with (unit_teacher(order=...), END logit + end_bias): docs/V7_REGRESSION.md "Before RL"."""

    def _decode(self, ctx, ents, um, gen=None, temp: float = 1.0, greedy: bool = False, max_units: int = 32, forbid=None,
                order: str = "asc", end_bias: float = 0.0):
        seq, x = super()._decode(ctx, ents, um, gen=gen, temp=temp, greedy=greedy, max_units=max_units, forbid=forbid)
        if self.cur.get("units") is not None:
            self.cur["units"] = tuple(self.cur["units"]) + (str(order), float(end_bias))
        return seq, x

    def _sample(self, logits, temp=None) -> int:
        """(the play config's --move-bias, docs/V7_REGRESSION.md fix B) Policy._act subtracts move_bias from the move type logit
        before the draw (imitate.move_biased), so the stub's type logits are no longer one head's tag. Recognised exactly (every kept
        entry the type tag, the move entry the tag minus move_bias in the same float32 op), the draw is recorded with that offset as a
        7th field, {move: -move_bias}, which gpu_learner._score adds back to the net's type logits. Anything else still raises."""
        mb = float(getattr(self, "move_bias", 0.0) or 0.0)
        off = None
        if mb:
            import torch
            from bot.imitate import OT
            lg = logits.float()
            mv, t0 = OT["move"], G.tag("type", -1)
            if lg.dim() == 1 and lg.shape[0] > mv and float(lg[mv]) != -1e4:
                ref = torch.full((1,), t0, dtype=lg.dtype)
                ref[0] -= mb                                  # move_biased's op, in the same dtype
                keep = lg != -1e4
                keep[mv] = False
                if float(lg[mv]) == float(ref[0]) and bool((lg[keep] == t0).all()):
                    logits = logits.clone()
                    logits[mv] = t0
                    off = {int(mv): -mb}
        a = super()._sample(logits, temp)
        if off is not None:
            self.cur["samples"][-1] = tuple(self.cur["samples"][-1]) + (off,)
        return a


def code_md5() -> str:
    """The tape's code (Stub, Recorder, record_rows, SegRecorder, Segmenter): actor and learner must run the same."""
    s = "".join(inspect.getsource(o) for o in (G.Stub, G.Recorder, G.record_rows, SegRecorder, Segmenter)).replace("\r", "")
    return hashlib.md5(s.encode()).hexdigest()


def cfg_md5(cfg: dict) -> str:
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def encode(header: dict, body: dict) -> bytes:
    raw = zlib.compress(pickle.dumps(body, protocol=pickle.HIGHEST_PROTOCOL), 1)
    header = dict(header, fmt=FMT, body_bytes=len(raw), body_md5=hashlib.md5(raw).hexdigest())
    return json.dumps(header, sort_keys=True).encode() + b"\n" + raw


def header_of(blob: bytes) -> dict:
    return json.loads(blob[:blob.index(b"\n")])


def decode(blob: bytes) -> tuple[dict, dict]:
    i = blob.index(b"\n")
    h = json.loads(blob[:i])
    raw = blob[i + 1:]
    if h.get("fmt") != FMT or len(raw) != h.get("body_bytes") or hashlib.md5(raw).hexdigest() != h.get("body_md5"):
        raise ValueError(f"segment {h.get('ep')}.{h.get('k')}: bad format or body checksum")
    return h, pickle.loads(zlib.decompress(raw))


def state_np(st):
    """The Policy's LSTM state (h, c), each (1, 1, d), as two float32 vectors; None for a model without memory."""
    if st is None:
        return None
    return tuple(np.asarray(s.detach().reshape(-1).float().cpu().numpy(), np.float32).copy() for s in st)


class Segmenter:
    """One game's segments. online.play calls install() once its Policy exists, row() after every decision row it appends and end()
    once the result is known.

    The plan pseudo-rewards (bot/plan_reward.py, AlphaStar's z rewards): install() puts a PlanTrack in the Policy's place of
    MadeCount (the same counts, so the same done flags and the same play) when the game has a plan, and every kept decision gets
    the change of each stream's potential its order made, decay included ("pseudo", [n, 3]). The potential before a decision is
    read at its order (PlanTrack.pre_seq), after the previous order's refusal was taken back, so a refused order nets 0 on the
    decision that sent it. pseudo_on (meta, [3] bool, plan_reward.active_streams): the streams this game is rewarded on; the others
    leave 0, and the raw values are kept for the game's record (pseudo_raw).

    The privileged critic's inputs (bot/priv_critic.py, training only): online.play hands samples() every trace of both sides' ground
    truth it reads for the adjudicator (every 30 game s); each decision gets the vector of the latest sample at or before its own game
    time ("priv", [n + boot, F] float16, zeros before the first sample). The policy never sees it (the learner's critic does)."""

    def __init__(self, T: int, emit, model: str, pol_kwargs: dict, meta: dict, swap=None):
        """emit(header, blob) stores a segment; swap(pol) -> (version, md5) or None hot-swaps the weights (between segments only).
        meta: ep (unique episode id), g, host, level, v / md5 (weights the game starts with), cfg_md5 (of the model's cfg),
        pseudo_on (optional: which pseudo-reward streams are active in this game)."""
        if T < 1:
            raise ValueError("T >= 1")
        self.T, self.emit, self.model, self.kw, self.meta, self.swap = int(T), emit, model, dict(pol_kwargs), dict(meta), swap
        from bot import plan_reward as PR
        self.PR = PR
        self.track = None                 # the Policy's PlanTrack (None: a model without MadeCount); record only when tg is None
        self.tg = None                    # the plan's target (plan_reward.Target)
        self.want = np.asarray(meta.get("pseudo_on", np.zeros(PR.N_STREAMS, bool)), bool).reshape(PR.N_STREAMS)
        self.on = np.zeros(PR.N_STREAMS, bool)      # want & a plan with something in that stream
        self.calls_seen = 0
        self.phi_prev = None              # the potential before the last kept decision's order
        self.pseudo_raw = np.zeros(PR.N_STREAMS, np.float64)       # the game's raw returns, every stream (for the record)
        self.rec = None
        self.buf: list = []               # this segment's decisions (its first may be the previous segment's bootstrap)
        self.k = 0                        # the next segment's index
        self.prev = None                  # the last kept decision (a dict in buf) whose stick flag the next decision decides
        self.prev_out = None              # the LSTM state object its step produced (None: the Policy did not advance its state)
        self.head = None                  # the chain's state object: the next decision's input if the last step does not stick
        self.v, self.md5 = meta.get("v"), meta.get("md5")
        self.seg_v, self.seg_md5 = self.v, self.md5
        self.f_prev = None                # frame of the decision before the current segment's first
        self.broken = None                # the tape replay failed: no more segments from this game (the error is reported)
        self.stats = {"segments": 0, "decisions": 0, "rows": 0, "bytes": 0, "swaps": 0, "rec_s": 0.0, "chain_bad": 0, "lost_decisions": 0}
        self.code, self.t_seg0 = code_md5(), None
        self.priv = None                  # bot/priv_critic.Tracker once samples() was called (online.play with --adjudicate)

    def install(self, pol) -> None:
        """Before the game's first decision: the Policy's PlanTrack (a MadeCount with the order of what was made; its counts, and so
        the v7 done flags, are MadeCount's own) and, with a plan, the plan's target. A game without a plan (z_on 0) gets the PlanTrack
        for the record only (made_first, made_seq: what the bot chose to make), no target and no pseudo-rewards (5 Nov, the no-plan RL
        run). A model without MadeCount (z_rep other than v2) gets neither."""
        PR = self.PR
        made = getattr(pol, "made", None)
        if made is None:
            return
        ex = getattr(pol, "extra", {}) or {}
        zon = ex.get("z_on")
        has_plan = "z_bo" in ex and "z_cum" in ex and zon is not None and float(zon.reshape(-1)[0]) > 0
        self.track = PR.PlanTrack(made)
        pol.made = self.track
        self.phi_prev = None
        if not has_plan:
            return
        nt, nu = int(pol.net.n_tmpl), int(pol.net.n_upg)
        self.tg = PR.Target(ex["z_bo"][0].cpu().numpy(), ex["z_cum"][0].cpu().numpy(), nt, nu)
        self.on = self.want & self.tg.has()

    def samples(self, trace: list) -> None:
        """online.play: the samples trace it read (both sides' ground truth, bot/adjudicate.read_samples), for the critic only."""
        try:
            if self.priv is None:
                from bot import adjudicate as ADJ
                from bot import priv_critic as PCR
                self.priv = PCR.Tracker(ADJ.Predictor(), self.meta.get("level") or "hard")
            self.priv.update(trace)
        except Exception as e:            # the critic's inputs lost (counted), never the game
            self.stats["priv_errors"] = self.stats.get("priv_errors", 0) + 1
            self.stats["priv_err"] = f"{type(e).__name__}: {e}"[:200]

    def _pseudo_pre(self, f: int):
        """The potential before this decision's order, and the decision before it gets its reward (the change since its own)."""
        PR, tr = self.PR, self.track
        tr.stamp(f / 60.0)
        seq = tr.pre_seq if tr.calls != self.calls_seen else tr.seq
        self.calls_seen = tr.calls
        phi = PR.potentials(seq, self.tg)
        if self.phi_prev is not None and self.prev is not None:
            self._give(self.prev, PR.step_reward(self.phi_prev, phi, self.prev["f"] / 60.0))
        self.phi_prev = phi

    def _give(self, d: dict, r) -> None:
        r = np.asarray(r, np.float64)
        self.pseudo_raw += r
        d["pseudo"] = (r * self.on).astype(np.float32)

    def _start(self, pol, row) -> None:
        from bot import online as O
        self.rec = SegRecorder(self.model, **self.kw)
        snap = row.get("state0")
        if snap is None:
            raise RuntimeError("segment mode: the first row carries no state0 snapshot (online.play takes one when a segment hook is set)")
        O.restore(self.rec, snap)
        self.books = bool(getattr(pol, "books_kept", False))
        self.memory = bool(getattr(pol.net, "memory", False))

    # ------------------------------------------------------------------ per row
    def row(self, obs, row: dict, pol, st_before) -> None:
        if self.broken is not None:
            return
        try:
            self._row(obs, row, pol, st_before)
        except Exception as e:            # one game's tape lost (counted), never the game or the actor
            self.broken = f"{type(e).__name__}: {e}"[:300]
            self.stats["lost_decisions"] += len(self.buf)
            self.stats["broken_tb"] = traceback.format_exc()[-1500:]
            self.buf = []

    def _row(self, obs, row, pol, st_before) -> None:
        if self.rec is None:
            self._start(pol, row)
        t0 = time.time()
        self.rec.replay_one(obs, row["trace"])
        self.stats["rec_s"] += time.time() - t0
        self.stats["rows"] += 1
        if float(row.get("reward", 0.0)) != 0.0:
            raise RuntimeError("segment mode: a reward before the game's end (shaping must be 0: rewards are final when a segment leaves)")
        if self.rec.c is None:            # no core: not a decision (record_rows skips it; a reward would fold to the previous one)
            return
        if self.track is not None and getattr(pol, "made", None) is not self.track:
            # a MadeCount put in after install (a take-over's v7_restore): the track no longer sees the orders, never guessed
            if self.tg is not None:
                raise RuntimeError("pseudo-rewards: the Policy's MadeCount is no longer the Segmenter's PlanTrack (replaced after install)")
            self.track = None             # the record-only track (no plan): the record stops (made_* None), the tape goes on
            self.stats["track_lost"] = 1
        if self.track is not None:
            if self.tg is not None:       # the plan pseudo-rewards: the previous kept decision's change, now that its refusal is known
                self._pseudo_pre(int(row["f"]))
            else:                         # record only: this decision's order (made before this row) gets this decision's time
                self.track.stamp(int(row["f"]) / 60.0)
        s_in = pol._state0 if self.books else st_before
        if self.prev is not None:
            if self.prev_out is not None and s_in is self.prev_out:
                self.prev["stick"], self.head = 1, self.prev_out
            elif s_in is self.head:
                self.prev["stick"] = 0
            else:                         # a recurrence the learner's stick model cannot express: flagged, never guessed
                self.prev["stick"], self.prev["bad"] = 0, 1
                self.stats["chain_bad"] += 1
                self.head = s_in
        else:
            self.head = s_in
        out = pol.state if pol.state is not s_in else None
        d = {"tape": self.rec.cur, "played": float(row["lp"]), "f": int(row["f"]), "reward": 0.0, "stick": None, "s_in": s_in, "bad": 0,
             "pseudo": np.zeros(self.PR.N_STREAMS, np.float32),
             "priv": self.priv.at(int(row["f"]) / 60.0) if self.priv is not None else None}
        self.buf.append(d)
        self.prev, self.prev_out = d, out
        self.stats["decisions"] += 1
        if self.t_seg0 is None:
            self.t_seg0 = time.time()
        if len(self.buf) == self.T + 1:
            self._emit(boot=True, done=False, cut=False)
        if len(self.buf) == self.T and self.swap is not None:
            # the learned part of this segment is complete: new weights now, so the next decision (this segment's bootstrap, the next
            # segment's first) is already played with them and the next segment is one version (T = 1: right after the emit)
            got = self.swap(pol)
            if got is not None:
                self.v, self.md5 = got
                self.stats["swaps"] += 1

    # ------------------------------------------------------------------ the end
    def end(self, reward: float, cut: bool, result: dict | None = None) -> None:
        """The game is over: the terminal reward goes on the last kept decision (online.fold_rewards' rule), the last segment leaves."""
        if self.broken is not None or not self.buf:
            return
        if self.track is not None and self.phi_prev is not None:     # the last decision's order: its refusal can no longer be seen
            self.track.stamp(self.buf[-1]["f"] / 60.0)
            self._give(self.buf[-1], self.PR.step_reward(self.phi_prev, self.PR.potentials(self.track.seq, self.tg), self.buf[-1]["f"] / 60.0))
            self.phi_prev = None
        elif self.track is not None and self.tg is None:
            self.track.stamp(self.buf[-1]["f"] / 60.0)
        self.buf[-1]["reward"] += float(reward)
        self._emit(boot=False, done=not cut, cut=bool(cut), result=result)

    def _emit(self, boot: bool, done: bool, cut: bool, result=None) -> None:
        decs = self.buf
        n = len(decs) - (1 if boot else 0)
        body = {"decs": [d["tape"] for d in decs], "n": n, "boot": boot,
                "played": np.array([d["played"] for d in decs], np.float32),
                "reward": np.array([d["reward"] for d in decs[:n]], np.float32),
                "pseudo": np.array([d["pseudo"] for d in decs[:n]], np.float32).reshape(n, self.PR.N_STREAMS),
                "f": np.array([d["f"] for d in decs], np.int64),
                "stick": np.array([1 if d["stick"] else 0 for d in decs], np.uint8),
                "f_prev": self.f_prev, "state0": state_np(decs[0]["s_in"]) if self.memory else None}
        if self.priv is not None:         # every decision of the segment, the bootstrap one too (its V is the segment's bootstrap)
            body["priv"] = np.stack([d["priv"] if d.get("priv") is not None else np.zeros(self.priv.F, np.float32) for d in decs]).astype(np.float16)
        now = time.time()
        h = {"ep": self.meta["ep"], "k": self.k, "n": n, "boot": boot, "first": self.k == 0, "done": done, "cut": cut,
             "v": self.seg_v, "md5": self.seg_md5, "code": self.code, "cfg": self.meta.get("cfg_md5"),
             "chain_bad": int(sum(d["bad"] for d in decs[:n])), "t_first": round(self.t_seg0 or now, 3), "t_emit": round(now, 3),
             "host": self.meta.get("host"), "g": self.meta.get("g"), "level": self.meta.get("level"),
             "pseudo_on": [int(x) for x in self.on]}
        if result is not None:
            h["result"] = result
        blob = encode(h, body)
        self.emit(h, blob)
        self.stats["segments"] += 1
        self.stats["bytes"] += len(blob)
        self.k += 1
        self.f_prev = int(decs[n - 1]["f"]) if n else self.f_prev
        self.buf = [decs[-1]] if boot else []      # the bootstrap decision (with its own input state) opens the next segment
        self.seg_v, self.seg_md5 = self.v, self.md5
        self.t_seg0 = time.time() if boot else None


class SpoolWriter:
    """emit() of a Segmenter: <spool>/in/<ep>.<k:05d>.seg via a .tmp rename (the stream server only ever sees whole files)."""

    def __init__(self, spool: str):
        self.dir = os.path.join(spool, "in")
        os.makedirs(self.dir, exist_ok=True)

    def __call__(self, header: dict, blob: bytes) -> None:
        name = f"{header['ep']}.{header['k']:05d}.seg"
        tmp = os.path.join(self.dir, "." + name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, os.path.join(self.dir, name))


# ---------------------------------------------------------------------------------- (11 Nov, auxopp-1011) the opponent in the header
# Module level on purpose: code_md5() hashes Stub, Recorder, record_rows, SegRecorder and Segmenter only, so these leave the tape code the
# learner checks unchanged (c5902d92 before and after: tests/test_opp_header.py) and actors with and without them feed the same learner.
def header_extra(blob: bytes, extra: dict) -> bytes:
    """A segment file with `extra` merged into its JSON header line (sorted keys, as encode() writes it); the body and its checksum are
    untouched, so decode() reads it as before."""
    i = blob.index(b"\n")
    h = json.loads(blob[:i])
    h.update(extra)
    return json.dumps(h, sort_keys=True).encode() + blob[i:]


def opp_meta(m: dict) -> dict:
    """A league member's identity (the dict bot/league.pick returns): its name, family (the script after "scripted:", "policy" for a policy
    file), role, level, strategy and slow (None where the member has none)."""
    p = str(m.get("path", ""))
    return {"member": m.get("name"), "family": p[len("scripted:"):] if p.startswith("scripted:") else "policy", "role": m.get("role"),
            "level": m.get("level"), "strategy": m.get("strategy"), "slow": m.get("slow")}


def recording_pick(pick, seg):
    """bot.league.pick wrapped for one game (bot/rl_actor.py): the member it draws becomes seg.opp, which OppHeader writes into the
    headers. The draw itself is pick's, unchanged."""
    def wrapped(*args, **kw):
        m = pick(*args, **kw)
        try:
            seg.opp = opp_meta(m)
        except Exception:            # the identity serves the learner's head and the probes only: never worth a game
            pass
        return m
    return wrapped


class OppHeader:
    """A Segmenter's emit wrapper (bot/rl_actor.py): once seg.opp is set (the opponent: a league member, or the game AI with its level),
    every segment leaves with it in its header as "opp" (the learner's opponent-prediction head and the probes read it: bot/aux_opp.py,
    tools/probe_opp.py). Without seg.opp the file is the one emit() was given, byte for byte."""

    def __init__(self, emit, seg=None):
        self.emit, self.seg = emit, seg

    def __call__(self, header: dict, blob: bytes) -> None:
        opp = getattr(self.seg, "opp", None)
        if opp:
            header = dict(header, opp=opp)
            blob = header_extra(blob, {"opp": opp})
        return self.emit(header, blob)
