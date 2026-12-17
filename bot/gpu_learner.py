"""The online learner in batches on a GPU (31 Oct): pass 1 (score) and pass 2 (PPO) for all games of an iteration at once.

Why the CPU learner is batch-1: every decision runs Policy._act, whose masks (order types, templates, rows, targets, legal
cells, the pair/legal blocks) are Python on the observation and on the Policy's own game state (refusals, plan marks,
history, sales), interleaved with the net's heads; the unit pointer and the placement redraws add a variable number of draws.

Here that code is run ONCE per game with a stub in place of the net (bot/online.Scored, every draw forced from the trace):
nothing the Python decides depends on the net's numbers in a replay (draws, angle offsets, the click a rotation is read at
and placement outcomes come from the trace), so the stub replay gives exactly the masks the player saw. The stub's outputs
carry a tag (which head, which call), so each draw is recorded as (head, call, mask, choice, temperature) without touching
imitate.py. The net's encoder inputs are recorded too. That "tape" is then scored by the real net in batches: encoder over
[decisions x padded entities], the LSTM over [chunks x 64] from the stored state (R2D2), the heads over all calls, log-softmax
per draw, summed per decision. float32, TF32 off.

(4 Nov) An angle_loc model (imitate.Policy._click_then_angle) adds two kinds of draw. "angle_at": a construct's rotation, read
by net.angle_at at the traced click (the stub records the call and the point). "loc_mass": its cell, drawn from the loc head's
logits plus T log sum_k p_T(bin k | cell centre) over the bins legal there (Policy._cells_by_rotation_mass, which the Recorder
replaces to record the call, the cells, their legal bins and T). _score rebuilds both from the net with play's own calls
(angle_at; angle_at_points at the cell centres clamped into the map, c64cd47) and play's own arithmetic.

Staleness (DESIGN_NOTES, 2 Nov Part B item 3): a rolling game whose weights are more than --max-staleness policy updates old
(MAX_STALENESS = 2, "cap staleness at ~2 updates") is dropped before its tape is built: no pass, no loss. The PPO ratio of the
games kept is taken against the behaviour log-probability on the tape (no loss change, DESIGN_NOTES 1 Nov 22:00).
"""
from __future__ import annotations

import math
import os
import pickle
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from torch import _VF

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import online as O  # noqa: E402
from bot.imitate import LOC_GRID, LOC_SUB, MAP_GRID, T, Net, mlp  # noqa: E402
from bot import priv as P  # noqa: E402

KINDS = ("type", "delay", "tmpl", "upg", "arg", "angle", "target", "loc", "sub", "angle_at", "loc_mass")      # < 16 (tag)
K = {k: i for i, k in enumerate(KINDS)}
ENT_KEYS = ("ent", "valid", "umask", "etmpl", "since", "ltype")
DROP_KEYS = ("omask", "buildable", "bkind")       # read by the Python masks, not by Net.encode


def tag(kind: str, idx: int) -> float:
    return float(1 + K[kind] + 16 * (idx + 1))


def untag(v: float) -> tuple[str, int]:
    v = int(round(v)) - 1
    return KINDS[v % 16], v // 16 - 1


class Stub:
    """The net's interface with tagged outputs; everything else (flags, sizes) from the real net."""

    def __init__(self, net: Net, rec):
        self._net, self._rec = net, rec
        self.nd = net.delay_head[-1].out_features
        self.na = net.arg_head[-1].out_features if net.v2 else 0
        # (4 Nov) an angle_loc model: heads() gives "ctx_angle" and no "angle"; the rotation is angle_at's, at the click
        self._al = bool(getattr(net, "angle_loc", False) and net.angle_bins)

    def __getattr__(self, k):
        # (5 Nov) only the real net's data (flags, sizes) passes through: a method or a module of the real net would compute real outputs
        # where the recorder needs its tags (the v7-train-perf merge made Policy read the type head through Net.type_logits, which this
        # fell through to: every RL actor tape broke with untag's IndexError). A new net call in play needs its own Stub method
        v = getattr(self._net, k)
        if callable(v):
            raise AttributeError(f"gpu_learner.Stub: {k!r} is the real net's {type(v).__name__}; the recorder needs the stub's own {k} "
                                 "(tagged outputs), so play's new net call must be added to Stub")
        return v

    def type_logits(self, c, omask=None):
        """Net.type_logits: a plain net's is its type head (the tagged one here); a hist_split net's production split is not one head's."""
        if getattr(self._net, "hist_split", False):
            raise NotImplementedError("gpu_learner.Stub.type_logits: a hist_split net (production heads read a blanked pass) needs the split's recorder")
        return self.type_head(c)

    def encode(self, b):
        r = self._rec.cur
        r["enc"] = {k: v[0].detach().cpu().numpy().copy() for k, v in b.items() if torch.is_tensor(v) and k not in DROP_KEYS}
        n = b["valid"].shape[1]
        return torch.zeros(1, self._net.d), torch.zeros(1, n, 1), None, None

    def remember(self, c, B, T_, state=None):
        return c, state

    def unit_decode(self, *a, **k):
        return self._rec._decode(*a, **k)

    def type_head(self, c):
        self._rec.c = c
        return torch.full((1, len(O.S.ORDERS)), tag("type", -1))

    def heads(self, c, ents, m, xy, valid, typ, tmpl, units_hot, arg=None, need_loc=True, point=None):
        if point is not None:      # training's (the label's click); play draws the click, then calls angle_at itself
            raise RuntimeError("gpu_learner.Stub.heads: a point is training's, play reads the rotation through angle_at")
        calls = self._rec.cur["calls"]
        i = len(calls)
        calls.append((int(typ[0]), int(tmpl[0]), torch.nonzero(units_hot[0]).squeeze(1).tolist(), None if arg is None else int(arg[0]), bool(need_loc)))
        n = valid.shape[1]
        f = lambda kind, *sh: torch.full((1, *sh), tag(kind, i))
        out = {"delay": f("delay", self.nd), "tmpl": f("tmpl", self._net.n_tmpl), "upg": f("upg", self._net.n_upg),
               "ctx_units": torch.full((1, 1), float(i)), "target": f("target", n)}
        if self._net.v2:
            out["arg"] = f("arg", self.na)
        if self._al:
            out["ctx_angle"] = torch.full((1, 1), float(i))      # the call: angle_at and the rotation mass read its ctx_angle
        elif self._net.angle_bins:
            out["angle"] = f("angle", self._net.angle_bins)
            if self._net.offset:
                out["angle_off"] = torch.zeros(1, self._net.angle_bins)
        if need_loc:
            out["loc"] = f("loc", LOC_GRID ** 2)
            out["loc_feat"] = torch.full((1, 1, 1), float(i))
        return out

    def sub_at(self, feat, cells):
        subs = self._rec.cur["subs"]
        j = len(subs)
        subs.append((int(feat[0, 0, 0]), int(cells[0])))
        S2 = LOC_SUB ** 2
        return torch.full((1, S2), tag("sub", j)), torch.zeros(1, 2, S2)

    def angle_at(self, ctx, m, ents, xy, valid, point):
        """(angle_loc) A rotation read at a click (Policy._click_then_angle): recorded as (call, x, y), the point as play sent it
        (float32, from the trace: Recorder._angle_point). The offsets are zeros: the one play used is in the trace."""
        if point.shape[0] != 1:
            raise RuntimeError("gpu_learner.Stub.angle_at: one click per call")
        angles = self._rec.cur["angles"]
        j = len(angles)
        p = point.detach().float().cpu()
        angles.append((int(ctx[0, 0]), float(p[0, 0]), float(p[0, 1])))
        nb = self._net.angle_bins
        return torch.full((1, nb), tag("angle_at", j)), (torch.zeros(1, nb) if self._net.offset else None)

    def angle_at_points(self, *a, **k):
        raise RuntimeError("gpu_learner.Stub.angle_at_points: the rotation mass is recorded by Recorder._cells_by_rotation_mass")


class Recorder(O.Scored):
    """Scored with the stub: a replay that records, for each decision, the encoder input and every draw with its mask."""

    def attach(self, net) -> None:
        if isinstance(net, Stub):
            return
        self.net = Stub(net, self)

    def begin(self, trace=None) -> None:
        super().begin(trace)
        self.cur = {"enc": None, "calls": [], "subs": [], "samples": [], "units": None, "angles": [], "masses": []}

    def _placed(self, obs, tmpl, angle, o) -> bool:
        if not self.marked:
            raise O.Desync("a placement test without its outcome in the trace")
        return super()._placed(obs, tmpl, angle, o)

    def _click_angle_off(self, a_off: float) -> float:
        if not self.off_marked:
            raise O.Desync("a construct angle offset not in the trace")
        return super()._click_angle_off(a_off)

    def _angle_point(self, x: float, y: float) -> tuple:
        # (angle_loc) the stub's sub-cell offsets are zeros: the click a rotation was read at must come from the trace
        if not self.off_marked:
            raise O.Desync("a construct's rotation click not in the trace")
        return super()._angle_point(x, y)

    def _cells_by_rotation_mass(self, out, enc, net, per_bin, ll):
        """(angle_loc) Policy._cells_by_rotation_mass, recorded: (call, the mask on the loc logits as the Python left them
        (packed bits), the cells where a bin is legal (int16), their legal bins (cells x bins, packed bits), T). The cell is
        drawn from logits tagged "loc_mass" wherever a bin is legal, -1e4 elsewhere, as play's; _score rebuilds the values."""
        ci = int(out["ctx_angle"][0, 0])
        keep = ll != -1e4
        if not bool((ll[keep] == tag("loc", ci)).all()):
            raise RuntimeError("the cell logits a rotation mass is added to are not the loc head's of the same call")
        legal = np.asarray(per_bin, bool)
        some = legal.any(0)
        cells = np.flatnonzero(some)
        ms = self.cur["masses"]
        ms.append((ci, np.packbits(keep.numpy()), cells.astype(np.int16), np.packbits(legal[:, cells].T, axis=1), float(self.temp)))
        return torch.full_like(ll, tag("loc_mass", len(ms) - 1)).masked_fill(~torch.as_tensor(some), -1e4)

    def _sample(self, logits, temp=None) -> int:
        lg = logits.float()
        a = next(self.replay)
        self.trace.append(a)
        if not 0 <= a < lg.shape[0]:
            raise IndexError(f"draw {a} out of {lg.shape[0]}")
        keep = lg != -1e4
        if keep.any():
            vals = lg[keep]
            kind, idx = untag(float(vals[0]))
            if not bool((vals == vals[0]).all()):
                raise RuntimeError("a draw's logits are not one head's: the Policy changed them beyond a mask")
            mask = None if bool(keep.all()) else keep.numpy().copy()
        else:
            kind, idx, mask = "uniform", -1, None
        self.cur["samples"].append((kind, idx, mask, int(a), float(temp or self.temp), int(lg.shape[0])))
        return a

    def _decode(self, ctx, ents, um, gen=None, temp: float = 1.0, greedy: bool = False, max_units: int = 32, forbid=None):
        L = ents.shape[1]
        rows = next(self.replay)
        seq = torch.full((1, max_units), -1, dtype=torch.long)
        seq[0, :len(rows)] = torch.as_tensor(rows, dtype=torch.long)
        self.trace.append(rows)
        if um.any():
            k = len(rows)
            forb = []
            if forbid is not None:
                for j in range(k + 1):
                    f = forbid([int(x) for x in rows[:j]])
                    if f is not None and f < L:
                        forb.append((j, f))
            self.cur["units"] = (int(ctx[0, 0]), um[0].numpy().copy(), list(rows), forb, float(temp), max_units)
        return seq, None


def record_game(job) -> dict:
    """The tape of one game file: per decision with a core, the encoder input and the draws; and the game's other numbers."""
    path, model, pol_args = job
    torch.set_num_threads(1)
    with open(path, "rb") as f:
        game = pickle.load(f)
    return record_rows(path, game, model, pol_args)


def record_rows(path, game: list, model: str, pol_args: dict) -> dict:
    """record_game on rows already in memory (remote2: the unpacked game never touches the disk)."""
    torch.set_num_threads(1)
    t0 = time.time()
    pol = Recorder(model, **pol_args)
    if game and "state0" in game[0]:
        O.restore(pol, game[0]["state0"])
    st = pol.state
    init = None if st is None else tuple(s.detach().reshape(-1).cpu().numpy() for s in st)
    decs, played, reward, frames, kept = [], [], [], [], []
    for x in game:
        pol.replay_one(pickle.loads(zlib.decompress(x["obs"])), x["trace"])
        reward.append(x["reward"]); kept.append(pol.c is not None)
        if pol.c is None:
            continue
        decs.append(pol.cur)
        played.append(x["lp"]); frames.append(x["f"])
    reward = O.fold_rewards(reward, kept)      # R0: a skipped row's reward goes to the previous kept decision (asserts the sums match)
    return {"path": path, "decs": decs, "played": np.array(played), "reward": reward, "init": init, "f": np.array(frames, np.int64),
            "rows": len(game), "rec_s": time.time() - t0}


class ButtonlessTape(RuntimeError):
    """A tape of a cfg-btn model whose game rows had no engine button line (buttons_line None)."""


def require_button_input(tapes: list, cfg: dict) -> None:
    """(4 Nov) Refuse the tape of a model with cfg btn > 0 built from rows without buttons_line. Until b56dab0 bot/pack.KEEP lacked
    buttons_line: a host-packed .wrp shipped none, the header still had BTN_TAG, so imitate.live_button_codes read every template and
    upgrade as "absent" (code 0) on every decision, and the model was scored and updated on a blank button screen. Such a tape has
    enc["btn"] all 0 on every decision (a real line lists the player's own producers' buttons), or no "btn" at all. Checked here, on
    the tape whatever built it (host, PC fallback, local), and not in record_rows/Recorder, so transport.tape_code_md5 is unchanged.
    A model without the button input (btn 0) is not checked."""
    if not int(cfg.get("btn") or 0):
        return
    bad = []
    for t in tapes:
        decs = t.get("decs") or []
        if not decs:
            continue
        codes = [d.get("enc", {}).get("btn") if d.get("enc") is not None else None for d in decs]
        if any(c is None for c in codes) or not any(np.any(np.asarray(c) != 0) for c in codes):
            bad.append(t.get("path"))
    if bad:
        raise ButtonlessTape(
            f"{len(bad)} tape(s) for a cfg btn={int(cfg['btn'])} model carry no button state (every button 'absent' on every decision): "
            f"the source .wrp has no buttons_line (bot/pack.py before b56dab0 dropped it). Repack on the host with pack.py at b56dab0 or "
            f"later, or learn a model without --btn. First: {bad[:3]}")


def record_all(paths: list, model: str, pol_args: dict, procs: int) -> list:
    if procs <= 1:
        return [record_game((p, model, pol_args)) for p in paths]
    with ProcessPoolExecutor(procs) as pool:
        return list(pool.map(record_game, [(p, model, pol_args) for p in paths]))


# ---------------------------------------------------------------- the batched forward

def _h2d(x, dev, dtype=None) -> torch.Tensor:
    """torch.as_tensor(x, dtype, device=dev) without a stream sync (3 Nov): the host tensor is built exactly as before (dtype inferred, or
    converted, on the host), staged in pinned memory and copied non_blocking. A blocking copy of a pageable tensor is a cudaStreamSynchronize,
    which stopped the CPU from building the next batch while the GPU ran. The caching host allocator keeps the pinned block until the copy is
    done. Same values, so the same results."""
    t = torch.as_tensor(x, dtype=dtype)
    if torch.device(dev).type != "cuda":
        return t.to(dev)
    return t.pin_memory().to(dev, non_blocking=True)


def _tdtype(dt) -> torch.dtype:
    return torch.from_numpy(np.empty(0, dt)).dtype


def _collate(encs: list, dev, n_min: int = 0, N_min: int = 0) -> dict:
    """The encoder batch, written straight into pinned host memory and copied non_blocking (3 Nov; the values as before: zeros, or T for
    ltype, under each entity array; np.stack's dtype for the others)."""
    n = max(max(int(e["valid"].shape[0]) for e in encs), n_min)
    if len(encs) < N_min:       # (5 Nov, perf) bot/graph_enc.py's fixed shapes: copies of the first decision fill the batch (independent rows)
        encs = list(encs) + [encs[0]] * (N_min - len(encs))
    pin = torch.device(dev).type == "cuda"
    out = {}
    for k in encs[0]:
        a0 = encs[0][k]
        if k in ENT_KEYS:
            t = torch.empty((len(encs), n, *a0.shape[1:]), dtype=_tdtype(a0.dtype), pin_memory=pin)
            arr = t.numpy()
            arr[:] = T if k == "ltype" else 0      # T: History's 'no type'; padded rows are masked anyway
            for i, e in enumerate(encs):
                arr[i, :e[k].shape[0]] = e[k]
        else:
            xs = [e[k] for e in encs]
            t = torch.empty((len(encs), *a0.shape), dtype=_tdtype(np.result_type(*xs)), pin_memory=pin)
            np.stack(xs, out=t.numpy())
        out[k] = t.to(dev, non_blocking=True)
    return out


def _pack(x: torch.Tensor, lens: list, dev):
    """nn.utils.rnn.pack_padded_sequence(x, torch.tensor(lens), batch_first=True, enforce_sorted=False), op for op, but its index tensors made
    on the host and copied without a sync (the library's sorted_indices.to(device) and unsorted_indices.cpu() are each a stream sync)."""
    lengths, si = torch.sort(torch.tensor(lens, dtype=torch.int64), descending=True)
    ui = torch.empty_like(si)
    ui[si] = torch.arange(si.numel())             # invert_permutation, on the host
    si_d, ui_d = _h2d(si, dev), _h2d(ui, dev)
    data, batch_sizes = _VF._pack_padded_sequence(x.index_select(0, si_d), lengths, True)
    return nn.utils.rnn.PackedSequence(data, batch_sizes, si_d, ui_d)


def _unpack(y, total_length: int) -> torch.Tensor:
    """nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=...)[0] without its lengths[unsorted_indices.cpu()] (a sync)."""
    padded, _ = _VF._pad_packed_sequence(y.data, y.batch_sizes, True, 0.0, total_length)
    return padded.index_select(0, y.unsorted_indices)


def forward(net: Net, value: nn.Module, chunks: list, states: list, dev, enc_mb: int = 256, final_state: bool = False):
    """chunks: lists of decision records (in order), states: (h, c) per chunk or None. Returns lp [D], v [D] (chunk-major
    order) and, if asked, each chunk's LSTM state after its last decision."""
    decs = [d for ch in chunks for d in ch]
    D = len(decs)
    lens = [len(ch) for ch in chunks]
    order = sorted(range(D), key=lambda i: int(decs[i]["enc"]["valid"].shape[0]))      # little padding per batch
    groups = [order[i:i + enc_mb] for i in range(0, D, enc_mb)]
    c_pre = [None] * len(groups)
    keep = []
    for gi, g in enumerate(groups):
        b = _collate([decs[i]["enc"] for i in g], dev)
        if getattr(net, "hist_split", False):
            raise NotImplementedError("a hist_split net (production heads read a blanked pass) is not supported by bot/gpu_learner.py: RL and the GPU learner need the split's recorder first")
        c, ents, m, xy = net.encode(b)
        c_pre[gi] = c
        keep.append((g, ents, m, xy, b["valid"], b["umask"]))
    pos = np.empty(D, np.int64)
    pos[[i for g in groups for i in g]] = np.arange(D)      # the inverse of the sort, on the host (was an index_put on the device)
    c_all = torch.cat(c_pre)[_h2d(pos, dev)]                # back to chunk-major order
    fin = None
    if getattr(net, "memory", False):
        d = net.d
        x = torch.zeros(len(chunks), max(lens), d, device=dev)
        st = _h2d([i for i, ln in enumerate(lens) for _ in range(ln)], dev)
        tt = _h2d([t for ln in lens for t in range(ln)], dev)
        x = x.index_put((st, tt), c_all.float())
        h0 = torch.stack([s[0] if s is not None else torch.zeros(d, device=dev) for s in states])[None]
        c0 = torch.stack([s[1] if s is not None else torch.zeros(d, device=dev) for s in states])[None]
        y, (hn, cn) = net.lstm(_pack(x, lens, dev), (h0, c0))
        y = _unpack(y, max(lens))
        c_all = c_all + y[st, tt].to(c_all.dtype)
        if final_state:
            fin = [(hn[0, i], cn[0, i]) for i in range(len(chunks))]
    lp = torch.zeros(D, device=dev)
    for g, ents, m, xy, valid, umask in keep:
        gi = _h2d(g, dev)
        lp = lp.index_add(0, gi, _score(net, [decs[i] for i in g], c_all[gi], ents, m, xy, valid, dev))
    v = value(c_all.float()).squeeze(-1)
    return lp, v, c_all, fin


def _cell_points(cells: torch.Tensor, mg: float) -> torch.Tensor:
    """(angle_loc) The centres of these cells (int64) as imitate.Policy._cells_by_rotation_mass computes them: double, clamped
    into the map (c64cd47, where make_order sends a point), then float32. (n, 2)."""
    return torch.stack([(((cells % LOC_GRID).double() + 0.5) / LOC_GRID * (1 + 2 * mg) - mg).clamp(0.0, 1.0),
                        (((cells // LOC_GRID).double() + 0.5) / LOC_GRID * (1 + 2 * mg) - mg).clamp(0.0, 1.0)], 1).float()


def _angle_at_points_rows(net, ctx, m, ents, xy, valid, points, row, pos, n_max: int):
    """(5 Nov, perf) net.angle_at_points for R states at once: ctx, m, ents, xy, valid hold one row per state, points (N, 2) the
    cells of all states, row (N,) each point's state and pos (N,) its place among its state's points (< n_max). Per point the same
    arithmetic as angle_at_points (the point's Fourier features, the map features of its cell, the entities in its cell summed by a
    matmul: here a batched one over the states, (R, n_max, L) @ (R, L, 32)). The rotation logits (N, bins) and offsets."""
    p = points.float().clamp(-0.1, 1.1)
    four = torch.cat([torch.sin(p[..., :, None] * net.freq), torch.cos(p[..., :, None] * net.freq)], -1).flatten(-2)
    cx = (p[:, 0] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
    cy = (p[:, 1] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
    mf = m[row, :, cy, cx]
    ecell = (xy[..., 1] * MAP_GRID).long().clamp(0, MAP_GRID - 1) * MAP_GRID + (xy[..., 0] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
    here = (ecell[row] == (cy * MAP_GRID + cx)[:, None]) & valid[row].bool()
    e = net.ent_to_map(ents)
    hp = torch.zeros(ents.shape[0], n_max, ents.shape[1], dtype=e.dtype, device=e.device)
    hp[row, pos] = here.to(e.dtype)
    ef = torch.bmm(hp, e)[row, pos]
    return net.angle_from(ctx[row], torch.cat([four, mf.float(), ef.float()], -1))


def _score(net, decs, c, ents, m, xy, valid, dev, draws: list | None = None) -> torch.Tensor:
    """The summed log-probability of each decision's draws, given its core c and encoder outputs (one encode batch).
    draws (a parity test's): a list given gets every term of those sums, (index in decs, the draw's index in its samples or -1
    for the unit pointer, log-probability), so a gap to the played sum can be split into draws and float32 rounding."""
    n_pad = ents.shape[1]
    Dn = len(decs)
    parts = []                                       # (decision index tensor, log-probabilities)
    tl = net.type_head(c)
    # the heads calls that a draw reads
    cl_dec, cl_typ, cl_tmpl, cl_arg, cl_hot, cl_loc, cmap = [], [], [], [], [], [], {}
    for di, d in enumerate(decs):
        need = set()
        for kind, idx, *_ in d["samples"]:
            if kind not in ("type", "uniform", "sub", "angle_at", "loc_mass"):      # sub, angle_at, loc_mass: idx is their record's
                need.add(idx)
        for ci, _cell in d["subs"]:
            need.add(ci)
        if d["units"] is not None:
            need.add(d["units"][0])
        angles, masses = d.get("angles", ()), d.get("masses", ())      # angle_loc (a tape from before 4 Nov has neither)
        need.update(x[0] for x in angles)
        need.update(x[0] for x in masses)
        locs = {idx for kind, idx, *_ in d["samples"] if kind == "loc"} | {ci for ci, _ in d["subs"]} | {x[0] for x in masses}
        for ci in sorted(need):
            typ, tmpl, hot, arg, _nl = d["calls"][ci]
            cmap[(di, ci)] = len(cl_dec)
            cl_dec.append(di); cl_typ.append(typ); cl_tmpl.append(tmpl); cl_arg.append(-1 if arg is None else arg)
            cl_hot.append(hot); cl_loc.append(ci in locs)
    out, lmap, lout = None, {}, None
    if cl_dec:
        cd = _h2d(cl_dec, dev)
        hot = torch.zeros(len(cl_dec), n_pad, device=dev)
        hr = [(i, u) for i, h in enumerate(cl_hot) for u in h]
        if hr:      # (5 Nov, perf) a device value: t[idx] = 1.0 copies the Python scalar from pageable memory, a host sync
            hot.index_put_((_h2d([i for i, _ in hr], dev), _h2d([u for _, u in hr], dev)), torch.ones((), device=dev))
        typ = _h2d(cl_typ, dev)
        tmpl = _h2d(cl_tmpl, dev)
        arg = _h2d(cl_arg, dev) if net.v2 else None
        out = net.heads(c[cd], ents[cd], m[cd], xy[cd], valid[cd], typ, tmpl, hot, arg, need_loc=False)
        li = [i for i, f in enumerate(cl_loc) if f]
        if li:
            lt = _h2d(li, dev)
            lout = net.heads(c[cd[lt]], ents[cd[lt]], m[cd[lt]], xy[cd[lt]], valid[cd[lt]], typ[lt], tmpl[lt], hot[lt],
                             arg[lt] if arg is not None else None, need_loc=True)
            lmap = {j: k for k, j in enumerate(li)}
    # (4 Nov) angle_loc: the rotations, each read at its traced click, all at once (net.angle_at, as _click_then_angle calls it)
    ang_src, arow = None, {}
    ar = [(di, j, ci, px, py) for di, d in enumerate(decs) for j, (ci, px, py) in enumerate(d.get("angles", ()))]
    if ar:
        ac = _h2d([cmap[(di, ci)] for di, _j, ci, _x, _y in ar], dev)
        ad = _h2d([di for di, *_ in ar], dev)
        pts = _h2d(np.array([(px, py) for *_, px, py in ar], np.float32), dev)
        ang_src, _ = net.angle_at(out["ctx_angle"][ac], m[ad], ents[ad], xy[ad], valid[ad], pts)
        arow = {(di, j): k for k, (di, j, *_) in enumerate(ar)}
    # and the cell logits a construct's cell is drawn from: the loc head's (masked as the Python masked them), -1e4 where no bin
    # is legal, plus T log sum_k p_T(k | cell centre) over the legal bins: Policy._cells_by_rotation_mass, op for op (angle_at_points
    # on one state, at the cell centres clamped into the map)
    # (5 Nov, perf) every rotation mass of the batch in one pass (it was one angle_at_points call and five copies per mass row):
    # the same arithmetic per cell, the entities' map features summed per cell by one batched matmul (_angle_at_points_rows)
    mass_src, mrow = None, {}
    mr = [(di, j, ci, pre, cells, legal, temp) for di, d in enumerate(decs) for j, (ci, pre, cells, legal, temp) in enumerate(d.get("masses", ()))]
    if mr:
        G2 = LOC_GRID ** 2
        n_r = [len(x[4]) for x in mr]
        cells_np = np.concatenate([x[4].astype(np.int64) for x in mr])
        row_np = np.repeat(np.arange(len(mr)), n_r)
        pos_np = np.concatenate([np.arange(n) for n in n_r])
        some = np.zeros((len(mr), G2), bool)
        some[row_np, cells_np] = True
        pre_m = np.stack([np.unpackbits(x[3], count=G2).astype(bool) for x in mr])
        ok = np.concatenate([np.unpackbits(x[5], axis=1, count=net.angle_bins).astype(bool) for x in mr])
        tp = _h2d(np.repeat(np.array([x[6] for x in mr], np.float32), n_r), dev)
        rc = [cmap[(di, ci)] for di, _j, ci, *_ in mr]
        sd = _h2d([di for di, *_ in mr], dev)
        row, pos = _h2d(row_np, dev), _h2d(pos_np, dev)
        al, _ = _angle_at_points_rows(net, out["ctx_angle"][_h2d(rc, dev)], m[sd], ents[sd], xy[sd], valid[sd],
                                      _h2d(_cell_points(torch.from_numpy(cells_np), net.loc_margin), dev), row, pos, max(n_r))
        mass = torch.logsumexp(torch.log_softmax(al.float() / tp[:, None], -1).masked_fill(~_h2d(ok, dev), float("-inf")), -1)
        ll = lout["loc"][_h2d([lmap[r] for r in rc], dev)].float().masked_fill(~_h2d(pre_m, dev), -1e4)
        add = torch.zeros(len(mr) * G2, dtype=ll.dtype, device=dev).index_add(0, _h2d(row_np * G2 + cells_np, dev), tp * mass)
        mass_src = ll.masked_fill(~_h2d(some, dev), -1e4) + add.view(len(mr), G2)
        mrow = {(di, j): k for k, (di, j, *_) in enumerate(mr)}
    # the draws, by head
    by, at = {}, {}                                  # at: (decision, draw) of each item of by, for draws
    sub_rows = []
    const = torch.zeros(Dn, device=dev)
    for di, d in enumerate(decs):
        for si, (kind, idx, mask, a, temp, dim, *ext) in enumerate(d["samples"]):
            # (system 3) a 7th field (bot/segment.SegRecorder): {column: offset} the Policy added to these logits before the draw
            # (the play config's move bias); a 6-field draw is scored exactly as before
            off = ext[0] if ext else None
            if kind == "uniform":
                const[di] -= math.log(dim)
                if draws is not None:
                    draws.append((di, si, -float(np.float32(math.log(dim)))))
                continue
            at.setdefault(kind, []).append((di, si))
            if kind == "sub":
                ci, cell = d["subs"][idx]
                row = lmap[cmap[(di, ci)]]
                sub_rows.append((row, cell))
                by.setdefault("sub", []).append((di, len(sub_rows) - 1, mask, a, temp, dim, off))
                continue
            if kind in ("angle_at", "loc_mass"):
                by.setdefault(kind, []).append((di, (arow if kind == "angle_at" else mrow)[(di, idx)], mask, a, temp, dim, off))
                continue
            row = di if kind == "type" else cmap[(di, idx)]
            if kind == "loc":
                row = lmap[row]
            by.setdefault(kind, []).append((di, row, mask, a, temp, dim, off))
    for kind, items in by.items():
        if kind == "type":
            src = tl
        elif kind == "loc":
            src = lout["loc"]
        elif kind == "sub":
            rr = _h2d([r for r, _ in sub_rows], dev)
            src, _ = net.sub_at(lout["loc_feat"][rr], _h2d([cl for _, cl in sub_rows], dev))
        elif kind == "angle_at":
            src = ang_src
        elif kind == "loc_mass":
            src = mass_src
        else:
            src = out[kind]
        W = src.shape[1]
        rows = _h2d([it[1] for it in items], dev)
        lg = src[rows].float()
        offs = [(j, c, v) for j, it in enumerate(items) if it[6] for c, v in it[6].items()]
        if offs:                                     # before the masks, as the Policy adds them (imitate.move_biased)
            lg = lg.index_put((_h2d([j for j, _, _ in offs], dev), _h2d([c for _, c, _ in offs], dev)),
                              _h2d(np.array([v for _, _, v in offs], np.float32), dev), accumulate=True)
        mk = np.ones((len(items), W), bool)
        pad = np.zeros((len(items), W), bool)
        for j, (_di, _r, mask, _a, _t, dim, _off) in enumerate(items):
            if mask is not None:
                mk[j, :dim] = mask
            pad[j, dim:] = True
        lg = lg.masked_fill(~_h2d(mk, dev), -1e4).masked_fill(_h2d(pad, dev), float("-inf"))
        lg = lg / _h2d([it[4] for it in items], dev)[:, None]
        lps = torch.log_softmax(lg, -1).gather(1, _h2d([it[3] for it in items], dev)[:, None]).squeeze(1)
        parts.append((_h2d([it[0] for it in items], dev), lps))
        if draws is not None:
            draws.extend((di, si, v) for (di, si), v in zip(at[kind], lps.tolist()))
    # the unit pointer: all its steps at once (teacher forcing), as Scored._decode
    us = [(di, d["units"]) for di, d in enumerate(decs) if d["units"] is not None]
    if us:
        Km = max(max(len(u[2]) for _, u in us), 1)
        U = len(us)
        seq = torch.full((U, Km), -1, dtype=torch.long)
        um = np.zeros((U, n_pad), bool)
        for j, (di, (ci, umk, rows, forb, temp, mx, *_rule)) in enumerate(us):
            if rows:
                seq[j, :len(rows)] = torch.as_tensor(rows)
            um[j, :len(umk)] = umk
        seq = _h2d(seq, dev)
        ctx = out["ctx_units"][_h2d([cmap[(di, u[0])] for di, u in us], dev)]
        dd = _h2d([di for di, _ in us], dev)
        um_d = _h2d(um, dev)
        logits, mask = net.unit_teacher(ctx, ents[dd], um_d, seq)
        # (system 3) a units record of bot/segment.SegRecorder carries (..., order, end_bias): the rule the rows were drawn with
        # (imitate.UNIT_ORDERS; the logits are the same under both rules, only the mask differs) and the END bias the Policy added
        rules = [(u[6], float(u[7])) if len(u) > 6 else ("asc", 0.0) for _, u in us]
        if any(o != "asc" for o, _ in rules):
            _, mask_any = net.unit_teacher(ctx, ents[dd], um_d, seq, order="any")
            mask = torch.where(_h2d([o == "any" for o, _ in rules], dev)[:, None, None], mask_any, mask)
        if any(b != 0.0 for _, b in rules):
            logits = torch.cat([logits[..., :n_pad], logits[..., n_pad:] + _h2d([b for _, b in rules], dev, logits.dtype)[:, None, None]], -1)
        fb = [(j, st, f) for j, (_di, u) in enumerate(us) for st, f in u[3]]
        if fb:      # (5 Nov, perf) every veto in one write (it was one kernel per veto)
            mask = mask.index_put((_h2d([x[0] for x in fb], dev), _h2d([x[1] for x in fb], dev), _h2d([x[2] for x in fb], dev)),
                                  torch.zeros((), dtype=torch.bool, device=dev))
        temps = _h2d([u[4] for _, u in us], dev)
        lg = torch.log_softmax(logits.float().masked_fill(~mask, -1e9) / temps[:, None, None], -1)
        ch = torch.full((U, Km + 1), n_pad, dtype=torch.long)
        w = torch.zeros(U, Km + 1)
        for j, (di, (ci, umk, rows, forb, temp, mx, *_rule)) in enumerate(us):
            k = len(rows)
            if k:
                ch[j, :k] = torch.as_tensor(rows)
            w[j, :k + (1 if k < mx else 0)] = 1.0
        lps = (lg.gather(2, _h2d(ch, dev)[..., None]).squeeze(2) * _h2d(w, dev)).sum(1)
        parts.append((dd, lps))
        if draws is not None:
            draws.extend((di, -1, v) for (di, _u), v in zip(us, lps.tolist()))
    lp = const
    for idx, v in parts:
        lp = lp.index_add(0, idx, v)
    return lp


# ---------------------------------------------------------------- the learner

GPU_CAP_GB = 5.0
P1_GAMES = 4         # games per pass-1 forward (64 decisions each): GPU memory
# DESIGN_NOTES 2 Nov, Part B item 3: "Learn newest-first and cap staleness at ~2 updates, either by dropping older games or by cutting
# slots to the learner's rate". A game with more policy updates since its weights than this is not learned; online.py --max-staleness, -1: off
MAX_STALENESS = 2


def _setup(dev: str):
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    # nn.TransformerEncoder's inference fast path (no_grad, eval) on CUDA differs from the CPU learner by up to 6e-2 in the
    # encoder output on padded batches (measured on it47); the regular path matches to 2e-5
    torch.backends.mha.set_fastpath_enabled(False)
    if torch.device(dev).type == "cuda":       # the PC: past 5 GB an out-of-memory error, never a spill into shared memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    # torch >= 2.9 has per-backend float32 precision knobs; the cuDNN LSTM's is its own (rnn) and the old flags do not reach it
    for obj in (torch.backends, torch.backends.cuda.matmul, torch.backends.cudnn, getattr(torch.backends.cudnn, "conv", None),
                getattr(torch.backends.cudnn, "rnn", None)):
        if obj is not None and hasattr(obj, "fp32_precision"):
            try:
                obj.fp32_precision = "ieee"
            except Exception:
                pass


def _net(ck: dict, dev) -> tuple[Net, nn.Module]:
    net = Net(**ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["state"])
    value = mlp(net.d, net.d, 1).to(dev)
    if "value" in ck:
        value.load_state_dict(ck["value"])
    for m in net.modules():         # one layer, no dropout: train mode changes nothing but lets cuDNN run the backward
        if isinstance(m, nn.LSTM):
            m.train()
    return net, value


PRE: dict = {}      # path -> Future of record_rows, filled by bot.transport while the games of the next iteration arrive


class SelfTestFailed(SystemExit):
    """K2 / I3 failed.  A SystemExit as before; online.train() catches it only for the first update after a control.json change (D5 (c))."""


class GpuLearner:
    """bot/online.Learner's interface (score, update, checkpoint, close) on one GPU."""

    def __init__(self, a, ck: dict):
        self.a = a
        from bot import learner_lock      # one learner on the PC, on any device: inherited from online.train / a launcher, else refused
        self.lock = learner_lock.acquire("bot.gpu_learner", out=getattr(a, "run", "") or "")
        self.dev = torch.device("cuda:0" if a.device in ("cuda", "cuda:0") else a.device)
        _setup(self.dev)
        self.cfg = ck["cfg"]
        self.net, self.value = _net(ck, self.dev)
        self.ref, _ = _net(torch.load(a.model, map_location="cpu", weights_only=False), self.dev)
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.pp, self.vp = list(self.net.parameters()), list(self.value.parameters())
        # P7: the privileged critics V_L and V_P (bot/priv.py) sit on the same detached core as V_f; they start equal to it
        self.use_priv = bool(getattr(a, "priv_critic", 0))
        if "priv_spec" in ck and ck["priv_spec"] != P.SPEC:
            raise SystemExit(f"the checkpoint's priv_spec {ck['priv_spec']} is not this code's {P.SPEC}")
        self.value_l = self.value_p = None
        self.qp = []
        if self.use_priv:
            self.value_l, self.value_p = (P.PrivCritic(self.net.d, P.SPEC[k]).to(self.dev) for k in ("p_l", "p_p"))
            for name, m in (("value_l", self.value_l), ("value_p", self.value_p)):
                if name in ck:
                    m.load_state_dict(ck[name])
                else:
                    m.warm_start(self.value)
            self.qp = list(self.value_l.parameters()) + list(self.value_p.parameters())
        groups = [{"params": self.pp, "lr": a.lr}, {"params": self.vp, "lr": a.value_lr}]
        saved = len(ck["opt"]["param_groups"]) if "opt" in ck else 0
        if saved == 3 and not self.use_priv:
            raise SystemExit("last.pt holds an optimizer with the privileged critics (3 groups): resume it with --priv-critic 1")
        if self.use_priv and saved != 2:
            groups.append({"params": self.qp, "lr": a.value_lr})
        self.opt = torch.optim.AdamW(groups, weight_decay=0.0)
        if "opt" in ck:
            self.opt.load_state_dict(ck["opt"])
            if self.use_priv and saved == 2:
                self.opt.add_param_group({"params": self.qp, "lr": a.value_lr})
            for g, lr in zip(self.opt.param_groups, (a.lr, a.value_lr, a.value_lr)):
                g["lr"] = lr
        self._selftested = False
        self.pol_args = dict(device="cpu", temperature=a.temperature, map_name=a.map_name, upgrade_mask=True, button_rules=True,
                             legal_menu=a.legal_menu)
        self.procs = getattr(a, "tape_procs", 6) or 6
        self.sent = {}           # iteration -> the weights its games were played with (the replay check, also for stale games)
        self.tapes = {}
        self.times = Counter()
        # the staleness cap: iterations whose update left the policy as it was (value-only, every game dropped, too few games, no step) are not
        # counted in a game's lag. Their weights are the policy of the version before; counting them would let a run of dropped iterations age
        # the games still queued past the cap, and the learner would drop on (rides in last.pt)
        self.no_pol_update = {int(j) for j in ck.get("no_pol_update", [])}
        last = ck.get("scored_it", ck.get("iter"))      # the last iteration scored or updated (last.pt; an older one without the key: its iter)
        self._last_it = -1 if last is None else int(last)      # -1: a fresh start (online.train: it0 = iter + 1, iter -1 if none)
        self.dropped: set = set()           # this iteration's games over the cap (paths): no tape, no pass; the --check rescore skips them
        self.lag_of: dict = {}              # path -> its lag, this iteration's kept games with a known version

    def played_with(self, it: int, ck: dict) -> None:
        self.sent[it] = {"cfg": ck["cfg"], "state": {k: v.detach().cpu().clone() for k, v in ck["state"].items()},
                         "value": {k: v.detach().cpu().clone() for k, v in ck["value"].items()} if "value" in ck else None}
        for k in [k for k in self.sent if k < it - 3]:
            del self.sent[k]

    def release_tapes(self) -> int:
        """The iteration is learned (and its --check rescore done): its tapes are not needed again. The next iteration's tapes are in PRE (filled as
        its games arrive), not here, so this frees the previous iteration's during the next play phase instead of at its end (about 6 GB, 1 Nov)."""
        n = len(self.tapes)
        self.tapes.clear()
        return n

    def _tape_progress(self, n: int, total: int) -> None:
        """progress.json while the tapes are built in the learn phase (1 Nov: it was silent for 6 minutes and the watcher called the learner down)."""
        from bot import online as O
        O.progress(self.a, getattr(self, "it_now", -1), f"learn: tapes built {n}/{total}", 0.0)

    def tape(self, paths: list) -> list:
        import concurrent.futures as cf
        t0 = time.time()
        pre = [p for p in paths if p in PRE]
        st = self.__dict__.setdefault("tape_stats", Counter())
        st["tapes_n"] += len(paths); st["tapes_pre"] += len(pre); st["tapes_ready_at_start"] += sum(1 for p in pre if PRE[p].done() or p in self.tapes)
        self._tape_progress(sum(1 for p in paths if p in self.tapes), len(paths))
        for p in paths:      # remote2: tapes recorded while the games were still arriving (bot/transport.py)
            fut = PRE.pop(p, None)
            if fut is not None and p not in self.tapes:
                while True:
                    try:
                        self.tapes[p] = fut.result(timeout=30)
                        src = self.tapes[p].get("src", "")
                        if src == "remote":
                            st["tape_remote"] += 1
                            st["tape_load_s"] += self.tapes[p].get("load_s", 0.0)
                        elif src.startswith("fallback"):
                            st["tape_fallback"] += 1
                            st["tape_build_s"] += self.tapes[p].get("rec_s", 0.0)
                            if not src.endswith("missing"):
                                st["tape_fallback_bad"] += 1      # a host tape was there and failed a check (the reason is in the tape's src; printed below)
                                print("TAPE FALLBACK", p, src, flush=True)
                        break
                    except (cf.TimeoutError, TimeoutError):
                        self._tape_progress(sum(1 for q in paths if q in self.tapes), len(paths))
        need = [p for p in paths if p not in self.tapes]
        if need:
            self._tape_progress(len(paths) - len(need), len(paths))
        for t in record_all(need, self.a.model, self.pol_args, self.procs):
            self.tapes[t["path"]] = t
        for p in [p for p in self.tapes if p not in paths]:
            del self.tapes[p]
        self.times["tape_s"] += time.time() - t0
        st["tape_wait_s"] += time.time() - t0
        out = [self.tapes[p] for p in paths]
        require_button_input(out, self.cfg)      # a cfg-btn model never learns from a tape without the button line
        return out

    @torch.no_grad()
    def _pass1(self, net, value, tapes: list, keep_states: bool, priv: bool = False):
        """Whole games, CHUNK decisions at a time across all games (the LSTM state carried): lp, v per game, chunk states.
        priv (the first pass of score() only): also V_L and V_P per decision, left in self.vx = {"l": [...], "p": [...]} per game."""
        C = self.a.chunk
        lps = [[] for _ in tapes]; vs = [[] for _ in tapes]; sts = [[] for _ in tapes]
        vx = {"l": [[] for _ in tapes], "p": [[] for _ in tapes]} if priv else None
        self.vx = None
        state = [None if t["init"] is None else tuple(_h2d(s, self.dev) for s in t["init"]) for t in tapes]
        nseg = max((len(t["decs"]) + C - 1) // C for t in tapes) if tapes else 0
        for s in range(nseg):
            live = [g for g, t in enumerate(tapes) if len(t["decs"]) > s * C]
            if keep_states:
                for g in live:
                    sts[g].append(state[g])
            for i0 in range(0, len(live), P1_GAMES):
                self._seg(net, value, live[i0:i0 + P1_GAMES], tapes, s, state, lps, vs, vx)
        # 3 Nov: the per-segment results stayed on the device (a .cpu() per game and segment was a stream sync that kept the CPU from
        # building the next segment while the GPU ran); one copy to the host here, the same float32 values
        lists = [lps, vs] + ([vx["l"], vx["p"]] if priv else [])
        flat = [x for L in lists for per in L for x in per]
        host = torch.cat(flat).cpu().numpy() if flat else np.zeros(0, np.float32)
        at, res = 0, []
        for L in lists:
            out = []
            for per in L:
                n = sum(int(x.shape[0]) for x in per)
                out.append(host[at:at + n].copy() if per else np.zeros(0))
                at += n
            res.append(out)
        if priv:
            self.vx = {"l": res[2], "p": res[3]}
        return res[0], res[1], sts

    def _seg(self, net, value, live, tapes, s, state, lps, vs, vx=None):
            C = self.a.chunk
            lp, v, c_all, fin = forward(net, value, [tapes[g]["decs"][s * C:(s + 1) * C] for g in live], [state[g] for g in live],
                                        self.dev, final_state=True)
            if vx is not None:      # c_all is in the order of `live`, so are the privileged inputs
                pr = lambda key: _h2d(np.concatenate([tapes[g][key][s * C:(s + 1) * C] for g in live]), self.dev, torch.float32)
                vl_, vp_ = self.value_l(c_all.float(), pr("priv_l")).float(), self.value_p(c_all.float(), pr("priv_p")).float()
            at = 0
            for j, g in enumerate(live):
                n = len(tapes[g]["decs"][s * C:(s + 1) * C])
                lps[g].append(lp[at:at + n]); vs[g].append(v[at:at + n].float())
                if vx is not None:
                    vx["l"][g].append(vl_[at:at + n]); vx["p"][g].append(vp_[at:at + n])
                at += n
                state[g] = fin[j] if fin is not None else None

    def score(self, paths: list, metas=None) -> dict:
        """Pass 1 of the games: {k: scored game}, k the index in paths (and metas). A game over the staleness cap has no entry."""
        t0 = time.time()
        it = getattr(self.a, "it", None)
        if metas is not None:      # the iteration's own scoring: the staleness cap first, so a game over it costs no tape and no pass
            if it is not None:
                self._mark(int(it))
            keep = self._cap(it, paths, metas)
        else:                      # the --check rescore: the games learned only (a dropped game has no tape, and its rows may be gone)
            keep = [k for k, p in enumerate(paths) if p not in self.dropped]
        if len(keep) < len(paths):
            paths, metas = [paths[k] for k in keep], None if metas is None else [metas[k] for k in keep]
        tapes = self.tape(paths)
        priv = self.use_priv and metas is not None      # the --check rescore passes no metas: no privileged values there
        if priv:
            assert len(metas) == len(paths), "score: one meta per path"
            for t, m in zip(tapes, metas):
                t["priv_l"], t["priv_p"], t["priv_ok"] = P.features(m, t["f"])
                t["priv_bad"] = P.bad(m, t["f"])
        t1 = time.time()
        lp, v, sts = self._pass1(self.net, self.value, tapes, True, priv)
        vx = self.vx
        lref, _, _ = self._pass1(self.ref, self.value, tapes, False)
        check = None
        if getattr(self.a, "roll", 0) and metas is not None:
            check = self._roll_check(it, tapes, metas, lp)      # remote10: every game was played with its own version
        elif it in self.sent:      # the replay with the weights the games were played with: every decision, every game
            w = self.sent[it]
            pnet, pval = _net({"cfg": w["cfg"], "state": w["state"], **({"value": w["value"]} if w["value"] else {})}, self.dev)
            plp, _, _ = self._pass1(pnet, pval, tapes, False)
            check = [float(np.abs(x - t["played"]).max()) if len(x) else 0.0 for x, t in zip(plp, tapes)]
            del pnet, pval
        out = {}
        C = self.a.chunk
        for k, t in enumerate(tapes):      # k: the index among the games kept; keep[k]: the caller's
            n = len(t["decs"])
            chunks = [(t["path"], s, s * C, min(C, n - s * C), sts[k][s]) for s in range((n + C - 1) // C)]
            o = out[keep[k]] = {"lp": lp[k], "lref": lref[k], "v": v[k], "reward": t["reward"], "played": t["played"], "chunks": chunks, "f": t["f"]}
            if metas is not None:
                m = metas[k]
                o.update(level=m.get("level"), ai=m.get("ai"), won=m.get("won"), resigned=bool(m.get("resigned")),
                         takeover=bool(m.get("takeover")), plan=m.get("plan_name"))
            if priv:
                o.update(v_l=vx["l"][k], v_p=vx["p"][k], priv_ok=t["priv_ok"], priv_bad=t["priv_bad"], priv_p=t["priv_p"])      # priv_p: critic_games' x300 (D1)
            if check is not None and check[k] is not None:      # rolling: a game that could not be checked has none (the stale rule keeps it)
                o["check"] = check[k]
        self.times["pass1_s"] += time.time() - t1
        self.times["score_s"] += time.time() - t0
        return out

    def _mark(self, it: int) -> None:
        """Before an iteration's scoring (and at its update): it counts as no policy update until update() moves the policy, and so does every
        iteration since the last one seen (online.train skips score and update when too few games came back). One seen before is left as it is."""
        if it <= self._last_it:
            return
        self.no_pol_update.update(range(self._last_it + 1, it + 1))
        self._last_it = it

    def lag(self, it, v):
        """The policy updates between weights version v (the weights after update v - 1) and the current ones (after update it - 1): the updates
        v .. it - 1 that moved the policy. That is roll.py's staleness it - v whenever every iteration updates the policy. An iteration after the
        last one seen had no update either, so the lag is the same before iteration it's score() (roll.py's take) as in it. None: no version (not
        rolling), or one newer than the learner's (a rolled-back last.pt)."""
        if v is None or it is None or int(v) > int(it):
            return None
        v, it = int(v), int(it)
        return it - v - sum(1 for j in range(v, it) if j in self.no_pol_update or j > self._last_it)

    def _cap(self, it, paths: list, metas: list) -> list:
        """DESIGN_NOTES 2 Nov, Part B item 3: the staleness cap, by dropping the older games. Returns the indices kept.
        A game whose lag (above) is over --max-staleness is dropped before its tape is built: its prefetch is cancelled (one already running
        finishes and its tape is thrown away), it is in neither pass and in no loss term: no policy gradient, no KL term, no UPGO and no value
        loss. The critics do not learn from it either: its returns are the old policy's (V-trace would correct them, Espeholt et al. 2018; the
        1 Nov 22:00 decision keeps the loss as it is), and its tape and passes are the very cost the cap exists to cut (the learner is the
        bottleneck, Part B item 3). online.train still counts its result (won, per_game, win_by_level) and commits it as learned, so it is never
        taken again. A game without a version (not rolling) or with a newer one is kept, as before, and counted (lag_unknown)."""
        assert len(metas) == len(paths), "score: one meta per path"
        cap = int(getattr(self.a, "max_staleness", MAX_STALENESS))
        lags = [self.lag(it, m.get("v")) for m in metas]
        drop = [k for k, lg in enumerate(lags) if lg is not None and 0 <= cap < lg]
        gone = set(drop)
        keep = [k for k in range(len(paths)) if k not in gone]
        self.dropped = {paths[k] for k in drop}
        self.lag_of = {paths[k]: lags[k] for k in keep if lags[k] is not None}
        pre = Counter()
        for p in self.dropped:
            fut = PRE.pop(p, None)
            if fut is not None:
                pre["built" if fut.done() else "cancelled" if fut.cancel() else "running"] += 1
            self.tapes.pop(p, None)

        def summ(ks: list) -> dict:      # what the cap drops v keeps: result, game length (game s) and wall duration (the length bias)
            ms = [metas[k] for k in ks]
            ln = [float(m["length_s"]) for m in ms if m.get("length_s") is not None]
            wall = [float(m["t_done"]) - float(m["t_start"]) for m in ms if m.get("t_done") is not None and m.get("t_start") is not None]
            return {"n": len(ms), "wln": [sum(m.get("won") is True for m in ms), sum(m.get("won") is False for m in ms), sum(m.get("won") is None for m in ms)],
                    "len_med": round(float(np.median(ln)), 1) if ln else None, "wall_med": round(float(np.median(wall)), 1) if wall else None}
        st = self.__dict__.setdefault("roll_stats", {})      # online.train logs these in log.jsonl (rolling)
        st.update(max_staleness=cap, lag_hist={str(lg): n for lg, n in sorted(Counter(x for x in lags if x is not None).items())},
                  lag_unknown=sum(x is None for x in lags), stale_dropped=len(drop), stale_prefetch=dict(pre), stale_drop=summ(drop), stale_keep=summ(keep))
        if drop:
            print(f"staleness cap {cap}: iteration {it} drops {len(drop)} of {len(paths)} games (lag {dict(sorted(Counter(lags[k] for k in drop).items()))}), "
                  f"learns {len(keep)}", flush=True)
        return keep

    def _is_stats(self, scored: dict, a, paths) -> dict:
        """The importance weights rho = pi / mu of the update's decisions at its start: exp(pass 1's log-probability under the current weights
        - 'played', the behaviour log-probability the actor recorded on the tape). The imitation reference (lref) is not in it: that is the
        KL term's only. The PPO ratio starts there (chunk_loss: exp(lp - old), old = played). is_clip0: the share already outside
        [1 - clip, 1 + clip] before the first step (update()'s 'clip' is the share over both epochs). Per lag too ('?': unknown)."""
        by: dict = {}
        for k, s in scored.items():
            d = np.asarray(s["lp"], np.float64) - np.asarray(s["played"], np.float64)
            p = paths.get(k) if isinstance(paths, dict) else None
            by.setdefault(str(self.lag_of[p]) if p in self.lag_of else "?", []).append(np.exp(np.minimum(d, 700.0)))
        rows = {key: np.concatenate(x) for key, x in by.items()}
        rows = {key: x for key, x in rows.items() if len(x)}
        if not rows:
            return {}
        f = lambda x: (round(float(x.mean()), 5), round(float(x.max()), 5), round(float((np.abs(x - 1.0) > a.clip).mean()), 5))
        m, mx, c0 = f(np.concatenate(list(rows.values())))
        return {"is_mean": m, "is_max": mx, "is_clip0": c0,
                "is_by_lag": {key: dict(zip(("n", "mean", "max", "clip0"), (int(len(x)), *f(x)))) for key, x in sorted(rows.items())}}

    def _roll_check(self, it: int, tapes: list, metas: list, lp: list) -> list:
        """Rolling actors: the games of one batch were played with several weight versions v (meta["v"], md5 of the pushed file). Per game, the worst
        |log-probability replayed - played| or None (= not checked: the weights file is gone or its md5 differs from the game's, counted).
        A game played with the current version (v == it) is checked for free from pass 1. Other versions are replayed from ckpts/v<v>.pt (exactly
        the bytes the actors loaded, fp16 back to float) on the first iteration of a start, or on every one with --roll-check all."""
        from bot import roll as R
        first = not getattr(self, "_roll_seen", False)
        self._roll_seen = bool(tapes) or not first      # an iteration whose games were all over the staleness cap leaves the first check to the next
        stats = self.__dict__.setdefault("roll_stats", {})
        stats.update(check_missing=0, md5_bad=0, checked_own=0, checked_free=0)
        check = [None] * len(tapes)
        todo: dict = {}
        for k, m in enumerate(metas):
            v = m.get("v")
            if v == it:
                check[k] = float(np.abs(lp[k] - tapes[k]["played"]).max()) if len(lp[k]) else 0.0
                stats["checked_free"] += 1
            elif v is not None and (first or getattr(self.a, "roll_check", "first") == "all"):
                todo.setdefault(v, []).append(k)
        for v, ks in sorted(todo.items()):
            ck, md5 = R.load_played(self.a.run, v)
            if ck is None:
                stats["check_missing"] += len(ks)
                continue
            ok = [k for k in ks if metas[k].get("md5") in (None, md5)]
            stats["md5_bad"] += len(ks) - len(ok)
            if not ok:
                continue
            pnet, pval = _net(ck, self.dev)
            plp, _, _ = self._pass1(pnet, pval, [tapes[k] for k in ok], False)
            for k, x in zip(ok, plp):
                check[k] = float(np.abs(x - tapes[k]["played"]).max()) if len(x) else 0.0
            stats["checked_own"] += len(ok)
            del pnet, pval
        return check

    def chunk_loss(self, batch: list, mb: int = 1, part: str = "all"):
        """Pass 2 for one minibatch of chunks (dicts {path, seg, n0, cnt, state, old, adv, R_f, R_l, R_p, pl, pp, pmask, lref, Ks, upgo}):
        the summed loss's gradients (added up in the parameters' .grad) and the stats, as online.worker's "chunk" command gives them.
        part "policy"/"value" (the self-test only): pg + c_U pgu + klt alone, or the value losses alone, both with the policy graph on."""
        a = self.a
        total, keys, acc = 0, None, None
        cU = float(getattr(a, "upgo", 0) or 0)
        for i in range(0, len(batch), mb):
            items = batch[i:i + mb]
            chunks = [self.tapes[x["path"]]["decs"][x["n0"]:x["n0"] + x["cnt"]] for x in items]
            vo = bool(getattr(a, "value_only", False)) and part == "all"      # --value-only-iters: critic warm-up, no policy graph and no policy gradient at all
            cat = lambda key: _h2d(np.concatenate([x[key] for x in items]), self.dev, torch.float32)
            with torch.set_grad_enabled(not vo):
                lp, _v, c, _ = forward(self.net, self.value, chunks, [x["state"] for x in items], self.dev)
            old, A = cat("old"), cat("adv")
            diff = lp.float() - old
            ratio = torch.exp(diff)
            pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A)
            loss = torch.zeros_like(pg)
            ks, vals = [], []      # 3 Nov: the stats stay on the device (each float(x.sum()) was a stream sync); summed as before, see below
            if part != "policy":
                cd = c.detach().float()
                sl1 = lambda x, y: 2 * nn.functional.smooth_l1_loss(x, y, reduction="none")
                vf = sl1(self.value(cd).squeeze(-1), cat("R_f"))
                vl = vf
                if self.use_priv:
                    vlo = sl1(self.value_l(cd, cat("pl")), cat("R_l"))
                    vpo = sl1(self.value_p(cd, cat("pp")), cat("R_p")) * cat("pmask")
                    vl = vf + vlo + vpo
                    ks += ["v_l", "v_p"]; vals += [vlo.sum(), vpo.sum()]
                loss = loss + 0.5 * vl
                ks.append("v"); vals.append(vf.sum())
            if part != "value" and not vo:
                loss = loss + pg
            if cU > 0 and not vo and part != "value":
                U = cat("upgo")
                pgu = -torch.min(ratio * U, ratio.clamp(1 - a.clip, 1 + a.clip) * U)
                loss = loss + cU * pgu
                ks += ["upgo", "upgo_pos"]; vals += [pgu.sum(), (U > 0).sum()]
            if getattr(a, "kl_in_loss", 0):      # --kl-in-loss 1: the KL-to-imitation penalty per decision, in the loss, not in the advantage
                klt = O.kl_loss_term(lp.float(), cat("lref"), ratio, a, cat("Ks"))
                if not vo and part != "value":
                    loss = loss + klt
                ks.append("klterm"); vals.append(klt.sum())
            loss.sum().backward()
            ks += ["pg", "kl_old", "clip"]; vals += [pg.sum(), -diff.sum(), ((ratio.detach() - 1).abs() > a.clip).sum()]
            # each sum as the float32 (or integer) value float() read before, widened exactly to float64 and added up in float64 in the same
            # order as the Counter of Python floats did: the same numbers, read once per update (update() below)
            row = torch.stack([x.detach().double() for x in vals])
            keys, acc = ks, (torch.zeros_like(row) if acc is None else acc) + row
            total += len(old)
        return total, ({} if acc is None else dict(zip(keys, acc.unbind(0))))

    def _flat(self, params) -> torch.Tensor:
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]).double()

    def selftest(self, batch1: list, batch2: list) -> dict:
        """K2 + I3 on one minibatch, float32, autocast off. batch1/batch2: the same chunks with the advantage scale s and 2s (adv, upgo and the
        KL scale all divided by it). The policy gradient of pg + klt (+ c_U pgu) must halve exactly: cos >= 0.99999, |ratio - 0.5| <= 1e-4.
        I3: that backward leaves every value-head gradient None, and the value losses alone leave every policy gradient None."""
        mb = getattr(self.a, "gpu_mb", 1)
        out = {}
        with torch.autocast(device_type=self.dev.type, enabled=False):
            g = []
            for b in (batch1, batch2):
                self.opt.zero_grad(set_to_none=True)
                self.chunk_loss(b, mb, part="policy")
                if any(p.grad is not None for p in self.vp + self.qp):
                    raise SelfTestFailed("selftest I3: the policy loss reached a value head")
                g.append(self._flat(self.pp))
            self.opt.zero_grad(set_to_none=True)
            self.chunk_loss(batch1, mb, part="value")
            if any(p.grad is not None for p in self.pp):
                raise SelfTestFailed("selftest I3: the value losses reached the policy")
        self.opt.zero_grad(set_to_none=True)
        n1, n2 = float(g[0].norm()), float(g[1].norm())
        if n1 == 0.0:
            raise SelfTestFailed("selftest K2: the policy gradient is zero")
        cos = float(g[0] @ g[1] / (n1 * n2 + 1e-300))
        ratio = n2 / n1
        out.update(selftest_cos=cos, selftest_ratio=ratio)
        if cos < 0.99999 or abs(ratio - 0.5) > 1e-4:
            raise SelfTestFailed(f"selftest K2: the terms do not share one scale: cos {cos:.7f}, norm ratio {ratio:.6f} (want >= 0.99999 and 0.5 +- 1e-4)")
        return out

    def safe_chunk_loss(self, batch: list, mb: int = 1):
        """chunk_loss, but a MemoryError (host RAM, as in the 1 Nov 21:22 crash) or a CUDA out-of-memory error is not fatal at once:
        drop the half-summed gradients, gc.collect() + torch.cuda.empty_cache(), and redo the same minibatch as two halves (the gradients are
        sums over chunks, so two halves added up are the same gradient and the same stats). Only a second failure raises.
        3 Nov: the retry runs AFTER the except block. Inside it the exception's traceback still held the failed attempt's frames, so its
        activations and graph stayed on the GPU through gc + empty_cache and the retry ran out of memory again (measured: --gpu-mb 2 on
        the heaviest k3 chunks failed twice, though one chunk per forward needs 2.8 GB of the 5 GB cap)."""
        try:
            return self.chunk_loss(batch, mb)
        except (MemoryError, torch.cuda.OutOfMemoryError) as e:
            why = f"{type(e).__name__} ({e})"
        print(f"[gpu_learner] {why.splitlines()[0][:300]} in a minibatch of {len(batch)} chunks (--gpu-mb {mb}): gc + empty_cache, "
              f"retrying as two halves with --gpu-mb {max(1, mb // 2)}", flush=True)
        import gc
        self.opt.zero_grad(set_to_none=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        h = max(1, len(batch) // 2)
        tot, st = 0, Counter()
        for part in (batch[:h], batch[h:]):
            if part:      # and half the chunks per forward (--gpu-mb), else a --gpu-mb too big for the cap fails twice
                n, s2 = self.chunk_loss(part, max(1, mb // 2))
                tot += n
                st.update(s2)
        return tot, st

    def update(self, scored: dict, it: int, a, paths: dict) -> dict:
        t0 = time.time()
        sel_c, cU = getattr(a, "adv_critic", "f"), float(getattr(a, "upgo", 0) or 0)
        adv, ret, ups, fb = {}, {}, {}, 0
        for k, s in scored.items():
            r = s["reward"] - O.kl_adv_cost(s, a)      # --kl-in-loss 1: the reward alone (and so the value targets too)
            dt, ref_s = O.time_args(s, a)
            cut = s.get("cut", False)
            V = {"f": s["v"]}
            if self.use_priv:
                V["l"], V["p"] = s["v_l"], s["v_p"]
            A = {x: O.gae(r, v, a.gamma, a.lam, cut, dt, ref_s) for x, v in V.items()}
            ret[k] = {x: A[x] + V[x] for x in V}
            use = sel_c
            if use == "p" and not s["priv_ok"]:
                use = "l"           # Missingness: a game without privileged samples falls back to V_L
                fb += 1
            adv[k] = A[use]
            if cU > 0:
                ups[k] = O.upgo(r, V[use], a.gamma, cut, dt, ref_s) - V[use]
        flat = np.concatenate(list(adv.values()))
        mean = flat.mean()
        std = flat.std() + 1e-8      # K1: one scale for both terms, recomputed every iteration
        ones = lambda n, v: np.full(n, v, np.float32)

        def make_items(sc: float) -> list:
            items = []
            for k, s in scored.items():
                for path, seg, n0, cnt, snap in s["chunks"]:
                    sl = slice(n0, n0 + cnt)
                    it_ = {"path": path, "seg": seg, "n0": n0, "cnt": cnt, "state": snap, "old": s["played"][sl],
                           "adv": (adv[k][sl] - mean) / sc, "R_f": ret[k]["f"][sl], "upgo": (ups[k][sl] / sc) if cU > 0 else None}
                    if self.use_priv:
                        tp = self.tapes[path]
                        it_.update(R_l=ret[k]["l"][sl], R_p=ret[k]["p"][sl], pl=tp["priv_l"][sl], pp=tp["priv_p"][sl],
                                   pmask=ones(cnt, 1.0 if s["priv_ok"] else 0.0))
                    if getattr(a, "kl_in_loss", 0):
                        it_.update(lref=s["lref"][sl], Ks=ones(cnt, 1.0 / sc))
                    items.append(it_)
            return items

        items = make_items(std)
        rng = np.random.default_rng(a.seed + it)
        total, steps, M = Counter(), 0, a.minibatch or len(scored)
        per_ep = -(-len(items) // M)
        extra = {}
        if getattr(a, "selftest", 1) and not self._selftested:
            self._selftested = True
            extra = self.selftest(items[:M], make_items(2 * std)[:M])
        for ep in range(a.epochs):
            order = rng.permutation(len(items))
            for b in range(per_ep):
                batch = [items[j] for j in order[b * M:(b + 1) * M]]
                self.opt.zero_grad(set_to_none=True)
                n, st = self.safe_chunk_loss(batch, getattr(a, "gpu_mb", 1))
                total.update(st)
                if n:
                    vo = bool(getattr(a, "value_only", False))
                    pol = {id(p) for p in self.pp}
                    for p in self.pp + self.vp + self.qp:
                        if p.grad is None and not (vo and id(p) in pol):
                            p.grad = torch.zeros_like(p)
                        if p.grad is not None:
                            p.grad /= n
                    if not vo:      # value-only: the policy's grads stay None, so AdamW skips it (a zero grad would still move it by the saved momentum)
                        nn.utils.clip_grad_norm_(self.pp, a.max_grad)
                    nn.utils.clip_grad_norm_(self.vp, a.max_grad)
                    if self.qp:
                        nn.utils.clip_grad_norm_(self.qp, a.max_grad)
                    self.opt.step()
                    steps += 1
                total["n"] += n
                O.progress(a, it, f"learning on the GPU, pass {ep + 1} of {a.epochs}", (ep + (b + 1) / per_ep) / a.epochs)
        n = max(1, total.pop("n"))
        ks = list(total)      # the stats summed on the device (chunk_loss): one read for the whole update
        vals = torch.stack([torch.as_tensor(total[k], dtype=torch.float64, device=self.dev) for k in ks]).tolist() if ks else []
        total = Counter(dict(zip(ks, vals)))
        self.times["pass2_s"] += time.time() - t0
        out = {"steps": steps, "chunks": len(items), "adv_std": round(float(std), 5), **{k: round(v / n, 5) for k, v in total.items()},
               **{k: round(v) for k, v in self.times.items()}, "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if self.dev.type == "cuda" else 0}
        out.update({k: round(v, 7) for k, v in extra.items()})
        out.update(self._is_stats(scored, a, paths))
        self.times.clear()
        if it is not None:
            self._mark(int(it))      # an update whose games were not scored by score() this iteration: the iterations in between moved nothing
        if steps and not bool(getattr(a, "value_only", False)):
            self.no_pol_update.discard(it)      # the policy moved: the games played before this update are one update older
        return out

    def checkpoint(self, cfg: dict, it: int) -> dict:
        cpu = lambda sd: {k: v.detach().cpu() for k, v in sd.items()}
        ck = {"cfg": cfg, "state": cpu(self.net.state_dict()), "value": cpu(self.value.state_dict()), "opt": self.opt.state_dict(), "iter": it,
              "no_pol_update": sorted(self.no_pol_update), "scored_it": self._last_it}      # the staleness cap's lag across a restart (not sent to the actors: transport.quantize)
        if self.use_priv:
            ck.update(value_l=cpu(self.value_l.state_dict()), value_p=cpu(self.value_p.state_dict()), priv_spec=dict(P.SPEC))
        return ck

    def close(self) -> None:
        self.lock.release()                 # only an owner releases (inherited from online.train / a launcher: theirs to release)
