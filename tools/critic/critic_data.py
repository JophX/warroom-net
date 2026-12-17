"""Offline data for the privileged critic's go/no-go (DESIGN_NOTES, 5 Nov): tapped system-3 segments (tools/critic/critic_tap.py) plus
both sides' samples plus outcomes -> one record per LEARNED decision, exactly as the learner (bot/impala.py) sees it:

    c       the policy's core: Net.encode + the stick recurrence from the segment's stored state (impala.seg_forward without the draws),
            with ONE fixed weights snapshot (--weights: a learner publish, {cfg, state, value})
    V_f     the bot-view head of that snapshot on c (the learner's V, the comparison)
    tau     game time (frame / 60), G the discounted return of the win-loss reward with the learner's semi-Markov discounts
            (vtrace.step_discounts: gamma^(dt / decision_s), 0 after the last step), R the game's terminal reward
    priv1   bot/priv_critic.vector (the RL worker's frozen format, F = 109) at the timing online.play gives it ("read": the latest sample
            among those read at the decisions where t >= the next 30 s check) and at the ideal timing ("ideal": the latest sample <= tau)
    i_read / i_ideal  the index of that sample in the game's sample table (-1: none yet), for AlphaStar's raw features (bot/as_critic.py)

Episodes: every segment k = 0..K of an `ep` present, the last one done or cut, all with the same code md5; the samples file matched by
(g, the first segment's weights version v0). Anything else is counted and left out. A replay check runs on the segments played with the
snapshot's own weights (|learner lp - played| must stay ~1e-5, as the learner's own check).

    python tools/critic/critic_data.py --tap DIR [DIR ...] --weights W.pt --out OUT.npz [--threads 8]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from bot import adjudicate as ADJ  # noqa: E402
from bot import gpu_learner as G  # noqa: E402
from bot import impala as IM  # noqa: E402
from bot import priv_critic as PCR  # noqa: E402
from bot import segment as S  # noqa: E402
from bot import vtrace as VT  # noqa: E402

STEP_S = ADJ.STEP_S          # online.play reads the samples for the adjudicator at the first decision at or after each 30 s check


def scan(tap_dirs: list) -> dict:
    """ep -> {k: path} over every tap folder's seg/."""
    eps: dict = collections.defaultdict(dict)
    for d in tap_dirs:
        for p in glob.glob(os.path.join(d, "seg", "*.seg")):
            ep, k = os.path.basename(p)[:-4].rsplit(".", 1)
            eps[ep][int(k)] = p
    return eps


def load(paths: dict) -> list:
    out = []
    for k in sorted(paths):
        with open(paths[k], "rb") as f:
            h, body = S.decode(f.read())
        out.append((h, body))
    return out


def why_incomplete(segs: list) -> str:
    ks = [int(h["k"]) for h, _ in segs]
    if ks != list(range(len(ks))):
        return "gap"
    if not (segs[-1][0].get("done") or segs[-1][0].get("cut")):
        return "open"
    if any(h.get("done") or h.get("cut") for h, _ in segs[:-1]):
        return "end_inside"
    if any(not b["boot"] for _, b in segs[:-1]) or segs[-1][1]["boot"]:
        return "boot"
    if len({h.get("code") for h, _ in segs}) != 1:
        return "code"
    return ""


def returns(segs: list, gamma: float, lam: float, decision_s: float, time_discount: bool = True) -> tuple:
    """(G [N], gamma_t [N], reward [N]) over the episode's learned decisions, G_t = r_t + gamma_t G_{t+1} (gamma 0 after a done end)."""
    gs, rs = [], []
    for h, body in segs:
        n = int(body["n"])
        f = np.asarray(body["f"], np.int64)
        gg, _ = VT.step_discounts(f[:n], gamma, lam, decision_s, terminal_last=bool(h.get("done")), f_next=int(f[n]) if body["boot"] else None,
                                  f_prev=body.get("f_prev"), time_discount=time_discount)
        gs.append(gg)
        rs.append(np.asarray(body["reward"], np.float64)[:n])
    g, r = np.concatenate(gs), np.concatenate(rs)
    Gt = np.zeros(len(r))
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        acc = r[t] + g[t] * acc
        Gt[t] = acc
    return Gt, g, r


class Cores:
    """c and V_f of the learned decisions of a list of segments, as impala.seg_forward computes c (no draws scored)."""

    def __init__(self, weights: str, dev: str = "cpu"):
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        G._setup(dev)
        self.net, self.value = G._net(ck, dev)
        self.net.eval()
        self.dev = dev
        self.md5 = IM.content_md5(ck["state"], ck["value"])
        self.a = argparse.Namespace(gamma=0.999, lam=0.95, decision_s=20.0, time_discount=1, priv_F=0, enc_mb=256)

    def mb(self, segs: list):
        raws = [IM.Seg(IM.Raw("x", i, b"", 0.0), h, body, 0) for i, (h, body) in enumerate(segs)]
        return IM.build_mb(raws, self.dev, self.net.d, self.a, self.a.enc_mb)

    @torch.no_grad()
    def __call__(self, segs: list) -> tuple:
        mb = self.mb(segs)
        net = self.net
        c_pre = [net.encode(b)[0] for b in mb.gb]
        c_all = torch.cat(c_pre)[mb.pos]
        if getattr(net, "memory", False):
            B, L = len(mb.lens), max(mb.lens)
            x = torch.zeros(B, L, net.d, device=self.dev).index_put((mb.st, mb.tt), c_all.float())
            y, _, _ = IM.stick_lstm(net, x, mb.stick, mb.h0, mb.c0)
            c_all = c_all + y[mb.st, mb.tt].to(c_all.dtype)
        c_all = c_all.float()
        V = self.value(c_all).squeeze(-1)
        rows = torch.cat([mb.idx[b, :int(s[1]["n"])] for b, s in enumerate(segs)])
        return c_all[rows].numpy(), V[rows].numpy()

    @torch.no_grad()
    def replay(self, segs: list) -> np.ndarray:
        """|lp - played| of the learned decisions (impala.seg_forward in full: valid only for segments played with these weights)."""
        mb = self.mb(segs)
        lp, _, _, _ = IM.seg_forward(self.net, mb, self.dev, mb.h0, mb.c0)
        out = []
        for b, (h, body) in enumerate(segs):
            n = int(body["n"])
            out.append(np.abs(lp[mb.idx[b, :n]].numpy() - np.asarray(body["played"], np.float64)[:n]))
        return np.concatenate(out)


def read_trace(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            try:
                rows.append(json.loads(ln))
            except ValueError:
                break
    return ADJ.trace_from_rows(rows)


def sample_index(trace: list, taus: np.ndarray, mode: str, first_tau=None) -> np.ndarray:
    """Per decision, the index of the trace sample it may see (-1: none). ideal: the latest sample with t <= tau. read: online.play's
    timing: the samples are read at a decision when tau >= the next check (0 at the start, then that read's tau + 30 s), and a decision
    sees the latest sample with t <= the time of the last read at or before it."""
    ts = np.asarray([x[0] for x in trace], np.float64)
    taus = np.asarray(taus, np.float64)
    if mode == "ideal":
        return np.searchsorted(ts, taus + 1e-6, side="right") - 1
    nxt, last_read = 0.0, None
    eff = np.empty(len(taus))
    for j, t in enumerate(taus):
        if t >= nxt:
            nxt, last_read = t + STEP_S, t
        eff[j] = last_read
    return np.searchsorted(ts, eff + 1e-6, side="right") - 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", nargs="+", required=True, help="tap folders (each with seg/, samples/, actors.jsonl)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seg-batch", type=int, default=8)
    ap.add_argument("--replay-max", type=int, default=40, help="segments played with the snapshot's weights to replay-check")
    ap.add_argument("--max-eps", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes the episodes whose sorted index is i mod n (parallel runs)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    C = Cores(a.weights)
    pred = ADJ.Predictor()
    eps = scan(a.tap)
    smp = {}
    for d in a.tap:
        for p in glob.glob(os.path.join(d, "samples", "*.samples.jsonl")):
            smp.setdefault(os.path.basename(p), p)
    actors = {}
    for d in a.tap:
        p = os.path.join(d, "actors.jsonl")
        if os.path.isfile(p):
            with open(p) as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    actors[r.get("ep")] = r
    cnt = collections.Counter()
    recs, chk = [], []
    cols = collections.defaultdict(list)
    tables = []
    names = sorted(eps)
    si, sn = (int(x) for x in a.shard.split("/"))
    names = names[si::sn]
    if a.max_eps:
        names = names[:a.max_eps]
    for ie, ep in enumerate(names):
        if 0 not in eps[ep]:
            cnt["no_k0"] += 1
            continue
        try:
            segs = load(eps[ep])
        except Exception as e:
            cnt["decode_error"] += 1
            continue
        why = why_incomplete(segs)
        if why:
            cnt[f"incomplete_{why}"] += 1
            continue
        h0, hl = segs[0][0], segs[-1][0]
        if hl.get("cut"):
            cnt["cut"] += 1            # an engine death: no outcome (the critic monitor drops these too)
            continue
        res = hl.get("result") or {}
        g, host, v0 = int(h0["g"]), h0["host"], int(h0["v"])
        sm = [p for n, p in smp.items() if n.startswith(f"rlg_{g}.{host}.") and n.endswith(f"__ol{v0}_{g}.session.json.samples.jsonl")]
        if len(sm) != 1:
            cnt["samples_missing" if not sm else "samples_ambiguous"] += 1
            continue
        trace = read_trace(sm[0])
        Gt, gam, r = returns(segs, C.a.gamma, C.a.lam, C.a.decision_s)
        cs, vs = [], []
        for i in range(0, len(segs), a.seg_batch):
            c_, v_ = C(segs[i:i + a.seg_batch])
            cs.append(c_)
            vs.append(v_)
        c, V = np.concatenate(cs), np.concatenate(vs)
        f = np.concatenate([np.asarray(b["f"], np.int64)[:int(b["n"])] for _, b in segs])
        if not (len(c) == len(f) == len(Gt)):
            cnt["length_mismatch"] += 1
            continue
        tau = f / 60.0
        if trace and len(chk) < a.replay_max:
            mine = [s for s in segs if s[0].get("md5") == C.md5]
            for s in mine[:max(0, a.replay_max - len(chk))]:
                chk.append(float(C.replay([s]).max()))
        ii, ir = sample_index(trace, tau, "ideal"), sample_index(trace, tau, "read")
        level = h0.get("level") or "hard"
        vec = {}
        for j in range(len(trace)):
            vec[j] = PCR.vector(trace, j, pred, level)
        zero = np.zeros(PCR.width(pred), np.float32)
        p1i = np.stack([vec[j] if j >= 0 else zero for j in ii]).astype(np.float16)
        p1r = np.stack([vec[j] if j >= 0 else zero for j in ir]).astype(np.float16)
        won = res.get("won")
        k = len(recs)
        ar = actors.get(ep, {})
        recs.append({"ep": ep, "g": g, "host": host, "v0": v0, "v_end": int(hl["v"]), "won": won, "length_s": res.get("length_s"),
                     "reward": res.get("reward"), "resigned": res.get("resigned"), "cut_reason": res.get("cut_reason"), "level": level,
                     "n": int(len(c)), "n_samples": len(trace), "segments": len(segs), "adjudicated": ar.get("adjudicated"),
                     "adj_t": ar.get("adj_t"), "adj_audit": ar.get("adj_audit"), "plan_name": ar.get("plan_name"),
                     "pseudo_on": h0.get("pseudo_on")})
        tables.append([[t, own, foe] for t, own, foe in trace])
        cols["game"].append(np.full(len(c), k, np.int32))
        cols["c"].append(c.astype(np.float16))
        cols["V_f"].append(V.astype(np.float32))
        cols["tau"].append(tau.astype(np.float32))
        cols["G"].append(Gt.astype(np.float32))
        cols["gamma"].append(gam.astype(np.float32))
        cols["r"].append(r.astype(np.float32))
        cols["p1_ideal"].append(p1i)
        cols["p1_read"].append(p1r)
        cols["i_ideal"].append(ii.astype(np.int32))
        cols["i_read"].append(ir.astype(np.int32))
        cnt["episodes"] += 1
        with open(a.out[:-4] + ".progress", "w") as pf:          # read by the PC's bar (bot/hosta_bar.py: episodes done)
            pf.write(str(ie + 1) + " " + str(len(names)) + "\n")
        if (ie + 1) % 25 == 0:
            print(f"[critic_data] {ie + 1}/{len(names)} eps, kept {cnt['episodes']}, {sum(len(x) for x in cols['tau'])} decisions, "
                  f"{time.time() - t0:.0f} s", flush=True)
    arrs = {k: np.concatenate(v) for k, v in cols.items()} if cols else {}
    meta = {"episodes": recs, "counts": dict(cnt), "weights": a.weights, "weights_md5": C.md5, "replay_check": {"segments": len(chk),
            "max_abs": max(chk) if chk else None}, "seconds": round(time.time() - t0, 1), "tap": a.tap}
    np.savez(a.out, **arrs)
    with open(a.out[:-4] + ".json", "w") as f:
        json.dump(meta, f, default=str)
    with open(a.out[:-4] + ".tables.json", "w") as f:
        json.dump(tables, f)
    print(f"[critic_data] done: {dict(cnt)}; decisions {len(arrs.get('tau', []))}; replay check {meta['replay_check']}; "
          f"{meta['seconds']} s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
