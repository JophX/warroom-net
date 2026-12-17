"""The privileged critic's warm-up, offline: each critic learns the tapped games ONLINE, the way system 3's learner meets them, and is
scored the way the learner's CriticMonitor scores it (bot/impala.py: the game's mean V per phase, from values taken BEFORE the step that
learns those decisions, against the outcome R = +1 won, -1 otherwise, over the last --window finished games).

The learner, emulated (bot/impala.Learner.train; DESIGN_NOTES 4 Nov ~21:30, system 3):
  - the segments in the order they reached it (each segment header's t_emit), --B segments per step (--min-batch 16);
  - targets: V-trace on its own values with rho = c = 1 (the actors are near on-policy; the policy is not learned here):
    vs_t = r_t + gamma_t ((1 - lam_t) V_{t+1} + lam_t vs_{t+1}), V_{t+1} of the segment's last decision = the bootstrap decision's
    (the next segment's first) or 0 after a finished game's last decision; gamma_t = 0.999^(dt/20 s) (the records' own), lam_t =
    --lam^(dt/20 s) (the learner's 0.95), or --lam-per-decision (AlphaStar's TD(lambda) baseline: 0.8 per agent step);
  - 0.5 mean (vs - V)^2, AdamW --lr (the learner's --value-lr 1e-3), gradient norm clipped at --max-grad (0.5), weight decay 0.
Simplifications, stated: the cores c are the records' (one snapshot's net, critic_data.py), not the net of the step; no replay.

Arms: as_v1 (bot/as_critic.ASBaseline on c + the 109-wide vector, fresh), as_c (the same on c alone, fresh), pc_v1 (bot/priv.PrivCritic
warm-started equal to the snapshot's value head), f (the snapshot's value head itself, learning on); --init arm=state.pt starts an arm from
an offline fit (tools/critic/critic_fit.py --save-models). On games the snapshot already trained on, the warm-started arms start
in-sample; on a later run's games (--data of that run, the snapshot from before it) they do not. --target mc is a diagnostic only: the
game's return reaches its later segments through the earlier ones' targets, which the learner never has.

Checked against the learner's own CriticMonitor on rlz2 (206 games, DESIGN_NOTES 5 Nov): V_P real v emulated AUC per phase 0.661 / 0.798 /
0.844 / 0.926 v 0.651 / 0.777 / 0.851 / 0.939, 20+ min bias 0.235 v 0.236; V at [0,5) 0.652 v 0.609.

    python tools/critic/critic_online.py --dump-headers H.json --tap DIR [DIR ...]          (the segments' headers, before the taps go)
    python tools/critic/critic_online.py --data A.npz [B ...] --headers H.json --weights W.pt --out online.json [--arms as_v1,pc_v1]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bot import as_critic as AC  # noqa: E402
import critic_fit as CF  # noqa: E402

PHASES = CF.PHASES
PH_NAMES = CF.PH_NAMES


KEEP_H = ("ep", "k", "n", "boot", "done", "cut", "v", "t_first", "t_emit", "host", "g")


def headers(tap_dirs: list, header_files=()) -> dict:
    """ep -> {k: header} from each segment file's first line (the JSON header; the body is not read), and from --dump-headers files."""
    out: dict = {}
    for d in tap_dirs or ():
        for p in glob.glob(os.path.join(d, "seg", "*.seg")):
            with open(p, "rb") as f:
                h = json.loads(f.readline())
            out.setdefault(h["ep"], {})[int(h["k"])] = {k: h.get(k) for k in KEEP_H}
    for p in header_files or ():
        with open(p) as f:
            for ep, hs in json.load(f).items():
                for k, h in hs.items():
                    out.setdefault(ep, {})[int(k)] = h
    return out


def segments(D: dict, hd: dict) -> list:
    """[(t_emit, game, start, n, boot)] for every segment of every recorded game: start/n index the records, boot the record of the
    bootstrap decision (-1: none, a finished game's last segment)."""
    game = D["game"]
    starts = np.searchsorted(game, np.arange(len(D["episodes"])), side="left")
    ends = np.searchsorted(game, np.arange(len(D["episodes"])), side="right")
    out, bad = [], 0
    for gi, e in enumerate(D["episodes"]):
        hs = hd.get(e["ep"])
        if not hs:
            bad += 1
            continue
        ks = sorted(hs)
        ns = [int(hs[k]["n"]) for k in ks]
        if ks != list(range(len(ks))) or sum(ns) != ends[gi] - starts[gi]:
            bad += 1
            continue
        o = int(starts[gi])
        for j, k in enumerate(ks):
            h = hs[k]
            last = j == len(ks) - 1
            out.append((float(h["t_emit"]), gi, o, ns[j], -1 if last else o + ns[j]))
            o += ns[j]
    out.sort()
    return out, bad


def make_arm(kind: str, d: int, F: int, value_sd, n_res: int):
    from bot.imitate import mlp
    if kind == "f":
        m = mlp(d, d, 1)
        m.load_state_dict(value_sd)
        return lambda c, p: m(c).squeeze(-1), m
    if kind == "pc_v1":
        from bot import priv as PV
        m = PV.PrivCritic(d, F)
        v = mlp(d, d, 1)
        v.load_state_dict(value_sd)
        m.warm_start(v)
        return lambda c, p: m(c, p), m
    m = AC.ASBaseline(d, AC.spec_v1(F), n_res=n_res, use_priv=kind != "as_c")
    return lambda c, p: m(c, p), m


def window_stats(fin: list, window: int) -> dict:
    """The CriticMonitor's numbers over the last `window` finished games: per phase n, AUC, EV (outcome R), bias (V - R)."""
    rows = fin[-window:]
    out = {"games": len(rows), "wins": int(sum(1 for R, _ in rows if R > 0))}
    for k, nm in enumerate(PH_NAMES):
        xs = [(R, s[k, 0] / s[k, 1]) for R, s in rows if s[k, 1] > 0]
        if len(xs) < 3:
            continue
        g, v = np.array([x[0] for x in xs]), np.array([x[1] for x in xs])
        var = float(((g - g.mean()) ** 2).sum())
        out[nm] = {"n": len(xs), "auc": CF.auc(v, g > 0), "ev_mon": 1.0 - float(((g - v) ** 2).sum()) / var if var > 0 else None,
                   "bias": float((v - g).mean())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--tap", nargs="*", default=[], help="the tap folders holding these games' segments (their headers' t_emit)")
    ap.add_argument("--headers", nargs="*", default=[], help="header files written by --dump-headers (instead of the segments)")
    ap.add_argument("--dump-headers", default=None, help="write the --tap folders' segment headers to this JSON and stop")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--arms", default="as_v1,as_c,pc_v1,f")
    ap.add_argument("--B", type=int, default=16, help="segments per learner step (the learner's --min-batch)")
    ap.add_argument("--lr", type=float, default=1e-3, help="the learner's --value-lr")
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95, help="lambda per --decision-s (the learner's V-trace lambda)")
    ap.add_argument("--lam-per-decision", type=float, default=None, help="a lambda per decision instead (AlphaStar's TD(0.8) baseline)")
    ap.add_argument("--decision-s", type=float, default=20.0)
    ap.add_argument("--target", choices=("vtrace", "mc"), default="vtrace", help="mc: the game's discounted return G (a diagnostic: the "
                    "learner cannot know it when a segment arrives)")
    ap.add_argument("--init", nargs="*", default=[], help="arm=state.pt: start that arm from a saved state (critic_fit --save-models)")
    ap.add_argument("--tag", nargs="*", default=[], help="arm=name: report the arm under this name (one kind twice: as_v1=as_v1_pre)")
    ap.add_argument("--n-res", type=int, default=16)
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--every", type=int, default=25, help="report the window every this many finished games")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    log = lambda s: print(s, flush=True)
    if a.dump_headers:
        hd = headers(a.tap)
        with open(a.dump_headers, "w") as fo:
            json.dump(hd, fo)
        log(f"[critic_online] {sum(len(v) for v in hd.values())} segment headers of {len(hd)} games -> {a.dump_headers}")
        return 0
    if not (a.data and a.weights and a.out):
        raise SystemExit("--data, --weights and --out are needed (or --dump-headers)")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    t0 = time.time()
    D = CF.load(a.data)
    hd = headers(a.tap, a.headers)
    segs, n_bad = segments(D, hd)
    eps = D["episodes"]
    won = np.asarray([e["won"] is True for e in eps], bool)
    log(f"[critic_online] {len(eps)} games ({int(won.sum())} won), {len(segs)} segments in t_emit order, {n_bad} games without matching headers")
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    d = int(ck["cfg"]["d"])
    Xc = torch.from_numpy(D["c"])
    Xp = torch.from_numpy(D["p1_read"])
    F = int(Xp.shape[1])
    r = D["r"].astype(np.float64)
    g = D["gamma"].astype(np.float64)
    if a.lam_per_decision is not None:
        lam = np.where(g > 0, a.lam_per_decision, 0.0)
    else:                                                    # lam_t = lam^(dt/20) and gamma_t = gamma^(dt/20): one from the other
        lam = np.where(g > 0, np.exp(np.log(np.maximum(g, 1e-300)) * math.log(a.lam) / math.log(a.gamma)), 0.0)
    tau = D["tau"].astype(np.float64)
    ph = np.searchsorted(np.asarray(PHASES), tau, side="right") - 1
    seg_left = np.bincount([s[1] for s in segs], minlength=len(eps))
    res = {"args": vars(a), "games": len(eps), "wins": int(won.sum()), "segments": len(segs), "arms": {}}
    inits = dict(x.split("=", 1) for x in a.init)
    tags = dict(x.split("=", 1) for x in a.tag)
    Gmc = D["G"].astype(np.float64)
    for kind in [x for x in a.arms.split(",") if x]:
        torch.manual_seed(a.seed)
        f, mod = make_arm(kind, d, F, ck["value"], a.n_res)
        if kind in inits:
            mod.load_state_dict(torch.load(inits[kind], map_location="cpu", weights_only=True))
            log(f"[critic_online] {kind}: start from {inits[kind]}")
        name = tags.get(kind, kind)
        opt = torch.optim.AdamW(mod.parameters(), lr=a.lr, weight_decay=0.0)
        acc = {gi: np.zeros((len(PHASES), 2)) for gi in range(len(eps))}
        left = seg_left.copy()
        fin, curve = [], []
        t1 = time.time()
        for i in range(0, len(segs), a.B):
            step = segs[i:i + a.B]
            idx = np.concatenate([np.arange(s[2], s[2] + s[3]) for s in step])
            boots = np.asarray([s[4] for s in step], np.int64)
            c, p = Xc[idx].float(), Xp[idx].float()
            V = f(c, p)
            with torch.no_grad():
                hb = boots >= 0
                Vb = np.zeros(len(step))
                if hb.any():
                    Vb[hb] = f(Xc[boots[hb]].float(), Xp[boots[hb]].float()).double().numpy()
                Vd = V.detach().double().numpy()
                vs = np.empty(len(idx))
                o = 0
                for b, s in enumerate(step):
                    n = s[3]
                    nxt_v, nxt_vs = Vb[b], Vb[b]
                    for t in range(n - 1, -1, -1):
                        q = s[2] + t
                        vs[o + t] = r[q] + g[q] * ((1.0 - lam[q]) * nxt_v + lam[q] * nxt_vs)
                        nxt_v, nxt_vs = Vd[o + t], vs[o + t]
                    # the monitor: this segment's values before the step that learns them
                    np.add.at(acc[s[1]][:, 0], ph[s[2]:s[2] + n], Vd[o:o + n])
                    np.add.at(acc[s[1]][:, 1], ph[s[2]:s[2] + n], 1.0)
                    o += n
                if a.target == "mc":
                    vs = Gmc[idx]
            loss = 0.5 * ((V - torch.from_numpy(vs).float()) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(mod.parameters(), a.max_grad)
            opt.step()
            for s in step:
                left[s[1]] -= 1
                if left[s[1]] == 0:
                    fin.append((1.0 if won[s[1]] else -1.0, acc.pop(s[1])))
                    if len(fin) % a.every == 0:
                        w = window_stats(fin, a.window)
                        w.update({"finished": len(fin), "step": i // a.B + 1})
                        curve.append(w)
        last = window_stats(fin, a.window)
        res["arms"][name] = {"kind": kind, "init": inits.get(kind), "curve": curve, "final_window": last, "steps": math.ceil(len(segs) / a.B),
                             "s": round(time.time() - t1, 1)}
        f5 = lambda x: "-" if x is None else f"{x:.3f}"
        log(f"[critic_online] {name}: {len(fin)} games, last {a.window}: " + "; ".join(
            f"{nm} AUC {f5(last[nm]['auc'])} EV {f5(last[nm]['ev_mon'])} bias {f5(last[nm]['bias'])}" for nm in PH_NAMES if nm in last)
            + f" ({time.time() - t1:.0f} s)")
    res["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w") as fo:
        json.dump(res, fo, indent=1, default=str)
    log(f"[critic_online] -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
