"""The privileged critic's offline go/no-go (DESIGN_NOTES 5 Nov; fix 3 (iii): "EV >= 0.4 and AUC >= 0.7 at 0-5 min on held-out games").

Data: tools/critic/critic_data.py records (one per learned decision of tapped RL games: the policy's core c, the learner's current V,
game time, the discounted return G, both privileged formats). Every critic is fitted on whole games and scored only on games it never
saw: K folds by game (fold of a game = a hash of its episode id); for test fold k the next fold is the early-stopping set and the rest
train. Each decision of each game therefore gets exactly one out-of-fold value per critic.

Critics (one recipe for every fitted one: 0.5 (V - G)^2 per decision, AdamW lr --lr, batch --batch, early stop on the validation games'
loss, at most --epochs):
  f_now    the learner's bot-view head as it is (the snapshot's "value": mlp(d, d, 1) on c), not refitted: the comparison
  f_refit  the same head refitted on c alone (warm start = f_now): what the bot view can give with this recipe
  as_c     AlphaStar's Winloss Baseline architecture (bot/as_critic.py) on c alone: the "without opponent info" arm (Fig. 3K)
  pc_v1    the RL worker's V_P (bot/priv.PrivCritic, warm start = f_now) on c + its frozen 109-wide vector, at the timing actors give it
  pc_v1f   the same network from a random start (f_now trained on the snapshot's own games: pc_v1 and f_refit start in-sample there)
  pc_v2    the RL worker's V_P (warm start = f_now) on c + the v2 features (the format extension's value for the deployed network)
  pc_v2r   as pc_v2 at the actors' read timing
  as_v1    AlphaStar's architecture on c + the same 109-wide vector
  as_v2    AlphaStar's architecture on c + AlphaStar's per-side features (bot/as_critic.featurize_v2), latest sample <= tau
  as_v2r   as as_v2 at the actors' read timing (every 30 game s)
  adj_ref  2 p - 1 of the adjudication predictor (bot/adjudicate.Predictor, fitted on 1903 older gate games; the v1 vector's logit)
Metrics on the out-of-fold values (tools/critic/critic_fit.metrics): EV of G pooled over decisions and game-weighted (DESIGN_NOTES
1 Nov section 4), per phase [0,5), [5,10), [10,20), 20+ min: EV, bias, AUC of the game's mean value in the phase (won v not won),
AUC of the value at the last decision <= 300 s; 90% intervals from 2000 game resamples (default_rng(0)), paired differences; also the
learner's CriticMonitor EV ("ev_mon": the game's mean V per phase against R = +1 won, -1 otherwise). Verdicts: the brief's gate (EV over
the game >= 0.4 and AUC [0,5) >= 0.7), the strict reading (both at [0,5)), and section 4's G2 (i) + (ii).

    python tools/critic/critic_fit.py --data A.npz [B.npz ...] --out report.json [--folds 5] [--threads 16] [--models ...]
    parallel: one run per --only-fold k, then --merge the parts (same --data, same file order: the parts record it and a merge checks it)
    transfer: --test-data C.npz [...] fits once on --data and scores only those games; --save-models DIR keeps each fitted critic
"""
from __future__ import annotations

import argparse
import hashlib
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
from bot import as_critic as AC  # noqa: E402

PHASES = (0.0, 300.0, 600.0, 1200.0)
PH_NAMES = ("0-5m", "5-10m", "10-20m", "20m+")
ALL_MODELS = ("f_now", "f_refit", "as_c", "pc_v1", "pc_v1f", "pc_v2", "pc_v2r", "as_v1", "as_v2", "as_v2r", "adj_ref")


# ------------------------------------------------------------------------------------------------------------------------ data
def load(paths: list) -> dict:
    cols, eps, tables = {}, [], []
    for p in paths:
        d = np.load(p)
        with open(p[:-4] + ".json") as f:
            meta = json.load(f)
        with open(p[:-4] + ".tables.json") as f:
            tb = json.load(f)
        off = len(eps)
        for k in d.files:
            x = d[k] + off if k == "game" else d[k]
            cols.setdefault(k, []).append(x)
        eps += meta["episodes"]
        tables += tb
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["episodes"], out["tables"] = eps, tables
    return out


def v2_matrix(D: dict, which: str, n_tmpl: int, n_upg: int) -> tuple:
    """The v2 vectors of every decision (sample index i_ideal / i_read), float16 [N, F'], with the template and upgrade columns that are
    zero in every sample of the data left out (a column that is always 0 is inert: the same function as the full-width spec_v2), and the
    compressed spec. Sample-dependent columns come from featurize_v2 once per (game, sample); the time-dependent misc per decision."""
    spec = AC.spec_v2(n_tmpl, n_upg)
    idx, game, tau = D["i_" + which], D["game"].astype(np.int64), D["tau"].astype(np.float64)
    oov = [0]
    keys = sorted({(int(g), int(j)) for g, j in zip(game, idx) if j >= 0})
    pos = {k: i for i, k in enumerate(keys)}
    U = np.zeros((len(keys), AC.width(spec)), np.float32)
    trs = {}
    for i, (g, j) in enumerate(keys):
        tr = trs.get(g)
        if tr is None:
            tr = trs[g] = [(float(t), own, foe) for t, own, foe in D["tables"][g]]
        U[i] = AC.featurize_v2(tr, j, float(tr[j][0]), spec, oov)
    keep, groups, o = [], [], 0
    for name, w, e in spec["groups"]:
        cols = np.arange(o, o + w)
        if name.endswith(("_bow", "_upg")):
            cols = cols[(U[:, o:o + w] != 0).any(0)]
        keep.append(cols)
        groups.append([name, int(len(cols)), e])
        o += w
    keep = np.concatenate(keep)
    Uk = U[:, keep]
    X = np.zeros((len(tau), len(keep) + 3), np.float16)
    has = idx >= 0
    rows = np.asarray([pos[(int(g), int(j))] for g, j in zip(game[has], idx[has])], np.int64)
    X[has, :len(keep)] = Uk[rows]
    t_s = np.asarray([trs[int(g)][int(j)][0] for g, j in zip(game[has], idx[has])], np.float64)
    X[:, -3] = np.minimum(tau, AC.T_NORM) / AC.T_NORM
    X[has, -2] = np.minimum(tau[has] - t_s, 60.0) / 30.0
    X[has, -1] = 1.0
    cspec = {"v": 2, "groups": groups, "misc": 3, "n_tmpl": n_tmpl, "n_upg": n_upg, "compressed": True}
    return X, cspec, oov[0]


def folds_of(eps: list, K: int) -> np.ndarray:
    return np.asarray([int(hashlib.md5(e["ep"].encode()).hexdigest(), 16) % K for e in eps], np.int64)


# ------------------------------------------------------------------------------------------------------------------------ metrics
def auc(x, y):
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


def per_game(game, tau, G, V, n_games):
    """Sufficient statistics per game: overall and per phase [n, sum G, sum G^2, sum V, sum (G - V)^2], and V at the last decision <= 300 s."""
    ph = np.searchsorted(np.asarray(PHASES), tau, side="right") - 1
    S = np.zeros((n_games, 1 + len(PHASES), 5))
    for k in range(1 + len(PHASES)):
        sel = np.ones(len(game), bool) if k == 0 else ph == k - 1
        gg = game[sel]
        for c, val in enumerate((np.ones(sel.sum()), G[sel], G[sel] ** 2, V[sel], (G[sel] - V[sel]) ** 2)):
            S[:, k, c] = np.bincount(gg, weights=val, minlength=n_games)
    v300 = np.full(n_games, np.nan)
    early = tau <= 300.0
    last = {}
    for i in np.nonzero(early)[0]:
        last[int(game[i])] = i                 # decisions are in time order within a game
    for g, i in last.items():
        v300[g] = V[i]
    return S, v300


def stats_from(S, v300, won, games):
    """Metrics over the games `games` (with repeats for a bootstrap)."""
    out = {}
    Sg = S[games]
    w = won[games]
    for k in range(1 + len(PHASES)):
        n = Sg[:, k, 0]
        ok = n > 0
        if ok.sum() < 3:
            continue
        nk = n[ok]
        mg, mg2, mv, sse = Sg[ok, k, 1] / nk, Sg[ok, k, 2] / nk, Sg[ok, k, 3] / nk, Sg[ok, k, 4] / nk
        var_g = mg2.mean() - mg.mean() ** 2               # DESIGN_NOTES section 4: games weigh the same
        tot_n = nk.sum()
        pooled_var = Sg[ok, k, 2].sum() / tot_n - (Sg[ok, k, 1].sum() / tot_n) ** 2
        name = "all" if k == 0 else PH_NAMES[k - 1]
        # the learner's CriticMonitor (bot/impala.py) scores the game's mean V in the phase against the outcome R = +1 won, -1 otherwise
        R = np.where(w[ok], 1.0, -1.0)
        var_r = float(((R - R.mean()) ** 2).sum())
        out[name] = {"games": int(ok.sum()), "ev": float(1.0 - sse.mean() / var_g) if var_g > 0 else None,
                     "ev_pooled": float(1.0 - Sg[ok, k, 4].sum() / tot_n / pooled_var) if pooled_var > 0 else None,
                     "ev_mon": float(1.0 - ((R - mv) ** 2).sum() / var_r) if var_r > 0 else None,
                     "bias": float((mv - mg).mean()), "auc": auc(mv, w[ok])}
    ok = ~np.isnan(v300[games])
    out["auc_v300"] = auc(v300[games][ok], w[ok]) if ok.sum() >= 3 else None
    return out


def metrics(game, tau, G, vals: dict, won, n_games, B=2000, seed=0) -> dict:
    keep = np.nonzero(np.bincount(game, minlength=n_games) > 0)[0]
    SS = {m: per_game(game, tau, G, v, n_games) for m, v in vals.items()}
    point = {m: stats_from(S, v3, won, keep) for m, (S, v3) in SS.items()}
    rng = np.random.default_rng(seed)
    boots = {m: [] for m in vals}
    for _ in range(B):
        gs = rng.choice(keep, size=len(keep), replace=True)
        if not won[gs].any() or won[gs].all():
            continue
        for m, (S, v3) in SS.items():
            boots[m].append(stats_from(S, v3, won, gs))

    def ci(xs):
        xs = [x for x in xs if x is not None]
        return [float(np.percentile(xs, 5)), float(np.percentile(xs, 95))] if len(xs) > 20 else None
    out = {}
    for m in vals:
        o = {}
        for ph, d in point[m].items():
            if ph == "auc_v300":
                o[ph] = {"point": d, "ci90": ci([b.get("auc_v300") for b in boots[m]])}
                continue
            o[ph] = {k: {"point": v, "ci90": ci([b.get(ph, {}).get(k) for b in boots[m]])} for k, v in d.items() if k != "games"}
            o[ph]["games"] = d["games"]
        out[m] = o
    pairs = {}
    names = list(vals)
    for a_ in names:
        for b_ in names:
            if a_ >= b_:
                continue
            pd = {}
            for ph, key in (("all", "ev"), ("all", "ev_pooled"), ("0-5m", "auc"), ("0-5m", "ev"), ("0-5m", "ev_mon"), ("5-10m", "auc"),
                            ("10-20m", "auc"), ("20m+", "auc")):
                xs = [x.get(ph, {}).get(key) for x in boots[a_]]
                ys = [y.get(ph, {}).get(key) for y in boots[b_]]
                dd = [x - y for x, y in zip(xs, ys) if x is not None and y is not None]
                pa, pb = point[a_].get(ph, {}).get(key), point[b_].get(ph, {}).get(key)
                pd[f"{ph}_{key}"] = {"point": (pa - pb) if pa is not None and pb is not None else None,
                                     "ci90": [float(np.percentile(dd, 5)), float(np.percentile(dd, 95))] if len(dd) > 20 else None}
            pairs[f"{a_}-{b_}"] = pd
    return {"critics": out, "paired": pairs, "boot_resamples": len(next(iter(boots.values())))}


# ------------------------------------------------------------------------------------------------------------------------ fitting
class Head(nn.Module):
    """A critic as the fit sees it: f(c, priv)."""

    def __init__(self, kind: str, d: int, F: int, value_sd=None, spec=None, n_res: int = 16):
        super().__init__()
        from bot.imitate import mlp
        self.kind = kind
        if kind == "f_refit":
            self.m = mlp(d, d, 1)
            self.m.load_state_dict(value_sd)
        elif kind in ("pc_v1", "pc_v1f", "pc_v2", "pc_v2r"):
            from bot import priv as PV
            self.m = PV.PrivCritic(d, F)
            if kind != "pc_v1f":                # pc_v1f: the same network from its own random start (no f_now in it)
                v = mlp(d, d, 1)
                v.load_state_dict(value_sd)
                self.m.warm_start(v)
        else:
            self.m = AC.ASBaseline(d, spec, n_res=n_res, use_priv=kind != "as_c")

    def forward(self, c, p):
        if self.kind == "f_refit":
            return self.m(c).squeeze(-1)
        return self.m(c, p)


def fit_one(kind, X_c, X_p, G, tr, va, te, d, F, value_sd, spec, a, log, tag=None):
    torch.manual_seed(a.seed)
    net = Head(kind, d, F, value_sd, spec, a.n_res)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    Xc, Xp, Y = torch.from_numpy(X_c), (torch.from_numpy(X_p) if X_p is not None else None), torch.from_numpy(G)

    def batch(ix):
        c = Xc[ix].float()
        p = Xp[ix].float() if Xp is not None else None
        return c, p

    @torch.no_grad()
    def predict(ix):
        net.eval()
        out = []
        for i in range(0, len(ix), 8192):
            c, p = batch(ix[i:i + 8192])
            out.append(net(c, p))
        net.train()
        return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

    def loss_of(ix):
        v = predict(ix)
        return float(0.5 * np.mean((v - G[ix]) ** 2))
    rng = np.random.default_rng(a.seed)
    best, best_sd, bad = loss_of(va), {k: v.clone() for k, v in net.state_dict().items()}, 0
    t0 = time.time()
    # early stopping on the validation games' loss, checked every --eval-every of an epoch (patience counts checks): a 16-block critic on a
    # few hundred games overfits within an epoch or two, so a per-epoch check would pick too late and waste the patience epochs
    steps_ep = max(1, math.ceil(len(tr) / a.batch))
    every = max(1, int(round(a.eval_every * steps_ep)))
    step, best_step, stop = 0, 0, False
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), a.batch):
            ix = perm[i:i + a.batch]
            c, p = batch(ix)
            loss = 0.5 * ((net(c, p) - Y[ix]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), a.max_grad)
            opt.step()
            step += 1
            if step % every == 0:
                lv = loss_of(va)
                if lv < best - 1e-5:
                    best, best_sd, bad, best_step = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0, step
                else:
                    bad += 1
                    if bad >= a.patience:
                        stop = True
                        break
        if stop:
            break
    net.load_state_dict(best_sd)
    if getattr(a, "save_models", None) and tag is not None:      # the fitted critic itself (its own module's state), e.g. a V_P start
        os.makedirs(a.save_models, exist_ok=True)
        torch.save(net.m.state_dict(), os.path.join(a.save_models, f"{kind}_{tag}.pt"))
    ep_done, ep_best = round(step / steps_ep, 2), round(best_step / steps_ep, 2)
    log(f"  {kind}: {ep_done} epochs (best at {ep_best}), best val loss {best:.4f}, {time.time() - t0:.0f} s")
    return predict(te), {"epochs": ep_done, "best_epoch": ep_best, "val_loss": best, "s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--weights", required=True, help="the snapshot critic_data used (its value head = f_now, the warm starts)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-fold", type=int, default=-1, help="fit this fold only (parallel runs; --merge joins them); with --test-data "
                    "any value >= 0 saves this run's models for --merge")
    ap.add_argument("--merge", nargs="*", default=None, help="fold result files (.oof.npz) to join into one report")
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4, help="validation checks without improvement before stopping")
    ap.add_argument("--eval-every", type=float, default=0.25, help="validation check every this fraction of an epoch")
    ap.add_argument("--train-stride", type=int, default=1, help="fit on every s-th decision of the training and validation games "
                    "(consecutive decisions are 2-3 s apart and nearly the same; the test games are always scored on every decision)")
    ap.add_argument("--max-grad", type=float, default=1.0)
    ap.add_argument("--n-res", type=int, default=16, help="ResBlocks (AlphaStar: 16)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-core", action="store_true", help="privileged inputs alone (the gate games: no tape, no core c): d = 0, "
                    "models adj_ref / as_v1 / as_v2 only")
    ap.add_argument("--save-models", default=None, help="save each fitted critic's state here (<model>_<split>.pt)")
    ap.add_argument("--test-data", nargs="*", default=None, help="transfer instead of folds: fit once on all --data games (early "
                    "stopping on their fold 0) and score only these games (e.g. a later run the snapshot's head never trained on)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    n_fit_games = sum(len(json.load(open(p[:-4] + ".json"))["episodes"]) for p in a.data) if a.test_data else None
    D = load(a.data + (a.test_data or []))
    data_key = [[os.path.basename(p), int(np.load(p)["tau"].shape[0])] for p in a.data + (a.test_data or [])]   # file order = decision index
    eps = D["episodes"]
    n_games = len(eps)
    game, tau, G = D["game"].astype(np.int64), D["tau"].astype(np.float64), D["G"].astype(np.float32)
    won = np.asarray([e["won"] is True for e in eps], bool)
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    n_tmpl, n_upg, d = int(ck["cfg"]["n_tmpl"]), int(ck["cfg"]["n_upg"]), int(ck["cfg"]["d"])
    value_sd = ck["value"]
    models = [m for m in a.models.split(",") if m]
    if a.no_core:
        d = 0
        bad = [m for m in models if m not in ("adj_ref", "as_v1", "as_v2")]
        if bad:
            raise SystemExit(f"--no-core: {bad} need the policy's core")
    fold = folds_of(eps, a.folds)[game]
    if a.merge is not None:
        oof = {m: np.full(len(tau), np.nan, np.float32) for m in models}
        fits = {}
        for p in a.merge:
            z = np.load(p, allow_pickle=True)
            # (5 Nov) the parts index decisions by their position in --data: the same files in the same order, or the values land on the
            # wrong decisions (a merge in another file order once scrambled every fitted critic but one; caught by its numbers)
            got = json.loads(str(z["data"])) if "data" in z.files else None
            if got is None:
                log(f"[critic_fit] WARNING {p} has no --data record (written before the check): its file order is not verified")
            elif got != data_key:
                raise SystemExit(f"--merge: {p} was fitted on --data {got}, not {data_key} (same files, same order)")
            for m in models:
                if m in z.files:
                    sel = ~np.isnan(z[m])
                    oof[m][sel] = z[m][sel]
            fits.update(json.loads(str(z["fits"])))
    else:
        log(f"[critic_fit] {n_games} games ({int(won.sum())} won), {len(tau)} decisions; models {models}; {a.folds} folds")
        X_c = D["c"]
        X_p = {"pc_v1": D["p1_read"], "pc_v1f": D["p1_read"], "as_v1": D["p1_read"]}
        spec_v1 = AC.spec_v1(D["p1_read"].shape[1])
        specs = {"pc_v1": spec_v1, "pc_v1f": spec_v1, "as_v1": spec_v1, "as_c": spec_v1}
        for ms, which in ((("as_v2", "pc_v2"), "ideal"), (("as_v2r", "pc_v2r"), "read")):
            if any(m in models for m in ms):
                t1 = time.time()
                X, sp, oov = v2_matrix(D, which, n_tmpl, n_upg)
                for m in ms:
                    X_p[m], specs[m] = X, sp
                log(f"[critic_fit] v2 {which}: {X.shape} in {time.time() - t1:.0f} s, out-of-range ids {oov}")
        oof = {m: np.full(len(tau), np.nan, np.float32) for m in models}
        if "f_now" in oof:
            oof["f_now"] = D["V_f"].astype(np.float32)
        if "adj_ref" in oof:
            p1 = D["p1_read"].astype(np.float64)
            lg = np.where(p1[:, -1] > 0, p1[:, -2] * 10.0, 0.0)
            oof["adj_ref"] = (2.0 / (1.0 + np.exp(-lg)) - 1.0).astype(np.float32)
        fits = {}
        if a.test_data:
            is_te = game >= n_fit_games
            splits = [("transfer", np.nonzero(~is_te & (fold != 0))[0], np.nonzero(~is_te & (fold == 0))[0], np.nonzero(is_te)[0])]
        else:
            splits = [(f"fold{k}", np.nonzero((fold != k) & (fold != (k + 1) % a.folds))[0], np.nonzero(fold == (k + 1) % a.folds)[0],
                       np.nonzero(fold == k)[0]) for k in range(a.folds) if a.only_fold < 0 or k == a.only_fold]
        for k, tr, va, te in splits:
            if a.train_stride > 1:
                tr, va = tr[::a.train_stride], va[::a.train_stride]
            log(f"[critic_fit] {k}: train {len(tr)}, val {len(va)}, test {len(te)} decisions (stride {a.train_stride})")
            for m in models:
                if m in ("f_now", "adj_ref"):
                    continue
                Xp = X_p.get(m)
                if Xp is not None and m.startswith(("as_v2", "pc_v2")):
                    unseen = Xp[tr].astype(np.float32).max(0) == 0          # a column no training game has: kept at 0 (no untrained weight)
                    Xp = Xp.copy()
                    Xp[:, unseen] = 0
                pred, info = fit_one(m, X_c, Xp, G, tr, va, te, d, (Xp.shape[1] if Xp is not None else 0), value_sd, specs.get(m), a, log,
                                     tag=k)
                oof[m][te] = pred
                fits[f"{m}/{k}"] = info
        if a.only_fold >= 0:            # a part of a parallel run (a fold; with --test-data, a subset of --models): --merge joins them
            np.savez(a.out + f".fold{a.only_fold}.oof.npz", fits=json.dumps(fits), data=json.dumps(data_key), **oof)
            log(f"[critic_fit] fold {a.only_fold} done in {time.time() - t0:.0f} s")
            return 0
    sc = np.nonzero(game >= n_fit_games)[0] if a.test_data else np.arange(len(tau))      # the decisions scored
    vals = {m: v[sc].astype(np.float64) for m, v in oof.items() if not np.isnan(v[sc]).any()}
    res = metrics(game[sc], tau[sc], G[sc].astype(np.float64), vals, won, n_games, B=a.boot)
    gate = {}
    for m, o in res["critics"].items():
        g_ = lambda ph, k, part="point": (o.get(ph, {}).get(k, {}) or {}).get(part)
        ev, ev5, au = g_("all", "ev"), g_("0-5m", "ev"), g_("0-5m", "auc")
        au_ci = g_("0-5m", "auc", "ci90")
        biases = [g_(ph, "bias") for ph in PH_NAMES if g_(ph, "bias") is not None]
        ok = lambda x, lo: x is not None and x >= lo
        gate[m] = {"ev_all": ev, "ev_0_5m": ev5, "auc_0_5m": au, "auc_0_5m_ci90": au_ci,
                   "max_abs_bias": max(abs(b) for b in biases) if biases else None,
                   # the brief's gate: EV >= 0.4 (over the game) and AUC >= 0.7 at 0-5 min, point estimates
                   "pass": bool(ok(ev, 0.4) and ok(au, 0.7)),
                   # the strict reading: both at 0-5 min
                   "pass_0_5m": bool(ok(ev5, 0.4) and ok(au, 0.7)),
                   # DESIGN_NOTES 1 Nov section 4, G2 (i) + (ii) (Hard): AUC [0,300) >= 0.70 with its lower bound >= 0.60, |bias| <= 0.10
                   "pass_g2_i_ii": bool(ok(au, 0.7) and au_ci is not None and au_ci[0] >= 0.6 and biases and max(abs(b) for b in biases) <= 0.10)}
    gs = np.unique(game[sc])
    out = {"games": int(len(gs)), "wins": int(won[gs].sum()), "decisions": int(len(sc)), "split": "transfer" if a.test_data else f"{a.folds} folds",
           "fit_games": int(n_fit_games) if a.test_data else None, "models": list(vals), "gate": gate,
           "fits": fits, "args": vars(a), **res, "seconds": round(time.time() - t0, 1),
           "data_counts": [json.load(open(p[:-4] + ".json"))["counts"] for p in a.data + (a.test_data or [])]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    np.savez(a.out[:-5] + ".oof.npz", **{m: v for m, v in oof.items()})
    for m, gt in gate.items():
        f3 = lambda x: "-" if x is None else f"{x:.3f}"
        log(f"[critic_fit] {m:8s} EV {f3(gt['ev_all'])} EV0-5 {f3(gt['ev_0_5m'])} AUC0-5 {f3(gt['auc_0_5m'])} {gt['auc_0_5m_ci90']} "
            f"|bias| {f3(gt['max_abs_bias'])} -> brief {'PASS' if gt['pass'] else 'no'}, 0-5m {'PASS' if gt['pass_0_5m'] else 'no'}, "
            f"G2(i,ii) {'PASS' if gt['pass_g2_i_ii'] else 'no'}")
    log(f"[critic_fit] -> {a.out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
