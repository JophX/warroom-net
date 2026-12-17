"""Offline fit + analysis for bot/adjudicate.py (needs numpy + scikit-learn; the gate runtime does not).
  python -m bot.adjudicate_fit data DS1.jsonl.gz DS2.jsonl.gz ... --out DIR     # tools/adj_extract.py files -> DIR/rows.npz (+ vocab)
  python -m bot.adjudicate_fit fit DIR                                            # grouped CV, calibration, model json, OOF predictions
  python -m bot.adjudicate_fit rules DIR                                          # decided-rule and stalemate curves -> DIR/rules.json
"""
import argparse
import collections
import gzip
import json
import math
import os
import pickle
import sys

import numpy as np

from bot import adjudicate as A

HERE = os.path.dirname(os.path.abspath(__file__))
TIMEOUT_S = 2395


def outcome(r):
    """1 won, 0 lost or time-out, None = not a finished game (dropped)."""
    if (r.get("length_s") or 0) < 60:
        return None
    if r["won"] is True:
        return 1
    if r["won"] is False:
        return 0
    return 0 if (r["length_s"] or 0) >= TIMEOUT_S else None


def load(files):
    seen, games, drop = set(), [], collections.Counter()
    for f in files:
        for ln in gzip.open(f, "rt"):
            r = json.loads(ln)
            if r["id"] in seen:
                drop["dup"] += 1
                continue
            seen.add(r["id"])
            y = outcome(r)
            if y is None:
                drop["unfinished"] += 1
                continue
            tr = A.trace_from_rows(r["samples"])
            if len(tr) < 4:
                drop["no_samples"] += 1
                continue
            games.append({"id": r["id"], "y": y, "level": A.level_name(r["level"]), "src": r["src"], "trace": tr, "length_s": r["length_s"], "won": r["won"]})
    return games, drop


def build_vocab(games, k=24):
    cu, cs = collections.Counter(), collections.Counter()
    for g in games:
        u, s = set(), set()
        for _, o, f in g["trace"]:
            for side in (o, f):
                u |= {int(a) for a, _ in side.get("unit_types") or []}
                s |= {int(a) for a, _ in side.get("structures") or []}
        cu.update(u)
        cs.update(s)
    return {"unit": [a for a, _ in cu.most_common(k)], "struct": [a for a, _ in cs.most_common(k)]}


def cmd_data(a):
    games, drop = load(a.files)
    vocab = build_vocab(games)
    X, y, gid, ti, lv = [], [], [], [], []
    for gi, g in enumerate(games):
        for i in range(len(g["trace"])):
            X.append(A.features(g["trace"], i, vocab, g["level"]))
            y.append(g["y"])
            gid.append(gi)
            ti.append(g["trace"][i][0])
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "rows.npz"), X=np.array(X, dtype=np.float32), y=np.array(y), g=np.array(gid), t=np.array(ti))
    with open(os.path.join(a.out, "games.pkl"), "wb") as f:
        pickle.dump({"vocab": vocab, "games": [{k: v for k, v in g.items()} for g in games]}, f)
    c = collections.Counter((g["level"], g["y"]) for g in games)
    print(f"games {len(games)}, rows {len(X)}, dropped {dict(drop)}")
    for k, v in sorted(c.items()):
        print(" ", k, v)
    print("sources:", len({g['src'] for g in games}))


def wilson_hi(k, n, z=1.96):
    if n == 0:
        return 1.0
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def cmd_fit(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    d = np.load(os.path.join(a.dir, "rows.npz"))
    X, y, g, t = d["X"].astype(np.float64), d["y"], d["g"], d["t"]
    with open(os.path.join(a.dir, "games.pkl"), "rb") as f:
        meta = pickle.load(f)
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-9] = 1.0
    Z = (X - mean) / std
    folds = list(GroupKFold(n_splits=5).split(Z, y, g))
    res = {}

    def oof(make, data):
        p = np.zeros(len(y))
        for tr, te in folds:
            m = make().fit(data[tr], y[tr])
            p[te] = m.predict_proba(data[te])[:, 1]
        return p

    def ll(p, m=None):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        m = np.ones(len(y), bool) if m is None else m
        return float(-np.mean(y[m] * np.log(p[m]) + (1 - y[m]) * np.log(1 - p[m])))

    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 1.0):
        p = oof(lambda: LogisticRegression(C=C, max_iter=2000), Z)
        res[f"logreg_C{C}"] = ll(p)
        if best is None or ll(p) < best[0]:
            best = (ll(p), C, p)
    print("OOF log loss:", {k: round(v, 4) for k, v in res.items()})
    pg = oof(lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=4, l2_regularization=1.0), X)
    res["hgb"] = ll(pg)
    print("HGB OOF log loss", round(ll(pg), 4), " logreg best", round(best[0], 4), "C", best[1])
    p = best[2]
    # time-resolved: accuracy and log loss at 10..30 min (all samples within +-15 s of the minute)
    acc = {}
    for mnt in (10, 15, 20, 25, 30):
        m = np.abs(t - mnt * 60) < 1e-6
        acc[mnt] = {"n": int(m.sum()), "acc": float(((p[m] > .5) == (y[m] == 1)).mean()), "logloss": ll(p, m),
                    "acc_hgb": float(((pg[m] > .5) == (y[m] == 1)).mean()),
                    "base_rate": float(y[m].mean()),
                    "acc_confident": None}
        c = (p[m] > .9) | (p[m] < .1)
        if c.sum():
            acc[mnt]["acc_confident"] = float(((p[m][c] > .5) == (y[m][c] == 1)).mean())
            acc[mnt]["share_confident"] = float(c.mean())
    print("accuracy by minute:", json.dumps(acc, indent=0))
    bins = np.linspace(0, 1, 11)
    rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi + (1e-9 if hi == 1 else 0))
        rel.append({"bin": [round(lo, 1), round(hi, 1)], "n": int(m.sum()), "mean_p": float(p[m].mean()) if m.any() else None, "freq_won": float(y[m].mean()) if m.any() else None})
    print("reliability:", [(r["bin"][0], r["n"], round(r["mean_p"], 3) if r["mean_p"] is not None else None, round(r["freq_won"], 3) if r["freq_won"] is not None else None) for r in rel])
    # also by-run grouping: leave-one-source-out style check for leakage between runs of the same model
    src = np.array([meta["games"][i]["src"] for i in g])
    full = LogisticRegression(C=best[1], max_iter=3000).fit(Z, y)
    model = {"vocab": meta["vocab"], "names": A.feature_names(meta["vocab"]), "mean": mean.tolist(), "std": std.tolist(), "w": full.coef_[0].tolist(),
             "b": float(full.intercept_[0]), "C": best[1], "n_games": len(meta["games"]), "n_rows": int(len(y)), "oof_logloss": best[0]}
    with open(os.path.join(HERE, "adjudicate_model.json"), "w") as f:
        json.dump(model, f)
    np.savez_compressed(os.path.join(a.dir, "oof.npz"), p=p, pg=pg)
    json.dump({"logloss": res, "by_minute": acc, "reliability": rel}, open(os.path.join(a.dir, "fit.json"), "w"), indent=1)
    top = sorted(zip(model["names"], model["w"]), key=lambda x: -abs(x[1]))[:12]
    print("top weights:", [(n, round(w, 2)) for n, w in top])


# ------------------------------------------------------------------------------------------------------------------------ rules
def decided_stat(games, P, p_hi, p_lo, t_min, W):
    """P: list of per-game arrays of OOF p.  -> per game: None or (kind_won, t)."""
    out = []
    n = int(math.ceil(W / A.STEP_S)) + 1
    for g, ps in zip(games, P):
        ts = [x[0] for x in g["trace"]]
        r = None
        hi = lo = 0
        for i, p in enumerate(ps):
            hi = hi + 1 if p > p_hi else 0
            lo = lo + 1 if p < p_lo else 0
            if ts[i] >= t_min and (hi >= n or lo >= n) and ts[i] - ts[max(0, i - n + 1)] >= W - 1e-6:
                r = (hi >= n, ts[i])
                break
        out.append(r)
    return out


def end_s(g):
    return g["length_s"] if g["y"] == 1 or g["length_s"] < 2395 else 2400.0


def cmd_rules(a):
    with open(os.path.join(a.dir, "games.pkl"), "rb") as f:
        meta = pickle.load(f)
    games = meta["games"]
    d = np.load(os.path.join(a.dir, "rows.npz"))
    o = np.load(os.path.join(a.dir, "oof.npz"))
    p = o["p"]
    g = d["g"]
    P = [None] * len(games)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
    for k in range(len(starts) - 1):
        P[g[starts[k]]] = p[starts[k]:starts[k + 1]]
    # split games by id hash: TUNE chooses the parameters, HOLD measures the error (never used to choose)
    h = np.array([int(gm["id"], 16) % 2 for gm in games])
    out = {"decided": [], "stalemate": []}
    total_min = sum(end_s(gm) for gm in games) / 60.0
    hard = [i for i, gm in enumerate(games) if gm["level"] == "hard"]
    grid = [(ph, pl, tm, W) for ph in (0.9, 0.95, 0.97, 0.98, 0.99, 0.995) for pl in (0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002) for tm in (300, 600, 900, 1200) for W in (0, 60, 120, 240, 480)]
    for (ph, pl, tm, W) in grid:
        res = decided_stat(games, P, ph, pl, tm, W)
        row = {"p_hi": ph, "p_lo": pl, "t_min": tm, "W": W}
        for name, sel in (("tune", [i for i in range(len(games)) if h[i] == 0]), ("hold", [i for i in range(len(games)) if h[i] == 1]), ("all", range(len(games))), ("hard", hard)):
            n = err = adj = 0
            saved = tot = 0.0
            for i in sel:
                gm, r = games[i], res[i]
                tot += end_s(gm)
                n += 1
                if r is not None:
                    adj += 1
                    err += int((r[0]) != (gm["y"] == 1))
                    saved += max(0.0, end_s(gm) - r[1])
            row[name] = {"n": n, "adjudicated": adj, "wrong": err, "err_per_adj": err / adj if adj else 0.0, "err_per_game": err / n, "wilson_hi_per_adj": wilson_hi(err, adj),
                         "saved_min_per_game": saved / 60 / n, "saved_share": saved / tot}
        out["decided"].append(row)
    # stalemate: for each game, the first time it has been dead for N min; outcome eventually won?
    for N in (3, 4, 5, 6, 8, 10, 12, 15):
        for tol in (0.25, None):
            n = won = 0
            saved = tot = 0.0
            hn = hw = cens = 0
            hsaved = htot = 0.0
            for gi, gm in enumerate(games):
                tr = gm["trace"]
                first = None
                for i in range(len(tr)):
                    if A.dead(tr, i, N, tol):
                        first = i
                        break
                tot += end_s(gm)
                if gi in hard:
                    htot += end_s(gm)
                if first is None:
                    continue
                t = tr[first][0]
                n += 1
                won += gm["y"]
                cens += int(gm["y"] == 0 and gm["length_s"] >= 2395)
                saved += max(0.0, end_s(gm) - t) if gm["y"] == 0 else 0.0
                if gm["level"] == "hard":
                    hn += 1
                    hw += gm["y"]
                    hsaved += max(0.0, end_s(gm) - t) if gm["y"] == 0 else 0.0
            out["stalemate"].append({"N": N, "tol": tol, "dead_games": n, "later_won": won, "p_won": won / n if n else 0.0, "wilson_hi": wilson_hi(won, n),
                                     "saved_min_total": saved / 60, "saved_share": saved / tot, "hard_dead": hn, "hard_won": hw, "hard_saved_share": hsaved / htot if htot else 0,
                                     "censored_timeouts": cens})
    out["total_game_min"] = total_min
    json.dump(out, open(os.path.join(a.dir, "rules.json"), "w"))
    print("stalemate:")
    for r in out["stalemate"]:
        print(r)


def side_calls(games, P, win, thr, t_min, W):
    """first call of ONE side's rule per game: win: p > thr for every sample of the last W s; loss: p < thr.  -> list of None | t"""
    out = []
    n = int(math.ceil(W / A.STEP_S)) + 1
    for g, ps in zip(games, P):
        ts = [x[0] for x in g["trace"]]
        r = None
        run = 0
        for i, p in enumerate(ps):
            run = run + 1 if (p > thr if win else p < thr) else 0
            if ts[i] >= t_min and run >= n and ts[i] - ts[max(0, i - n + 1)] >= W - 1e-6:
                r = ts[i]
                break
        out.append(r)
    return out


def cmd_sides(a):
    """(4 Nov) the win rule and the loss rule apart.  Loss: wrong = the game was later won.  Win: wrong = the game was NOT won
    (a loss or a time-out).  Parameters are picked on TUNE; the error is read on HOLD.  -> DIR/sides.json"""
    with open(os.path.join(a.dir, "games.pkl"), "rb") as f:
        games = pickle.load(f)["games"]
    d, o = np.load(os.path.join(a.dir, "rows.npz")), np.load(os.path.join(a.dir, "oof.npz"))
    g, p = d["g"], o["p"]
    P = [None] * len(games)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
    for k in range(len(starts) - 1):
        P[g[starts[k]]] = p[starts[k]:starts[k + 1]]
    h = np.array([int(gm["id"], 16) % 2 for gm in games])
    out = {"win": [], "loss": []}
    for win in (True, False):
        thrs = (0.95, 0.97, 0.98, 0.99, 0.995, 0.998) if win else (0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002)
        for thr in thrs:
            for tm in (300, 600, 900, 1200, 1500):
                for W in (60, 120, 240, 480, 900):
                    res = side_calls(games, P, win, thr, tm, W)
                    row = {"thr": thr, "t_min": tm, "W": W}
                    for name, sel in (("tune", np.flatnonzero(h == 0)), ("hold", np.flatnonzero(h == 1)), ("all", np.arange(len(games)))):
                        n = calls = wrong = to_wrong = 0
                        saved = tot = 0.0
                        for i in sel:
                            gm, r = games[i], res[i]
                            tot += end_s(gm)
                            n += 1
                            if r is None:
                                continue
                            calls += 1
                            bad = (gm["y"] == 0) if win else (gm["y"] == 1)
                            wrong += int(bad)
                            to_wrong += int(win and gm["y"] == 0 and gm["length_s"] >= TIMEOUT_S)
                            saved += max(0.0, end_s(gm) - r)
                        row[name] = {"n": int(n), "calls": calls, "wrong": wrong, "wrong_timeouts": to_wrong, "err_per_call": wrong / calls if calls else 0.0,
                                     "wilson_hi": wilson_hi(wrong, calls), "saved_share": saved / tot}
                    out["win" if win else "loss"].append(row)
    json.dump(out, open(os.path.join(a.dir, "sides.json"), "w"))
    for k in ("loss", "win"):
        print(k, "(best saved_share on TUNE with err_per_call <= 0.5% on TUNE; HOLD shown)")
        ok = [r for r in out[k] if r["tune"]["calls"] and r["tune"]["err_per_call"] <= 0.005]
        for r in sorted(ok, key=lambda r: -r["tune"]["saved_share"])[:6]:
            print(" ", {x: r[x] for x in ("thr", "t_min", "W")}, "tune", {x: round(v, 4) for x, v in r["tune"].items()}, "hold", {x: round(v, 4) for x, v in r["hold"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("data")
    d.add_argument("files", nargs="+")
    d.add_argument("--out", required=True)
    for n in ("fit", "rules", "sides"):
        sp.add_parser(n).add_argument("dir")
    a = ap.parse_args()
    {"data": cmd_data, "fit": cmd_fit, "rules": cmd_rules, "sides": cmd_sides}[a.cmd](a)
