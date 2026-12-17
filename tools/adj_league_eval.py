"""(12 Nov 2026, adj-league-1212) Measure and fit the league adjudicator offline.  numpy + scikit-learn (the hosts have neither: run on the PC).

  python tools/adj_league_eval.py --snap DIR --acts FILE [FILE ...] [--fit-out bot/adjudicate_model_league.json]

 --snap  DIR/<host>/*.session.json.samples.jsonl : copies of the engine's 30 s sample files of league games (the actors delete them at game end, so a
         read-only copier on each host keeps the latest copy; the game number g is in the file name)
 --acts  lines of {host, g, role, member, won, length_s, wall_s, resigned, ...} from the hosts' <run>/actors.jsonl (the game's outcome)
Reports: (1) the existing built-in-AI adjudicator's calls on these league games, (2) a league refit with game-grouped cross-validation, the loss rule's
false-call rate (a called loss the bot won / a time-out) with a Wilson 95% upper bound and the game time it would save, (3) the stalemate rule
(dead()) the same way, (4) the share of game time after the outcome was decided (definition in decided_time()).
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bot import adjudicate as A          # noqa: E402
from bot import adjudicate_fit as F      # noqa: E402

TIMEOUT_S = 2395.0


def load_games(snap, acts, only_league=True):
    rows = {}
    for fl in acts:
        for ln in open(fl, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            rows[(r["host"], r["g"])] = r
    games = []
    for host in sorted(os.listdir(snap)):
        for fn in glob.glob(os.path.join(snap, host, "*.jsonl")):
            m = re.search(r"_(\d+)\.session", fn)
            r = rows.get((host, int(m.group(1)))) if m else None
            if r is None or (only_league and not r.get("role")) or r.get("length_s") is None:
                continue
            tr = A.read_samples(fn)
            if len(tr) < 4:
                continue
            games.append({"id": f"{host}-{r['g']}", "host": host, "g": r["g"], "role": r["role"], "member": r["member"], "won": r["won"],
                          "length_s": float(r["length_s"]), "resigned": bool(r.get("resigned")), "wall_s": r.get("wall_s"), "trace": tr,
                          "y": 1 if r["won"] is True else 0, "end_t": tr[-1][0], "t_end": r.get("t_end")})
    return games


def wilson_hi(k, n, z=1.96):
    return F.wilson_hi(k, n, z)


def first_loss_call(ts, ps, p_lo, t_min, W):
    n = int(math.ceil(W / A.STEP_S)) + 1
    for i in range(len(ts)):
        if ts[i] < t_min:
            continue
        lo = max(0, i - n + 1)
        if ts[i] - ts[lo] < W - 1e-6:
            continue
        if all(p < p_lo for p in ps[lo:i + 1]):
            return ts[i]
    return None


def game_end(g):
    """the time the game (played out) ended, in game seconds"""
    return g["length_s"]


def evaluate_loss_rule(games, P, p_lo, t_min, W):
    """-> dict: calls, false_win (called loss on a game the bot won), on_timeout, true_loss, saved_s (game seconds after the call), total_s."""
    c = collections.Counter()
    saved = tot = 0.0
    for g, ps in zip(games, P):
        ts = [x[0] for x in g["trace"]]
        tot += game_end(g)
        t = first_loss_call(ts, ps, p_lo, t_min, W)
        if t is None:
            continue
        c["calls"] += 1
        if g["won"] is True:
            c["false_win"] += 1
        elif g["won"] is None:
            c["on_timeout"] += 1            # a time-out is scored -1 too: the same reward, the rest of the game saved
            saved += max(0.0, game_end(g) - t)
        else:
            c["true_loss"] += 1
            saved += max(0.0, game_end(g) - t)
    c["saved_s"], c["total_s"] = saved, tot
    return dict(c)


class _NoPred:
    """look() with precomputed p's needs a pred that is not None"""


def evaluate_adjudicator(games, P, st):
    """The real Adjudicator.look() (loss rule + stalemate rules, wins off) run sample by sample on each game with the given p series and settings st
    (adjudicate_settings*.json).  -> counters by kind and outcome; saved_s counts the game seconds after the call for every game that is not a win."""
    c = collections.Counter()
    saved = tot = 0.0
    for g, ps in zip(games, P):
        tr = g["trace"]
        tot += game_end(g)
        adj = A.Adjudicator(_NoPred(), **{k: v for k, v in st.items() if k in ("p_lo", "t_min", "W", "stalemate_min", "stalemate_hard_min", "income_tol")})
        adj.win_t_min = 1e12          # wins are never adjudicated in RL
        hit = None
        for i in range(len(tr)):
            hit = adj.look(tr[:i + 1], ps[:i + 1])
            if hit is not None:
                break
        if hit is None:
            continue
        key = hit["kind"]
        c["calls"] += 1
        c[key + "_calls"] += 1
        if g["won"] is True:
            c["false_win"] += 1
            c[key + "_false_win"] += 1
        else:
            c[key + "_ok"] += 1
            sv = max(0.0, game_end(g) - hit["t"])
            saved += sv
            c["saved_wall_s"] += sv * (g["wall_s"] or 0.0) / max(g["length_s"], 1.0)      # actor wall seconds ~ proportional to game seconds within a game
            c["fam_" + g["role"]] += sv * (g["wall_s"] or 0.0) / max(g["length_s"], 1.0)
    c["saved_s"], c["total_s"] = saved, tot
    c["total_wall_s"] = sum(g["wall_s"] or 0.0 for g in games)
    return dict(c)


def decided_time(g, ps, p_dec=0.05):
    """DEFINITION of 'the outcome was already decided' (loss games and time-outs): the first sample after which the predictor's out-of-fold P(win) stays
    below p_dec at every later sample of the trace.  The share of game time after it = (end - t_dec) / end."""
    ts = [x[0] for x in g["trace"]]
    k = len(ps)
    while k > 0 and ps[k - 1] < p_dec:
        k -= 1
    return ts[k] if k < len(ts) else None


def rows_of(games, vocab):
    X, y, gid = [], [], []
    for gi, g in enumerate(games):
        for i in range(len(g["trace"])):
            X.append(A.features(g["trace"], i, vocab, "hard"))
            y.append(g["y"])
            gid.append(gi)
    return np.array(X, np.float64), np.array(y), np.array(gid)


def split_by_game(vec, gid, n):
    out = [[] for _ in range(n)]
    for v, g in zip(vec, gid):
        out[g].append(float(v))
    return out


def fit_logreg(X, y, C):
    from sklearn.linear_model import LogisticRegression
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-9] = 1.0
    m = LogisticRegression(C=C, max_iter=3000).fit((X - mean) / std, y)
    return m, mean, std


def oof_p(games, vocab, C, nfold=5, seed=0):
    from sklearn.model_selection import GroupKFold
    X, y, gid = rows_of(games, vocab)
    # shuffle the game order so a fold is not one host or one hour
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(games))
    g2 = perm[gid]
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=nfold).split(X, y, g2):
        m, mean, std = fit_logreg(X[tr], y[tr], C)
        p[te] = m.predict_proba((X[te] - mean) / std)[:, 1]
    return split_by_game(p, gid, len(games)), X, y, gid


def stalemate_calls(games, minutes=10.0, hard_minutes=15.0, tol=0.25):
    c = collections.Counter()
    saved = 0.0
    for g in games:
        tr = g["trace"]
        hit = None
        for i in range(len(tr)):
            if tr[i][0] < minutes * 60:
                continue
            if A.dead(tr, i, minutes, tol) or (hard_minutes and A.dead(tr, i, hard_minutes, None)):
                hit = tr[i][0]
                break
        if hit is None:
            continue
        c["calls"] += 1
        if g["won"] is True:
            c["false_win"] += 1
        elif g["won"] is False:
            c["on_loss"] += 1
        else:
            c["true_timeout"] += 1
            saved += max(0.0, game_end(g) - hit)
    c["saved_s"] = saved
    return dict(c)


def fmt(r, n_won):
    k = r.get("false_win", 0)
    n = r.get("calls", 0)
    return (f"calls {n:4d} false(won) {k:3d} per-call {100 * k / n if n else 0:5.2f}% (95% hi {100 * wilson_hi(k, n):5.2f}%) per-won-game {100 * k / max(1, n_won):5.2f}%  "
            f"true loss {r.get('true_loss', 0):4d} on time-out {r.get('on_timeout', 0):3d}  saved {100 * r.get('saved_s', 0) / r['total_s']:5.2f}% of game time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", required=True)
    ap.add_argument("--acts", nargs="+", required=True)
    ap.add_argument("--fit-out", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--C", type=float, default=0.0)
    a = ap.parse_args()
    games = load_games(a.snap, a.acts)
    n_won = sum(1 for g in games if g["won"] is True)
    print(f"league games with a trace and a result: {len(games)}  by outcome {collections.Counter(g['won'] for g in games)}")
    print("truncated traces (last sample > 90 s before the end):", sum(1 for g in games if g["length_s"] - g["end_t"] > 90), "| resigned:", sum(g["resigned"] for g in games))
    vocab = F.build_vocab([{"trace": g["trace"]} for g in games])
    pred0 = A.Predictor()
    P0 = [[pred0.p(g["trace"], i, "hard") for i in range(len(g["trace"]))] for g in games]
    st = json.load(open(os.path.join(A.HERE, "adjudicate_settings.json")))
    print("\n(1) EXISTING adjudicator (fitted on built-in AI games), its own loss rule", st["p_lo"], st["t_min"], st["W"])
    print("   ", fmt(evaluate_loss_rule(games, P0, st["p_lo"], st["t_min"], st["W"]), n_won))
    print("    stalemate rule (10/15 min dead) on league games:", stalemate_calls(games))
    from sklearn.metrics import log_loss
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3):
        P, X, y, gid = oof_p(games, vocab, C)
        ll = log_loss(y, np.clip(np.concatenate([np.array(p) for p in P]), 1e-6, 1 - 1e-6))
        print(f"(2) league refit C={C}: OOF log loss {ll:.4f}")
        if best is None or ll < best[0]:
            best = (ll, C, P)
    ll0 = log_loss(y, np.clip(np.concatenate([np.array(p) for p in P0]), 1e-6, 1 - 1e-6))
    print(f"    existing model log loss on the same rows {ll0:.4f}")
    C = a.C or best[1]
    P = oof_p(games, vocab, C)[0] if a.C else best[2]
    print(f"    using C={C}; the loss rule on OUT-OF-FOLD p of the refit (game-grouped 5-fold) and, for comparison, on the existing model's p:")
    for name, PP in (("refit OOF", P), ("existing", P0)):
        for p_lo in (0.1, 0.05, 0.03, 0.01):
            for W in (120, 180, 240):
                print(f"    {name:9s} p_lo {p_lo:<5} W {W} t_min 300:", fmt(evaluate_loss_rule(games, PP, p_lo, 300, W), n_won))
    print("(3) stalemate rule alone:", stalemate_calls(games))
    print("(3b) the whole adjudicator (loss rule + stalemate, wins never) on these games, candidate settings:")
    base = json.load(open(os.path.join(A.HERE, "adjudicate_settings.json")))
    cands = [("existing settings", base)] + [(f"p_lo {pl} W {W} tmin {tm}", {**base, "p_lo": pl, "W": W, "t_min": tm}) for pl in (0.05, 0.03, 0.01) for W in (180, 240) for tm in (300,)]
    for name, PP in (("existing model", P0), ("league refit OOF", P)):
        for cn, st2 in cands:
            r = evaluate_adjudicator(games, PP, st2)
            k, n = r.get("false_win", 0), r.get("calls", 0)
            print(f"    {name:17s} {cn:26s} calls {n:3d} (decided {r.get('decided_calls', 0)}, stalemate {r.get('stalemate_calls', 0)}) false(won) {k} = {100 * k / max(n, 1):.2f}% of calls "
                  f"(95% hi {100 * wilson_hi(k, n):.1f}%), {100 * k / max(n_won, 1):.2f}% of won games (hi {100 * wilson_hi(k, n_won):.1f}%); saved {100 * r['saved_s'] / r['total_s']:.2f}% of game time, "
                  f"{100 * r.get('saved_wall_s', 0) / r['total_wall_s']:.2f}% of actor time")
    tot = sum(game_end(g) for g in games)
    dt = 0.0
    byfam = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for g, ps in zip(games, P):
        td = decided_time(g, ps) if g["won"] is not True else None
        w = max(0.0, game_end(g) - td) if td is not None else 0.0
        dt += w
        b = byfam[g["role"]]
        b[0] += game_end(g)
        b[1] += w
        b[2] += 1
    print(f"(4) game time after the outcome was decided (p<0.05 to the end, loss/time-out games): {100 * dt / tot:.1f}% of all game time")
    for k, b in sorted(byfam.items()):
        print(f"    {k:18s} games {int(b[2]):4d} {100 * b[1] / b[0]:5.1f}%")
    if a.fit_out:
        m, mean, std = fit_logreg(*rows_of(games, vocab)[:2], C)
        model = {"vocab": vocab, "names": A.feature_names(vocab), "mean": mean.tolist(), "std": std.tolist(), "w": m.coef_[0].tolist(), "b": float(m.intercept_[0]),
                 "C": C, "n_games": len(games), "n_rows": int(sum(len(g["trace"]) for g in games)), "oof_logloss": best[0], "fitted_on": "league games (12 Nov snapshots)"}
        json.dump(model, open(a.fit_out, "w"))
        print("wrote", a.fit_out)


if __name__ == "__main__":
    main()
