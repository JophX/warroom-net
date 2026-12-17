"""Move-bias sweep (5 Nov): what the play-time move-logit bias does to the type mix, offline and in the games already played.

  python bias_sweep.py --pro PRO.npz --own OWN.npz --games DIR [--biases 0 0.35 0.7 1.0 1.2 1.39 1.8] [--temp 0.8]

Offline: the stored T-1 type probabilities (heads_eval, pro held-out states and the bot's own states) re-weighted to each play
setting exactly (report.play: the move logit lowered by b, then T). Pro states are the pros' own trajectories; own states are
the a6 games, which were played at b 1.39, so the own-state numbers are open-loop (the states do not change with b).
Games: the refusal_count rows (res.jsonl, sent_by_type) of the arms already played at each b on Hard (docs/V7_REGRESSION.md),
copied as DIR/<arm>__<host>.jsonl. Closed-loop, but no per-order sequence, so no repeat rates from them.
"""
import argparse, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from report import load, play  # noqa: E402

FOCUS = ["move", "guard_position", "attack_object", "power_at_object", "attack_move"]
ARMS = {"v7fixA": 0.0, "v7fixAB05": 0.5, "v7fixAB10": 1.0, "r2s_mb12": 1.2, "v7fixAB139": 1.39, "r2s_mb18": 1.8,
        "r2s_guard": "1.39+guard"}


def offline(d, b, T):
    O, t, pv = d["O"], d["type"].astype(int), d["prev"].astype(int)
    q = play(d["p"], O, b, T)
    lab = np.bincount(t, minlength=len(O)) / len(t)
    mod = q.mean(0)
    out = {"tv": 0.5 * float(np.abs(mod - lab).sum()), "nll": float(-np.log(np.clip(q[np.arange(len(t)), t], 1e-12, None)).mean())}
    for k in FOCUS:
        i = O.index(k); s = pv == i
        out[k] = {"share": float(mod[i]), "label": float(lab[i]), "r": float(q[s, i].mean()) if s.any() else float("nan"),
                  "r_lab": float((t[s] == i).mean()) if s.any() else float("nan"), "n_prev": int(s.sum())}
    return out


def pace(d):
    """decisions per player-minute: rows / (last decision frame / 3600), summed over player-games."""
    fid = d["fid"].astype(int); n = np.bincount(fid); fr = np.zeros(n.size)
    np.maximum.at(fr, fid, d["frame"].astype(float))
    k = n > 0
    return float(n[k].sum() / (fr[k].sum() / 3600.0))


def games(dirn):
    out = {}
    for f in sorted(glob.glob(os.path.join(dirn, "*.jsonl"))):
        arm = os.path.basename(f).split("__")[0]
        seen = out.setdefault(arm, {})
        for line in open(f):
            r = json.loads(line)
            if r.get("length_s", 0) >= 60 and r.get("sent", 0) > 0:
                seen[int(r["game"])] = r
    return out


def pro_mix(listfile):
    """the pros' order-type distribution over every sent order (raw) and the training view, noop excluded (repeat_stats.rows_of)."""
    import repeat_stats as R
    pf = [l.strip() for l in open(listfile) if l.strip()]
    out = {}
    for view in ("raw", "train"):
        c = {}
        for g in R.collect(pf, view):
            for r in g:
                k = r[0]
                c[k] = c.get(k, 0) + 1
        n = sum(c.values()); out[view] = {k: v / n for k, v in c.items()}
    return out


def tv(a, b):
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def gsum(rows, mix=None):
    mins = sum(r["length_s"] for r in rows) / 60.0
    sent = sum(r["sent"] for r in rows)
    tot = {}
    for r in rows:
        for k, v in r["sent_by_type"].items():
            tot[k] = tot.get(k, 0) + v
    o = {"n": len(rows), "W": sum(bool(r["won"]) for r in rows), "dec_min": sum(r["decisions"] for r in rows) / mins,
         "sent_min": sent / mins}
    for k in FOCUS:
        o[k] = {"share": tot.get(k, 0) / sent, "per_min": tot.get(k, 0) / mins}
    if mix:
        n = sum(v for k, v in tot.items() if k != "noop"); sh = {k: v / n for k, v in tot.items() if k != "noop"}
        o["tv_raw"], o["tv_train"] = tv(sh, mix["raw"]), tv(sh, mix["train"])
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro", required=True); ap.add_argument("--own", required=True); ap.add_argument("--games"); ap.add_argument("--pro-list")
    ap.add_argument("--biases", type=float, nargs="+", default=[0, 0.35, 0.7, 1.0, 1.2, 1.39, 1.8])
    ap.add_argument("--temp", type=float, default=0.8); ap.add_argument("--out")
    a = ap.parse_args()
    P, W = load(a.pro), load(a.own)
    res = {"pro_pace": pace(P), "own_sent": {}, "pro": {}, "own": {}, "games": {}}
    O = W["O"]; t = W["type"].astype(int); pv = W["prev"].astype(int)
    for k in FOCUS:
        i = O.index(k); s = pv == i
        res["own_sent"][k] = {"share": float((t == i).mean()), "r": float((t[s] == i).mean())}
    print(f"pros: {res['pro_pace']:.1f} decisions per player-minute (training view, {len(P['type'])} rows)\n")
    for b in a.biases:
        res["pro"][b] = offline(P, b, a.temp); res["own"][b] = offline(W, b, a.temp)
    hdr = "| b | " + " | ".join(f"{k} share / r" for k in FOCUS) + " | TV v pro labels | NLL |"
    for name, S in (("pro states (labels in the first row)", res["pro"]), ("own states, open-loop", res["own"])):
        print(f"### {name}, T {a.temp}\n\n{hdr}\n|" + "---|" * (len(FOCUS) + 3))
        if S is res["pro"]:
            x = S[a.biases[0]]
            print("| pros label | " + " | ".join(f"{x[k]['label']:.3f} / {x[k]['r_lab']:.3f}" for k in FOCUS) + " | 0 | |")
        else:
            print("| bot sent (b 1.39) | " + " | ".join(f"{res['own_sent'][k]['share']:.3f} / {res['own_sent'][k]['r']:.3f}" for k in FOCUS) + " | | |")
        for b in a.biases:
            x = S[b]
            print(f"| {b} | " + " | ".join(f"{x[k]['share']:.3f} / {x[k]['r']:.3f}" for k in FOCUS) + f" | {x['tv']:.3f} | {x['nll']:.3f} |")
        print()
    if a.games:
        G = games(a.games)
        mix = pro_mix(a.pro_list) if a.pro_list else None
        if mix:
            res["pro_mix"] = mix
            print("pros, share of sent orders (raw / training view): " + ", ".join(f"{k} {mix['raw'].get(k, 0):.3f} / {mix['train'].get(k, 0):.3f}" for k in FOCUS) + "\n")
        common = sorted(set.intersection(*[set(v) for k, v in G.items() if k in ("v7fixAB05", "v7fixAB10", "v7fixA", "v7fixAB139")]))
        print(f"### games on Hard (refusal_count rows); round-1 arms also on their {len(common)} common seeds\n")
        print("| arm | b | n | W | decisions/min | orders/min | " + " | ".join(f"{k} share, /min" for k in FOCUS) + " | TV v pros raw / train |\n|" + "---|" * (7 + len(FOCUS)))
        for arm, b in ARMS.items():
            if arm not in G:
                continue
            for lab, rows in (("all", list(G[arm].values())), ("common", [G[arm][s] for s in common if s in G[arm]])):
                if lab == "common" and (arm.startswith("r2s") or not rows):
                    continue
                g = gsum(rows, mix); res["games"][f"{arm}:{lab}"] = g
                print(f"| {arm} ({lab}) | {b} | {g['n']} | {g['W']} | {g['dec_min']:.1f} | {g['sent_min']:.1f} | "
                      + " | ".join(f"{g[k]['share']:.3f}, {g[k]['per_min']:.2f}" for k in FOCUS)
                      + (f" | {g['tv_raw']:.3f} / {g['tv_train']:.3f} |" if mix else " | |"))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
