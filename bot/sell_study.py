"""When do top players sell buildings, and does the imitation model's sell probability match? (read-only study)

    python -m bot.sell_study pros   [--out sell_pros.json]          # task 1: every sell in the pro data
    python -m bot.sell_study bot                                     # task 2: sells in the bot's own games (jsonl)
    python -m bot.sell_study model  [--files 60] [--ckpt PATH]       # task 3: P(sell) of the type head, teacher-forced

Task 3 mirrors imitate.eval_batches: whole games in order through the memory core, kept decisions only, the type
logits masked by the order mask as in imitate.losses, P(sell) = softmax(logits)[sell].
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S
from bot.imitate import OT, E, keep_rows, units_of, _vocab_json, held_out

DATA = r"C:\WarRoomBot\data\x_uvu"
CKPT = r"C:\WarRoomBot\models\uvu_a\pass_18.pt"
GAMES = r"C:\WarRoomBot\models\uvu_a\pass_18_g60_um.games.jsonl"
GROUPS = [("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 10 ** 6)]
SELL = OT["sell"]


def own_struct_counts(d) -> np.ndarray:
    """Own structures (relation 0, structure flag) among each decision's entity rows."""
    ent = d["ent"]
    own = (np.rint(ent[:, E("relation")].astype(np.float32)) == 0) & (ent[:, E("structure")].astype(np.float32) > 0.5)
    off = np.concatenate([[0], np.cumsum(d["ent_n"])]).astype(np.int64)
    c = np.concatenate([[0], np.cumsum(own)])
    return (c[off[1:]] - c[off[:-1]]).astype(np.int64)


def group_of(n: int) -> str:
    return next(name for name, lo, hi in GROUPS if lo <= n <= hi) if n >= 1 else "0"


def pros(args):
    names = [t[0] for t in _vocab_json("templates.json")]
    files = sorted(glob.glob(os.path.join(DATA, "*.npz")))
    rows, games = [], []
    for f in files:
        d = np.load(f)
        typ = d["type"].astype(np.int64)
        keep, _ = keep_rows(d, typ)
        n_own = own_struct_counts(d)
        off = np.concatenate([[0], np.cumsum(d["ent_n"])]).astype(np.int64)
        units = units_of(d)
        fr = d["frame"].astype(np.int64)
        games.append({"f": os.path.basename(f), "top": int(d["top"]), "won": int(d["won"]), "n": int(len(typ)),
                      "kept": int(keep.sum()), "last_frame": int(fr[-1]), "sells": int((typ == SELL).sum()),
                      "kept_sells": int(((typ == SELL) & keep).sum())})
        for i in np.nonzero(typ == SELL)[0]:
            u = units[i][units[i] >= 0]
            u = u[u < d["ent_n"][i]]
            tm = [int(np.rint(d["ent_tmpl"][off[i] + j])) for j in u]
            st = [bool(d["ent"][off[i] + j, E("structure")] > 0.5) for j in u]
            bt = [float(d["ent"][off[i] + j, E("built")]) for j in u]
            rows.append({"f": os.path.basename(f), "i": int(i), "frame": int(fr[i]), "min": float(fr[i]) / 1800.0,
                         "n_own": int(n_own[i]), "n_sold": len(u), "tmpl": [names[t] if 0 <= t < len(names) else str(t) for t in tm],
                         "built": bt, "all_struct": all(st), "keep": bool(keep[i]), "applied": int(d["applied"][i]) if "applied" in d.files else -1,
                         "top": int(d["top"]), "won": int(d["won"]), "frames_left": int(fr[-1] - fr[i]),
                         "game_last_min": float(fr[-1]) / 1800.0})
    json.dump({"rows": rows, "games": games}, open(args.out, "w"))
    report_pros(rows, games)


def report_pros(rows, games):
    def block(title, R, G):
        print(f"\n=== {title}: {len(G)} player-games, {len(R)} sell orders ===")
        if not R:
            return
        nb = sum(r["n_sold"] for r in R)
        print(f"sell orders {len(R)} ({len(R) / len(G):.3f} per player-game), buildings named {nb}; games with >=1 sell: {len({r['f'] for r in R})} ({len({r['f'] for r in R}) / len(G):.1%})")
        mins_tot = sum(g["last_frame"] for g in G) / 1800.0
        print(f"player-minutes {mins_tot:.0f} (mean game {mins_tot / len(G):.1f} min) -> {len(R) / mins_tot:.4f} sells per player-minute; kept decisions per player-game {np.mean([g['kept'] for g in G]):.0f}")
        print("own-structure count at the sale (before the sale):")
        c = Counter(group_of(r["n_own"]) for r in R)
        for name, _, _ in [("0", 0, 0)] + GROUPS:
            if c.get(name):
                print(f"   {name:>4}: {c[name]:4d}  {c[name] / len(R):6.1%}")
        ns = np.array([r["n_own"] for r in R])
        print(f"   own count: median {np.median(ns):.0f}, mean {ns.mean():.1f}, p10 {np.percentile(ns, 10):.0f}, p90 {np.percentile(ns, 90):.0f}")
        left = [r["n_own"] - r["n_sold"] for r in R]
        print(f"left with 0 buildings (n_own - n_sold <= 0): {sum(x <= 0 for x in left)} of {len(R)}  ({sum(x <= 0 for x in left) / len(R):.1%}); left with 1: {sum(x == 1 for x in left)}")
        mins = np.array([r["min"] for r in R])
        print("game minute: " + ", ".join(f"p{q} {np.percentile(mins, q):.1f}" for q in (10, 25, 50, 75, 90)))
        hist = np.histogram(mins, bins=[0, 3, 6, 9, 12, 15, 20, 30, 1000])[0]
        print("   by minute [0-3,3-6,6-9,9-12,12-15,15-20,20-30,30+]: " + str(hist.tolist()))
        fl = np.array([r["frames_left"] / 1800.0 for r in R])
        print(f"minutes between the sale and the player's last decision: median {np.median(fl):.1f}; sells in the last 1 min of the game: {(fl <= 1).sum()}, last 3 min: {(fl <= 3).sum()}")
        t = Counter(x for r in R for x in r["tmpl"])
        print("sold templates (buildings named): " + ", ".join(f"{k} {v}" for k, v in t.most_common(14)))
        unf = sum(b < 1 for r in R for b in r["built"])
        print(f"sold while still under construction: {unf}")
        w = Counter(r["won"] for r in R)
        wg = Counter(g["won"] for g in G)
        print(f"sells by winners {w[1]} / losers {w[0]}  (player-games: winners {wg[1]}, losers {wg[0]}) -> per player-game {w[1] / max(1, wg[1]):.3f} vs {w[0] / max(1, wg[0]):.3f}")
    G, R = games, rows
    block("ALL files, every sell order", R, G)
    block("ALL files, kept (took effect, training rows)", [r for r in R if r["keep"]], G)
    gt = [g for g in G if g["top"] == 1]
    ft = {g["f"] for g in gt}
    block("TOP players, every sell order", [r for r in R if r["f"] in ft], gt)
    block("TOP players, kept", [r for r in R if r["f"] in ft and r["keep"]], gt)
    # per-game distribution of the number of sells
    c = Counter(min(g["kept_sells"], 6) for g in gt)
    print("\nTOP player-games by kept sells (0..5, 6+): " + str([c.get(k, 0) for k in range(7)]))


def bot(args):
    G = [json.loads(l) for l in open(GAMES)]
    print("won values:", Counter(str(g.get("won")) for g in G))
    print(f"{len(G)} games with results in {os.path.basename(GAMES)}; keys: {sorted(G[0])}")
    for lvl in sorted({g.get("level") for g in G}):
        gl = [g for g in G if g.get("level") == lvl]
        won, lost = [g for g in gl if g["won"] is True], [g for g in gl if g["won"] is False]
        none = [g for g in gl if g["won"] is None]
        sells = lambda g: g.get("sent_by_type", {}).get("sell", 0)
        refs = lambda g: g.get("refused", {}).get("sell", 0)
        print(f"\n[{lvl}] games {len(gl)}: won {len(won)}, lost {len(lost)}, no result (timeout/draw) {len(none)}")
        for name, gg in (("all", gl), ("won", won), ("lost", lost), ("none", none)):
            if not gg:
                continue
            s = [sells(g) for g in gg]
            print(f"  {name:>4}: per game-minute {sum(s) / sum(g['frames'] / 1800 for g in gg):.4f}; sells sent {sum(s)} ({np.mean(s):.2f}/game, median {np.median(s):.0f}, max {max(s)}), games with >=1 sell {sum(x > 0 for x in s)}, "
                  f"refused sells {sum(refs(g) for g in gg)}; decisions/game {np.mean([g.get('decisions', 0) for g in gg]):.0f}; "
                  f"length min {np.mean([g['frames'] / 1800 for g in gg]):.1f}; buildings_lost/game {np.mean([g.get('buildings_lost') or 0 for g in gg]):.1f}")
    print("\nper-game sells vs built list (games with sells):")
    for g in G:
        s = g.get("sent_by_type", {}).get("sell", 0)
        if s:
            print(f"  game {g.get('game')} {g.get('level')} won={g['won']} sells={s} built={len(g.get('built', []))} buildings_built={g['stats'].get('buildings_built')} "
                  f"buildings_lost={g.get('buildings_lost')} len={g['frames'] / 1800:.1f}min")
    print("\nno per-sale detail (which building, own count, time) is stored in the jsonl: only the count of sell orders sent.")


def model(args):
    import torch
    from bot import imitate as I
    from bot.style import StyleBook
    dev = "cuda"
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    net = I.Net(**ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["state"])
    maps = list(ck["cfg"]["maps"])
    files = sorted(glob.glob(os.path.join(DATA, "*.npz")))
    top = []
    for f in files:
        z = np.load(f)
        top.append(int(z["top"]) == 1 and str(z["side"]) == "USA")
    files = [f for f, t in zip(files, top) if t]
    gid = lambda f: os.path.basename(f).split("_")[0]
    rng = np.random.default_rng(args.seed)
    held = [f for f in files if held_out(gid(f))]
    rest = [f for f in files if not held_out(gid(f))]
    # all held-out files the model never trained on, plus a random sample of the rest, up to --files
    pick = held[: args.files] + [rest[i] for i in rng.permutation(len(rest))[: max(0, args.files - len(held))]]
    pick = sorted(set(pick))
    is_held = np.array([held_out(gid(f)) for f in pick])
    print(f"{len(files)} top USA files; held-out {len(held)}; using {len(pick)} ({int(is_held.sum())} held-out)", flush=True)
    book = StyleBook(DATA) if args.style else None
    data = I.Data(DATA, dev, files=pick, split="val", maps=maps, players=[], style_book=book)
    # own-structure count and sell label per global row, in Data's order (files concatenated)
    cnt = np.concatenate([own_struct_counts(np.load(f)) for f in pick])
    fidx = data.t["fidx"].cpu().numpy()
    assert len(cnt) == data.n
    st = I.Streams(data.file_rows, args.streams, args.t, np.random.default_rng(0), z_drop=0.0)
    state, out_p, out_row = None, [], []
    with torch.no_grad():
        while True:
            idx, w, reset, zon, done = st.next()
            if done:
                break
            b = data.batch(idx.flatten().to(dev))
            b["z_on"] = zon.repeat_interleave(args.t).to(dev)
            state = I.reset_state(state, reset)
            with torch.autocast("cuda", torch.bfloat16):
                c, ents, m, xy = net.encode(b)
                c, state = net.remember(c, args.streams, args.t, state)
                k = torch.nonzero(w.flatten().to(dev)).squeeze(1)
                tl = net.type_head(c[k]).float().masked_fill(~b["omask"][k], -1e4)
            p = torch.softmax(tl, 1)
            out_p.append(torch.stack([p[:, SELL], b["omask"][k][:, SELL].float()], 1).cpu())
            out_row.append(idx.flatten()[k.cpu()])
    P = torch.cat(out_p).numpy()
    rows = torch.cat(out_row).numpy()
    typ = data.t["type"].cpu().numpy()[rows]
    n = cnt[rows]
    possible = P[:, 1] > 0
    isell = typ == SELL
    p = P[:, 0]
    print(f"\nkept decisions scored: {len(rows)} in {len(pick)} files (max GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)")
    print(f"pro sells among them: {int(isell.sum())}; decisions where sell is possible (order mask): {int(possible.sum())}")

    def table(title, sel):
        print(f"\n--- {title} (kept decisions {int(sel.sum())}) ---")
        print(f"{'own bldgs':>9} {'decisions':>9} {'sell possible':>13} {'pro sells':>9} {'pro rate':>9} {'mean P(sell)':>12} {'sum P':>8} {'P at pro sells':>14}")
        tot = [0, 0, 0, 0.0]
        for name, lo, hi in GROUPS + [("all", 0, 10 ** 6)]:
            g = sel & (n >= lo) & (n <= hi)
            if not g.any():
                continue
            ns, rate = int((isell & g).sum()), (isell & g).sum() / g.sum()
            at = f"{p[isell & g].mean():.4f}" if (isell & g).any() else "-"
            print(f"{name:>9} {int(g.sum()):9d} {int((possible & g).sum()):13d} {ns:9d} {rate:9.5f} {p[g].mean():12.5f} {p[g].sum():8.2f} {at:>14}")
    table("all scored files", np.ones(len(rows), bool))
    ih = is_held[fidx[rows]]
    if ih.any() and (~ih).any():
        table("held-out games only", ih)
        table("training games only", ~ih)
    # calibration over sell-possible decisions: P bucket vs actual
    print("\ncalibration, all scored decisions: P(sell) bucket -> decisions, pro sell rate, mean P")
    for lo, hi in ((0, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 0.05), (0.05, 1.01)):
        g = (p >= lo) & (p < hi)
        if g.any():
            print(f"  [{lo:g},{hi:g}): {int(g.sum()):6d}  actual {isell[g].mean():.5f}  mean P {p[g].mean():.5f}")
    json.dump({"p": p.tolist(), "n": n.tolist(), "sell": isell.tolist()}, open(args.out, "w"))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["pros", "bot", "model"])
    a.add_argument("--out", default=None)
    a.add_argument("--ckpt", default=CKPT)
    a.add_argument("--files", type=int, default=60)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--streams", type=int, default=8)
    a.add_argument("--t", type=int, default=16)
    a.add_argument("--style", action="store_true", help="show the model other games of the player (as in training); default: no style, as the bot plays")
    a = a.parse_args()
    a.out = a.out or os.path.join(os.environ.get("TEMP", "."), f"sell_{a.cmd}.json")
    {"pros": pros, "bot": bot, "model": model}[a.cmd](a)


if __name__ == "__main__":
    main()
