"""Repetition audit (5 Nov follow-up): which orders the bot repeats more than the pros, per order type and per production source.
On the raw extraction rows (npz, the pros' held-out files and the bot's re-simulated games), per player-game in frame order:
  same-type repeat     the order's type equals the previous order's type
  identical repeat     same type, same unit set (entity ids), same target entity, same template / upgrade / power, same point within
                       the click grid (imitate.REPEAT_DIST), at any time distance (repeat_rows' key without its 1 s window)
  source               the key that names what is repeated: queue_unit / construct by template, queue_upgrade by upgrade,
                       power / power_at_* by power id, other types by type alone
Pros are counted twice: every row (raw) and the training view (keep_rows minus repeat_rows, what the model learned from). The bot's
rows are what it sent (every order; COLLAPSE_REPEATS is a label rule, play sends all).
Outputs: P(next = t | previous = t) with Wilson 95% intervals, run-length distributions (runs of identical consecutive orders and of
same-type orders), and the ranking by excess repeats per 10 game-minutes = (r_bot - r_pro) x (bot orders of that source after one
of the same source, per 10 min).
With --model PRO_NONE.npz PRO_BLANK.npz OWN_NONE.npz OWN_BLANK.npz (heads_eval outputs): the model's P(t | prev t) with the
previous-order input real v blanked, on pro states and own states.
usage: python repeat_stats.py --pro LIST_OR_DIR --bot DIR [--model P0 P1 B0 B1] [--out OUT.json]"""
import os, sys, json, glob, argparse, math, collections
os.environ.setdefault("WARROOM_LOAD_PROCS", "0")
sys.path.insert(0, os.environ.get("WARROOM_TREE", r"C:\Users\you\WarRoom_v7_retrain"))
import numpy as np
from bot import obs_spec as S
from bot import imitate as I

names = [r[0] for r in json.load(open(os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")))]
upg = json.load(open(os.path.join(os.path.dirname(os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")), "upgrades.json")))
upg = [u if isinstance(u, str) else u[0] for u in (upg["upgrades"] if isinstance(upg, dict) else upg)]
pw = json.load(open(os.path.join(os.path.dirname(os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")), "powers.json")))
pw = [p if isinstance(p, str) else p[0] for p in (pw["powers"] if isinstance(pw, dict) else pw)]
O = S.ORDERS
POWER_T = {O.index(x) for x in ("power", "power_at_object", "power_at_location", "weapon", "weapon_at_object", "weapon_at_location")}
TMPL_T = {O.index("queue_unit"), O.index("construct"), O.index("cancel_unit")}
UPG_T = {O.index("queue_upgrade"), O.index("cancel_upgrade")}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def strip(n):
    for pre in ("AirF_", "Lazr_", "SupW_"):
        if n.startswith(pre):
            return n[len(pre):]
    return n


def rows_of(f, view):
    """(type, source, identical-key, frame) per kept row of one file, in frame order."""
    d = np.load(f)
    typ = d["type"].astype(int)
    keep = np.ones(len(typ), bool)
    if view == "train":
        keep = I.keep_rows(d, typ)[0]
        keep = keep & ~I.repeat_rows(d, typ, keep)
    keep &= typ > 0                     # noop is the wait, not an order
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    ids, U, fr, tg, tm = d["ids"], I.units_of(d), d["frame"], d["target"], d["tmpl"]
    xs, ys = d["x"], d["y"]
    pw_ = d["power"] if "power" in d.files else np.full(len(typ), -1)
    W, H = I.REPEAT_WORLD
    out = []
    for r in np.nonzero(keep)[0]:
        t = typ[r]
        if t in TMPL_T and 0 <= tm[r] < len(names):
            src = f"{O[t]}:{strip(names[tm[r]])}"
        elif t in UPG_T and 0 <= tm[r] < len(upg):
            src = f"{O[t]}:{upg[tm[r]]}"
        elif t in POWER_T and 0 <= pw_[r] < len(pw):
            src = f"{O[t]}:{pw[pw_[r]]}"
        else:
            src = O[t]
        u = frozenset(int(ids[off[r] + x]) for x in U[r] if 0 <= x < d["ent_n"][r])
        k = int(tg[r])
        tid = int(ids[off[r] + k]) if 0 <= k < d["ent_n"][r] else -1
        gx = round(float(xs[r]) * W / I.REPEAT_DIST) if xs[r] > -0.5 else None
        gy = round(float(ys[r]) * H / I.REPEAT_DIST) if xs[r] > -0.5 else None
        out.append((O[t], src, (src, u, tid, gx, gy), int(fr[r])))
    return out


def collect(files, view):
    games = []
    for f in files:
        try:
            games.append(rows_of(f, view))
        except Exception as e:      # a file without a field keep_rows needs: counted, not silently used
            print("skip", os.path.basename(f), repr(e)[:120])
    return games


def stats(games):
    mins = sum((g[-1][3] - g[0][3]) / 3600 for g in games if len(g) > 1)
    same_t, prev_t = collections.Counter(), collections.Counter()
    same_s, prev_s = collections.Counter(), collections.Counter()
    ident, n_t = collections.Counter(), collections.Counter()
    runs_id, runs_t = collections.Counter(), collections.Counter()
    for g in games:
        for i, (t, s, key, fr) in enumerate(g):
            n_t[t] += 1
            if i:
                pt, ps, pk, _ = g[i - 1]
                prev_t[pt] += 1; prev_s[ps] += 1
                same_t[pt] += t == pt; same_s[ps] += s == ps
                ident[pt] += key == pk
        # runs
        for which, cnt in ((2, runs_id), (0, runs_t)):
            i = 0
            while i < len(g):
                j = i
                while j + 1 < len(g) and g[j + 1][which] == g[i][which]:
                    j += 1
                cnt[(g[i][0], j - i + 1)] += 1
                i = j + 1
    return dict(mins=mins, n_t=n_t, same_t=same_t, prev_t=prev_t, same_s=same_s, prev_s=prev_s, ident=ident, runs_id=runs_id, runs_t=runs_t,
                n=sum(n_t.values()), games=len(games))


def run_summary(runs, t):
    L = [(l, c) for (tt, l), c in runs.items() if tt == t]
    tot = sum(c for _, c in L)
    if not tot:
        return "-"
    ge = lambda k: sum(c for l, c in L if l >= k) / tot
    mean = sum(l * c for l, c in L) / tot
    mx = max(l for l, _ in L)
    return f"mean {mean:.2f}, >=3 {ge(3):.3f}, >=5 {ge(5):.3f}, max {mx}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro"); ap.add_argument("--bot"); ap.add_argument("--model", nargs=4); ap.add_argument("--out")
    ap.add_argument("--min-n", type=int, default=30)
    a = ap.parse_args()
    pf = [l.strip() for l in open(a.pro)] if a.pro.endswith(".txt") else sorted(glob.glob(os.path.join(a.pro, "*.npz")))
    bf = sorted(glob.glob(os.path.join(a.bot, "*.npz")))
    P = {"raw": stats(collect(pf, "raw")), "train": stats(collect(pf, "train"))}
    B = stats(collect(bf, "raw"))
    print(f"pros: {P['raw']['games']} player-games, {P['raw']['mins']:.0f} min, {P['raw']['n']} raw orders ({P['train']['n']} training view); "
          f"bot: {B['games']} games, {B['mins']:.0f} min, {B['n']} orders")
    # (1) + (3) by order type
    rows = []
    for t in sorted(set(B["prev_t"]) | set(P["train"]["prev_t"])):
        kb, nb = B["same_t"][t], B["prev_t"][t]
        kp, np_ = P["train"]["same_t"][t], P["train"]["prev_t"][t]
        kr, nr = P["raw"]["same_t"][t], P["raw"]["prev_t"][t]
        rb, rp, rr = wilson(kb, nb), wilson(kp, np_), wilson(kr, nr)
        ib = wilson(B["ident"][t], nb); ip = wilson(P["train"]["ident"][t], np_)
        exc = (rb[0] - rp[0]) * nb / B["mins"] * 10 if nb and np_ else float("nan")
        rows.append(dict(t=t, nb=nb, np=np_, rb=rb, rp=rp, rr=rr, ib=ib, ip=ip, excess10=exc, bot_per10=B["n_t"][t] / B["mins"] * 10,
                         pro_per10=P["train"]["n_t"][t] / P["train"]["mins"] * 10))
    rows.sort(key=lambda r: -(r["excess10"] if r["excess10"] == r["excess10"] else -1e9))
    print("\n(1)+(3) same-type repeats by order type, ranked by excess repeats per 10 min ((r_bot - r_pro) x bot orders after that type /10 min)")
    print("| rank | type | bot P(next same type) [95%] (n) | pros, training view [95%] (n) | pros raw | identical-order repeat bot / pros | bot / pro orders per 10 min | excess repeats per 10 min |")
    print("|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows):
        if r["nb"] < a.min_n and r["np"] < a.min_n:
            continue
        f = lambda w: f"{w[0]:.3f} [{w[1]:.3f}, {w[2]:.3f}]" if w[0] == w[0] else "-"
        print(f"| {i + 1} | {r['t']} | {f(r['rb'])} ({r['nb']}) | {f(r['rp'])} ({r['np']}) | {r['rr'][0]:.3f} | {r['ib'][0]:.3f} / {r['ip'][0]:.3f} | "
              f"{r['bot_per10']:.1f} / {r['pro_per10']:.1f} | {r['excess10']:+.2f} |")
    # by source
    srows = []
    for s in set(B["prev_s"]):
        nb, np_ = B["prev_s"][s], P["train"]["prev_s"][s]
        if nb < a.min_n:
            continue
        rb, rp = wilson(B["same_s"][s], nb), wilson(P["train"]["same_s"][s], np_)
        exc = (rb[0] - rp[0]) * nb / B["mins"] * 10 if np_ else float("nan")
        srows.append((exc, s, rb, nb, rp, np_))
    srows.sort(key=lambda x: -(x[0] if x[0] == x[0] else -1e9))
    print("\n(3) by production building / source (queue_unit and construct by template, upgrades, powers by power), bot n >= min-n")
    print("| rank | source | bot P(next same source) [95%] (n) | pros training view [95%] (n) | excess repeats per 10 min |")
    print("|---|---|---|---|---|")
    for i, (exc, s, rb, nb, rp, np_) in enumerate(srows[:25]):
        f = lambda w: f"{w[0]:.3f} [{w[1]:.3f}, {w[2]:.3f}]" if w[0] == w[0] else "-"
        print(f"| {i + 1} | {s} | {f(rb)} ({nb}) | {f(rp)} ({np_}) | {exc:+.2f} |")
    # (2) run lengths
    print("\n(2) run lengths of identical consecutive orders / of same-type orders (per run: mean length, share of runs >= 3 and >= 5, max)")
    print("| type | bot identical | pros identical (training view) | pros identical (raw) | bot same-type | pros same-type (training view) |")
    print("|---|---|---|---|---|---|")
    for r in rows[:15]:
        t = r["t"]
        print(f"| {t} | {run_summary(B['runs_id'], t)} | {run_summary(P['train']['runs_id'], t)} | {run_summary(P['raw']['runs_id'], t)} | "
              f"{run_summary(B['runs_t'], t)} | {run_summary(P['train']['runs_t'], t)} |")
    if a.model:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from report import load
        p0, p1, b0, b1 = [load(x) for x in a.model]
        print("\n(1) the model's P(t | previous t) with the previous-order input real / blanked (type and gap), pro states and own states")
        print("| type | pros label | model pro real | model pro blanked | bot sent | model own real | model own blanked |")
        print("|---|---|---|---|---|---|---|")
        Om = p0["O"]
        for r in rows:
            if r["t"] not in Om:
                continue
            k = Om.index(r["t"])
            sp, sb = p0["prev"] == k, b0["prev"] == k
            if sb.sum() < a.min_n:
                continue
            print(f"| {r['t']} | {np.mean(p0['type'][sp] == k):.3f} ({sp.sum()}) | {p0['p'][sp, k].mean():.3f} | {p1['p'][sp, k].mean():.3f} | "
                  f"{np.mean(b0['type'][sb] == k):.3f} ({sb.sum()}) | {b0['p'][sb, k].mean():.3f} | {b1['p'][sb, k].mean():.3f} |")
    if a.out:
        json.dump(dict(types=[{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows],
                       sources=[dict(src=s, excess10=e, bot=list(rb), nb=nb, pro=list(rp), np=np_) for e, s, rb, nb, rp, np_ in srows]),
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
