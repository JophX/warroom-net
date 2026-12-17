"""Q3: the regressed game metrics (enter, rally_n, carrier_peak, committed) with game length and outcome selection taken out.
1. issue_check's cached facts/extras (C:\\WarRoomBot\\gate\\issue_facts\\<tag>): per tag, all played-out games and wins only: the
   per-game medians issue_check reports, the same per 10 game-minutes, game length, and win share of the sample.
2. Fixed windows from the extracted npz (bot DIRs and the pro held-out files): order counts in the first 5 / 10 / 15 minutes of
   every game that lasted that long, so a longer game cannot add orders.
usage: python game_metrics.py [TAG ...] [--npz NAME=DIR_OR_LIST ...]"""
import os, sys, json, glob
import numpy as np
CACHE = os.environ.get("ISSUE_CACHE", r"C:\WarRoomBot\gate\issue_facts")
REF = os.environ.get("ISSUE_REF", r"C:\WarRoomBot\gate\issue_ref")
ORD = None


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load(tag):
    if tag == "pro":
        return jl(os.path.join(REF, "pro_facts.jsonl")), jl(os.path.join(REF, "pro_extras.jsonl"))
    F, X = [], []
    for f in sorted(glob.glob(os.path.join(CACHE, tag, "*.facts.jsonl"))):
        F += jl(f); X += jl(f.replace(".facts.", ".extras."))
    return F, X


def med(a):
    a = [x for x in a if x is not None]
    return float(np.median(a)) if a else float("nan")


def boot(a, n=4000):
    a = np.asarray([x for x in a if x is not None], float)
    if len(a) < 3:
        return (float("nan"), float("nan"))
    r = np.random.default_rng(0)
    m = np.median(a[r.integers(0, len(a), (n, len(a)))], 1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def carrier_peaks(Z):
    """per file: w (minutes) -> peak over rows before w of the units inside own Humvees/Chinooks in view (pro_push_stats' measure)"""
    from bot.imitate import E
    names = [r[0] for r in json.load(open(os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")))]
    car = np.array([n.endswith(("AmericaVehicleHumvee", "AmericaVehicleChinook")) for n in names])
    out = []
    for z in Z:
        n = z["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
        ent, et = z["ent"], z["ent_tmpl"].astype(int)
        m = car[et] & (np.rint(ent[:, E("relation")].astype(np.float32)) == 0)
        c = np.where(m, ent[:, E("contained")].astype(np.float32), 0)
        per = np.array([c[off[i]:off[i + 1]].sum() for i in range(len(n))])
        fr = z["frame"]
        out.append(lambda w, per=per, fr=fr: float(per[fr < w * 3600].max()) if (fr < w * 3600).any() else 0.0)
    return out


def table(tags):
    print("| sample | games | win share | length min (median) | enter /game | enter /10 min | rally /game | rally /10 min | carrier peak | committed | units per enter |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        F, X = load(tag)
        xg = {x["gid"]: x for x in X}
        for lab, sel in (("all", F), ("wins", [f for f in F if f.get("won")]), ("losses+T", [f for f in F if tag != "pro" and not f.get("won")])):
            if not sel:
                continue
            ex = [xg.get(f.get("gid")) for f in sel]
            dur = [f["dur"] / 60 for f in sel]
            ent = [f["n_enter"] for f in sel]
            ral = [x["orders"].get("rally_point", 0) if x else None for x in ex]
            upe = [x["units_per_order"].get("enter") for x in ex if x and x["units_per_order"].get("enter")]
            com = [f["pushes"][0]["grp"] / max(f["pushes"][0]["army"], 1) for f in sel if f.get("pushes")]
            ci = boot(com)
            print(f"| {tag} {lab} | {len(sel)} | {np.mean([bool(f.get('won')) for f in sel]) if tag != 'pro' else float('nan'):.2f} | {med(dur):.1f} | "
                  f"{med(ent):.0f} | {med([e / d * 10 for e, d in zip(ent, dur)]):.1f} | {med(ral):.0f} | "
                  f"{med([r / d * 10 for r, d in zip(ral, dur) if r is not None]):.1f} | {med([f['max_cont'] for f in sel]):.0f} | {med(com):.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | "
                  f"{(sum(u[0] for u in upe) / sum(u[1] for u in upe)) if upe else float('nan'):.2f} |")


sys.path.insert(0, os.environ.get("WARROOM_TREE", r"C:\Users\you\WarRoom_v7_retrain"))


def windows(specs):
    from bot import obs_spec as S
    T = {n: S.ORDERS.index(n) for n in ("enter", "rally_point", "move", "attack_object", "guard_position", "queue_unit", "evacuate")}
    print("| sample | window | games lasting it | enter | rally_point | evacuate | guard_position | attack_object | queue_unit | all orders | carrier peak (in view) |  (median per game)")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for spec in specs:
        name, src = spec.split("=", 1)
        files = [l.strip() for l in open(src)] if src.endswith(".txt") else sorted(glob.glob(os.path.join(src, "*.npz")))
        Z = [np.load(f) for f in files]
        cpk = carrier_peaks(Z)
        for w in (5, 10, 15):
            got = [z for z in Z if z["frame"].max() >= w * 3600]
            if not got:
                continue
            cp = med([pk(w) for z, pk in zip(Z, cpk) if z["frame"].max() >= w * 3600])
            c = lambda k: med([int(np.sum((z["type"] == T[k]) & (z["frame"] < w * 3600))) for z in got])
            allo = med([int(np.sum((z["type"] > 0) & (z["frame"] < w * 3600))) for z in got])
            print(f"| {name} | 0-{w} min | {len(got)} | {c('enter'):.0f} | {c('rally_point'):.0f} | {c('evacuate'):.0f} | {c('guard_position'):.0f} | "
                  f"{c('attack_object'):.0f} | {c('queue_unit'):.0f} | {allo:.0f} | {cp:.0f} |")


if __name__ == "__main__":
    args = sys.argv[1:]
    npz = [args[i + 1] for i, x in enumerate(args) if x == "--npz"]
    tags = [x for i, x in enumerate(args) if x != "--npz" and (i == 0 or args[i - 1] != "--npz")]
    if tags:
        table(tags)
    if npz:
        windows(npz)
