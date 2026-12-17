"""(5 Nov) The V7_REGRESSION fix A / A+B arms on Hard no-cheat + oil: v7_s3w_last.pt, the v7 gate's refusal_count settings
(host_gate.sh play: seed-offset 2700, temperature 0.8, 40 min, plan on), one commit's code on every host (v7_gate.build_tree / push_tree).
Each arm is its own tag (its own res.jsonl per host). Games are assigned to hosts BEFORE any is played (assign.json): a game's row
counts only from its assigned host, so no duplicate is settled after seeing outcomes.

  python tools/v7_fixab_gate.py push   --sha HEAD
  python tools/v7_fixab_gate.py start  --tag v7fixA --host hosta --games 0-23 --par 24
  python tools/v7_fixab_gate.py status
  python tools/v7_fixab_gate.py report [--json out.json]
"""
import argparse, json, math, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import adj_rows as ADJR, v7_gate as G

MODEL = r"C:\WarRoomBot\checkpoints\v7\v7_s3w_last.pt"
MODEL_MD5 = "ca10ce6003d41cfa85033d35f11abab4"
LEVEL = "hard_nocheat+oil"
ARMS = {"v7fixA": "--units-decode any",
        "v7fixAB05": "--units-decode any --move-bias 0.5",
        "v7fixAB10": "--units-decode any --move-bias 1.0",
        "v7fixAB139": "--units-decode any --move-bias 1.39"}
HOSTS = ("hosta", "hostb", "hostc", "hostd")
OUT = os.path.join(G.WRB, "gate", "v7fixab")
ASSIGN = os.path.join(OUT, "assign.json")
PROV = os.path.join(OUT, "provenance.json")


def load(path, default):
    return json.load(open(path)) if os.path.isfile(path) else default


def games_of(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def push(sha):
    if G.md5_local(MODEL) != MODEL_MD5:
        raise SystemExit(f"{MODEL} is not md5 {MODEL_MD5}")
    full, tar, base, want = G.build_tree(sha)
    tree_dir = G.push_tree(list(HOSTS), full, tar, want)
    libs = G.plan_libs()
    pv7, pv7_md5 = libs["plans_v7.npz"]
    prov = {"tree": full, "tree_dir": tree_dir, "model": MODEL, "model_md5": MODEL_MD5, "plans_v7_md5": pv7_md5, "level": LEVEL,
            "arms": ARMS}
    # the model and plans_v7 per tag, md5-checked (not v7_gate.push_tools: it rewrites the shared gate/tools, which other runs read;
    # these games run the tree's own tools/gate/host_gate.sh)
    for h in HOSTS:
        md = lambda p: G.ssh(h, f"md5sum {p} 2>/dev/null", check=False).split()[:1]
        for tag in ARMS:
            G.ssh(h, f"mkdir -p {G.HOME_GATE}/models {G.HOME_GATE}/{tag}/plans")
            for local, remote, m in ((MODEL, f"{G.HOME_GATE}/models/{tag}.pt", MODEL_MD5), (pv7, f"{G.HOME_GATE}/{tag}/plans/plans_v7.npz", pv7_md5)):
                if md(remote) != [m]:
                    subprocess.run(["scp", "-q", local, f"{G.USER}@{h}.example.org:{remote}"], stdin=subprocess.DEVNULL, check=True)
                    if md(remote) != [m]:
                        raise SystemExit(f"{h}: {remote} arrived different from {local}")
        G.log(f"{h}: model and plans_v7 for {len(ARMS)} tags")
    os.makedirs(OUT, exist_ok=True)
    json.dump(prov, open(PROV, "w"), indent=1)
    G.log(f"tree {full[:12]} at {tree_dir} on {', '.join(HOSTS)}; model and plans_v7 per tag")


def start(tag, host, spec, par):
    prov = load(PROV, None)
    if not prov:
        raise SystemExit("push first")
    games = games_of(spec)
    assign = load(ASSIGN, {})
    taken = {g for h, gs in assign.get(tag, {}).items() if h != host for g in gs}
    if taken & set(games):
        raise SystemExit(f"{tag}: games {sorted(taken & set(games))} are assigned to another host")
    assign.setdefault(tag, {}).setdefault(host, [])
    assign[tag][host] = sorted(set(assign[tag][host]) | set(games))
    json.dump(assign, open(ASSIGN, "w"), indent=1)
    td = prov["tree_dir"]
    n = max(games) + 1
    cmd = (f"GATE_TREE={td} setsid nohup nice -n 19 bash {td}/tools/gate/host_gate.sh play {tag} {LEVEL} {G.HOME_GATE}/models/{tag}.pt "
           f"{n} {par} {','.join(map(str, games))} {ARMS[tag]} > {G.HOME_GATE}/{tag}_{host}_{G.level_dir(LEVEL)}.out 2>&1 < /dev/null & echo started")
    print(G.ssh(host, cmd).strip(), tag, host, len(games), "games, par", par)


def rows_of(tag, host):
    out = G.ssh(host, f"cat {G.HOME_GATE}/{tag}/{G.level_dir(LEVEL)}/res.jsonl 2>/dev/null", check=False)
    return [json.loads(x) for x in out.splitlines() if x.strip().startswith("{")]


def collect():
    """{tag: {game: row}} from each game's assigned host; a failed row (never played) is replaced by a later valid one; a game whose
    rows all failed is reported, not scored."""
    assign = load(ASSIGN, {})
    res, bad = {}, {}
    for tag, by_host in assign.items():
        res[tag], bad[tag] = {}, []
        for host, games in by_host.items():
            rows = rows_of(tag, host)
            for g in games:
                mine = [r for r in rows if r.get("game") == g]
                ok = [r for r in mine if not G.row_failed(r)]
                if ok:
                    res[tag][g] = ok[0]
                elif mine:
                    bad[tag].append(g)
    return res, bad


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def summarise(rows):
    rows = list(rows)
    n = len(rows)
    w = sum(1 for r in rows if r.get("won"))
    l = sum(1 for r in rows if ADJR.is_decided_loss(r))      # the engine's defeat or an adjudicated "decided" loss (no stats: the game was killed)
    sent, units = {}, {}
    mins = sum(r["length_s"] for r in rows) / 60
    for r in rows:
        for k, v in (r.get("sent_by_type") or {}).items():
            sent[k] = sent.get(k, 0) + v
        for k, v in (r.get("sent_units_by_type") or {}).items():
            units[k] = units.get(k, 0) + v
    tot = sum(sent.values()) or 1
    upo = lambda t: units.get(t, 0) / sent[t] if sent.get(t) and t in units else float("nan")
    return {"n": n, "W": w, "L": l, "T": n - w - l, "win_ci": wilson(w, n), "loss_ci": wilson(l, n), "to_ci": wilson(n - w - l, n),
            "orders_per_min": tot / mins if mins else 0, "move_share": sent.get("move", 0) / tot,
            "move_per_min": sent.get("move", 0) / mins if mins else 0, "attack_object_per_min": sent.get("attack_object", 0) / mins if mins else 0,
            "units_per_move": upo("move"), "units_per_attack": upo("attack_object"), "units_per_enter": upo("enter"),
            "loss_len_median": sorted(r["length_s"] for r in rows if ADJR.is_decided_loss(r))[l // 2] if l else None}


def status():
    res, bad = collect()
    assign = load(ASSIGN, {})
    for tag in ARMS:
        n = sum(len(v) for v in assign.get(tag, {}).values())
        print(f"{tag}: {len(res.get(tag, {}))} of {n} assigned games have a valid row; never played {bad.get(tag, [])}")
    for h in HOSTS:
        out = G.ssh(h, "ps -u user -o args --no-headers | grep -c '[b]ot.refusal_count' ; ps -u user -o args --no-headers | grep -c '[W]arRoomTrainer'", check=False).split()
        print(f"  {h}: refusal_count processes {out[0] if out else '?'}, game processes {out[1] if len(out) > 1 else '?'}")


def report(path=None):
    res, bad = collect()
    out = {}
    for tag in ARMS:
        if res.get(tag):
            s = summarise(res[tag].values())
            out[tag] = s
            print(f"{tag:12s} n {s['n']:2d}  W/L/T {s['W']}/{s['L']}/{s['T']}  win {s['W'] / s['n']:.0%} [{s['win_ci'][0]:.0%}, {s['win_ci'][1]:.0%}]  "
                  f"move {s['move_share']:.0%} ({s['move_per_min']:.1f}/min)  attack {s['attack_object_per_min']:.2f}/min  orders {s['orders_per_min']:.1f}/min  "
                  f"units/move {s['units_per_move']:.2f}  units/attack {s['units_per_attack']:.2f}  never played {bad.get(tag, [])}")
    if path:
        json.dump({"arms": out, "never_played": bad}, open(path, "w"), indent=1)
    return out


def mcnemar_exact(b, c):
    """two-sided exact McNemar p from the discordant pair counts b, c."""
    n = b + c
    if not n:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(baseline_path):
    """each arm against the v7 baseline rows of the same seeds (game ids): wins, and losses (defeated), paired by game."""
    base = {}
    for ln in open(baseline_path, encoding="utf-8"):
        if ln.strip().startswith("{"):
            r = json.loads(ln)
            if not G.row_failed(r):
                base.setdefault(r["game"], r)
    s = summarise(base.values())
    print(f"baseline     n {s['n']:2d}  W/L/T {s['W']}/{s['L']}/{s['T']}  win {s['W'] / s['n']:.0%} [{s['win_ci'][0]:.0%}, {s['win_ci'][1]:.0%}]  "
          f"move {s['move_share']:.0%}  attack {s['attack_object_per_min']:.2f}/min  orders {s['orders_per_min']:.1f}/min")
    res, _ = collect()
    out = {"baseline": s}
    for tag in ARMS:
        rows = res.get(tag, {})
        both = sorted(set(rows) & set(base))
        win = lambda r: bool(r.get("won"))
        loss = ADJR.is_decided_loss
        pw = mcnemar_exact(sum(win(rows[g]) and not win(base[g]) for g in both), sum(win(base[g]) and not win(rows[g]) for g in both))
        pl = mcnemar_exact(sum(loss(rows[g]) and not loss(base[g]) for g in both), sum(loss(base[g]) and not loss(rows[g]) for g in both))
        bw, aw = sum(win(base[g]) for g in both), sum(win(rows[g]) for g in both)
        print(f"{tag:12s} paired on {len(both)} seeds: wins {aw} v baseline {bw} (McNemar p {pw:.3g}); losses p {pl:.3g}")
        out[tag] = {"paired": len(both), "wins": aw, "base_wins": bw, "p_win": pw, "p_loss": pl}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "start", "status", "report", "compare"])
    ap.add_argument("--baseline", default=os.path.join(OUT, "baseline_v7_hard_hosta.jsonl"))
    ap.add_argument("--sha", default="HEAD")
    ap.add_argument("--tag", choices=list(ARMS))
    ap.add_argument("--host", choices=list(HOSTS))
    ap.add_argument("--games", default="")
    ap.add_argument("--par", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if a.cmd == "push":
        push(a.sha)
    elif a.cmd == "start":
        start(a.tag, a.host, a.games, a.par)
    elif a.cmd == "status":
        status()
    elif a.cmd == "compare":
        compare(a.baseline)
    else:
        report(a.json)
