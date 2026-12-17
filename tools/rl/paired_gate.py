"""A paired same-seed gate: two gate runs on the same seeds (v7_gate, same level, flags and --seed-offset), one model each, compared game
by game. Games are deterministic per seed for a given model, so the pairing is exact: the test is McNemar's (exact binomial on the
discordant pairs) on win v not-win (a loss and a time-out are both not a win, the rule).

    python tools/rl/paired_gate.py --base rb_v7ab139_hard_a10 --cand rb_rlz1_s600_hard_a10 [--level-dir hard_nocheat_oil] [--out FILE]
    python tools/rl/paired_gate.py --base-file base.jsonl --cand-file cand.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

HOSTS = ("hostc", "hostd", "hosta", "hostb")
HOME_GATE = "/scratch/user/gate"


def fetch(tag: str, level_dir: str) -> list:
    rows = []
    for h in HOSTS:
        cmd = ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", f"user@{h}.example.org",
               f"cat {HOME_GATE}/{tag}/{level_dir}/res.jsonl 2>/dev/null"]
        out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120).stdout
        rows += [json.loads(ln) for ln in out.splitlines() if ln.strip()]
    return rows


def by_game(rows: list) -> dict:
    """game -> its row (a failed row is replaced by a later row of the same game, as v7_gate reads res.jsonl)."""
    out = {}
    for r in rows:
        g = int(r["game"])
        if g not in out or out[g].get("error") or not r.get("error"):
            out[g] = r
    return {g: r for g, r in out.items() if not r.get("error")}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 4), round(max(0.0, c - h), 4), round(min(1.0, c + h), 4), n]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p: b, c the discordant counts (base won only, candidate won only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(base: dict, cand: dict) -> dict:
    games = sorted(set(base) & set(cand))
    win = lambda r: r.get("won") is True
    bw = sum(1 for g in games if win(base[g]))
    cw = sum(1 for g in games if win(cand[g]))
    b_only = sum(1 for g in games if win(base[g]) and not win(cand[g]))
    c_only = sum(1 for g in games if win(cand[g]) and not win(base[g]))
    n = len(games)
    d = (cw - bw) / n if n else 0.0
    # the paired difference's normal interval (the discordant pairs' variance)
    se = math.sqrt(max(0.0, (b_only + c_only) / n - d * d) / n) if n else 0.0
    wlt = lambda R: [sum(1 for g in games if R[g].get("won") is True), sum(1 for g in games if R[g].get("won") is False),
                     sum(1 for g in games if R[g].get("won") is None)]
    mlen = lambda R: round(sum(float(R[g].get("length_s") or 0) for g in games) / max(1, n) / 60.0, 2)
    return {"paired_games": n, "only_in_base": len(set(base) - set(cand)), "only_in_cand": len(set(cand) - set(base)),
            "base": {"W/L/T": wlt(base), "win": wilson(bw, n), "length_min": mlen(base)},
            "cand": {"W/L/T": wlt(cand), "win": wilson(cw, n), "length_min": mlen(cand)},
            "discordant": {"base_won_only": b_only, "cand_won_only": c_only},
            "diff": round(d, 4), "diff_ci95": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)],
            "mcnemar_p_two_sided": round(mcnemar_exact(b_only, c_only), 5)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="")
    ap.add_argument("--cand", default="")
    ap.add_argument("--base-file", default="")
    ap.add_argument("--cand-file", default="")
    ap.add_argument("--level-dir", default="hard_nocheat_oil")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    load = lambda f, tag: [json.loads(ln) for ln in open(f) if ln.strip()] if f else fetch(tag, a.level_dir)
    out = compare(by_game(load(a.base_file, a.base)), by_game(load(a.cand_file, a.cand)))
    out.update(base_tag=a.base or a.base_file, cand_tag=a.cand or a.cand_file)
    js = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(js)
    print(js)
    return 0


if __name__ == "__main__":
    sys.exit(main())
