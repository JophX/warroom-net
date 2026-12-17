"""it12 Hard gate looks (5 Nov): a candidate's paired same-seed games v v7's a10 games, with the early stop the user asked for, and
the behaviour in the real games (guard per 10 min, the first Barracks unit, capture).

Results: win v not-win per seed (a loss and a time-out are both not a win), paired on the seeds both have; exact McNemar on the
discordant pairs (tools/rl/paired_gate.py's test). Early stop (operator, 5 Nov, at about 60 and 120 paired seeds): STOP if the
candidate's discordant losses are at least twice its discordant wins with one-sided exact p < 0.01, or on a collapse (candidate
win rate <= 0.10 over >= 40 paired seeds where v7's is >= 0.30, as --blank-hist's 0/178/2).
Behaviour per game, from the gate's own records on the hosts (no re-simulation):
  guard_per_10m  guard_position orders sent per 10 game minutes (res.jsonl sent_by_type, length_s)
  first          the first of Missile Defender / Ranger or Pathfinder / the Capture Building upgrade to exist in the bot's
                 30-s state samples (work/rchon<game>_*.session.json.samples.jsonl; a general's copy counts as vanilla; 'tie'
                 when two appear in the same sample); md_first_of_clear = MD's share of the games without a tie (v7 a10, 720
                 seeds: 0.585, the RL path's PlanTrack value 0.585; ties 0.295)
  capture        the Capture Building upgrade (80) owned in any sample; capture_5m by 5 min
usage: python gate_looks.py --cand TAG [--base-tag rb_v7ab139_hard_a10] [--base-res C:/WarRoomBot/rl/gate_base/a10_res.jsonl]
                            [--level-dir hard_nocheat_oil] [--hosts hostc,hostd,hosta,hostb] [--out OUT.json]
       python3 gate_looks.py --host-facts /scratch/user/gate/TAG/LEVEL_DIR     (on a host: one JSON line per game)"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys

MD = {25, 217, 1338, 1795}
RANGER = {26, 28, 219, 221, 1339, 1341, 1796, 1798}      # Ranger and Pathfinder (counted with Rangers, as offline)
CAPTURE = 80
HOME_GATE = "/scratch/user/gate"


def host_facts(level_dir):
    """Runs on a host (python3, stdlib only): one line per game whose samples exist."""
    for f in sorted(glob.glob(os.path.join(level_dir, "work", "rchon*_*.session.json.samples.jsonl"))):
        m = re.match(r"rchon(\d+)_", os.path.basename(f))
        if not m:
            continue
        first, t_first, cap_t = None, None, None
        try:
            rows = [json.loads(ln) for ln in open(f) if ln.strip()]
        except (OSError, ValueError):
            continue
        for r in rows:
            if r.get("name") != "WarRoom Bot":
                continue
            ut = {int(k): int(v) for k, v in r.get("unit_types", [])}
            ups = set(int(u) for u in r.get("upgrades", []))
            got = []
            if any(ut.get(k, 0) > 0 for k in MD):
                got.append("md")
            if any(ut.get(k, 0) > 0 for k in RANGER):
                got.append("ranger")
            if CAPTURE in ups:
                got.append("cap")
                if cap_t is None:
                    cap_t = float(r.get("t", 0.0))
            if first is None and got:
                first, t_first = (got[0] if len(got) == 1 else "tie"), float(r.get("t", 0.0))
        print(json.dumps({"game": int(m.group(1)), "first": first, "t_first": t_first, "capture": cap_t is not None, "capture_t": cap_t}))


def ssh(host, cmd, stdin_text=None, timeout=300):
    p = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", f"user@{host}.example.org", cmd],
                       input=stdin_text, capture_output=True, text=True, timeout=timeout)
    return p.stdout


def by_game(rows):
    out = {}
    for r in rows:
        g = int(r["game"])
        if g not in out or out[g].get("error") or not r.get("error"):
            out[g] = r
    return {g: r for g, r in out.items() if not r.get("error")}


def fetch_tag(tag, level_dir, hosts):
    res, facts = [], {}
    me = open(os.path.abspath(__file__)).read()
    for h in hosts:
        d = f"{HOME_GATE}/{tag}/{level_dir}"
        res += [json.loads(ln) for ln in ssh(h, f"cat {d}/res.jsonl 2>/dev/null").splitlines() if ln.strip()]
        for ln in ssh(h, f"test -d {d} && python3 - --host-facts {d}", stdin_text=me).splitlines():
            try:
                j = json.loads(ln)
            except ValueError:
                continue
            facts[int(j["game"])] = j
    return by_game(res), facts


def binom_tail(k, n):
    """P(X <= k), X ~ Binomial(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 3), round(max(0.0, c - h), 3), round(min(1.0, c + h), 3), n]


def guard10(r):
    L = float(r.get("length_s") or 0)
    return 600.0 * float((r.get("sent_by_type") or {}).get("guard_position", 0)) / L if L > 0 else float("nan")


def behaviour(res, facts, games):
    g10 = [guard10(res[g]) for g in games]
    fs = [facts[g] for g in games if g in facts]
    firsts = [f["first"] for f in fs if f["first"] is not None]
    out = {"n": len(games), "n_samples": len(fs), "guard_per_10m": round(sum(g10) / max(1, len(g10)), 2)}
    for k in ("md", "ranger", "cap", "tie"):
        out[f"first_{k}"] = wilson(firsts.count(k), len(firsts))
    clear = [k for k in firsts if k != "tie"]       # the 30-s samples cannot order two first units in the same sample
    out["md_first_of_clear"] = wilson(clear.count("md"), len(clear))
    out["capture"] = wilson(sum(f["capture"] for f in fs), len(fs))
    out["capture_5m"] = wilson(sum(1 for f in fs if f["capture"] and f["capture_t"] <= 300), len(fs))
    return out, g10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-facts")
    ap.add_argument("--cand")
    ap.add_argument("--base-tag", default="rb_v7ab139_hard_a10")
    ap.add_argument("--base-res", default=r"C:\WarRoomBot\rl\gate_base\a10_res.jsonl")
    ap.add_argument("--level-dir", default="hard_nocheat_oil")
    ap.add_argument("--hosts", default="hostc,hostd,hosta,hostb")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.host_facts:
        host_facts(a.host_facts)
        return 0
    hosts = a.hosts.split(",")
    cres, cfacts = fetch_tag(a.cand, a.level_dir, hosts)
    bres = by_game([json.loads(ln) for ln in open(a.base_res) if ln.strip()])
    _, bfacts = fetch_tag(a.base_tag, a.level_dir, hosts)
    games = sorted(set(cres) & set(bres))
    n = len(games)
    bw = sum(bool(bres[g].get("won")) for g in games)
    cw = sum(bool(cres[g].get("won")) for g in games)
    b_only = sum(1 for g in games if bres[g].get("won") and not cres[g].get("won"))     # the candidate's discordant losses
    c_only = sum(1 for g in games if cres[g].get("won") and not bres[g].get("won"))     # its discordant wins
    p_worse = binom_tail(c_only, b_only + c_only) if b_only + c_only else 1.0           # one-sided: candidate worse
    p_two = min(1.0, 2 * binom_tail(min(b_only, c_only), b_only + c_only)) if b_only + c_only else 1.0
    collapse = n >= 40 and cw / n <= 0.10 and bw / n >= 0.30
    stop = (b_only >= 2 * max(1, c_only) and p_worse < 0.01) or collapse
    cb, cg = behaviour(cres, cfacts, games)
    bb, bg = behaviour(bres, bfacts, games)
    dg = [x - y for x, y in zip(cg, bg) if x == x and y == y]
    se = (sum((d - sum(dg) / len(dg)) ** 2 for d in dg) / max(1, len(dg) - 1) / len(dg)) ** 0.5 if len(dg) > 1 else float("nan")
    both = [g for g in games if g in cfacts and g in bfacts]
    cap_b_only = sum(1 for g in both if bfacts[g]["capture"] and not cfacts[g]["capture"])
    cap_c_only = sum(1 for g in both if cfacts[g]["capture"] and not bfacts[g]["capture"])
    cap_p = min(1.0, 2 * binom_tail(min(cap_b_only, cap_c_only), cap_b_only + cap_c_only)) if cap_b_only + cap_c_only else 1.0
    won_nocap = sum(1 for g in both if not cfacts[g]["capture"] and cres[g].get("won"))
    n_nocap = sum(1 for g in both if not cfacts[g]["capture"])
    out = {"cand": a.cand, "base": a.base_tag, "paired_seeds": n,
           "capture_paired": {"n": len(both), "base_only": cap_b_only, "cand_only": cap_c_only, "mcnemar_p": round(cap_p, 4),
                              "cand_won_without_capture": [won_nocap, n_nocap]}, "cand_win": wilson(cw, n), "base_win": wilson(bw, n),
           "discordant": {"base_won_only": b_only, "cand_won_only": c_only}, "diff": round((cw - bw) / max(1, n), 4),
           "mcnemar_p_two_sided": round(p_two, 5), "p_cand_worse_one_sided": round(p_worse, 5), "collapse": collapse,
           "early_stop": stop, "behaviour": {"cand": cb, "base": bb, "guard_per_10m_paired_diff": round(sum(dg) / max(1, len(dg)), 2),
                                             "guard_diff_se": round(se, 2)}}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 3 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
