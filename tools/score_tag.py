"""The one scorer of a gate tag (5 Nov): W/L/T, seeds used, seeds missing with a reason, Wilson CI, seed-order SPRT, protocol id.

    python tools/score_tag.py TAG [--level hard_nocheat_oil] [--protocol P-xxxx] [--baseline 0.53] [--json]
    python tools/score_tag.py --rows-file F.json            (rows_by_host: {host: [row, ...]}, for tests)

Rules (fixed before any outcome is read; every caller uses this module, nobody scores with a private copy):
  1. One row per seed: the first row in the file of the first host in HOST_RANK that has the seed (gate_dispatch.existing_rows, 52b1ca7);
     never the first to finish, never by won/lost/adjudicated.
  2. A never-played row (the row's "failed" flag, length_s < 60, or sent 0) is dropped before the choice (v7_gate.row_failed, bot.refusal_count.failed_why).
  3. An adjudicated row counts as its outcome (its "won" is already the adjudicated outcome: decided win / loss).
  4. won None (no winner, a time-out) is T and counts as a LOSS in every rate and in the SPRT (user rule 31 Oct).
  5. Only the longest contiguous seed prefix 0..k with an outcome for every seed is scored (W/L/T, Wilson CI, issue_check games): when an SPRT stops early the
     in-flight games are killed, and those are the long ones, so the rows after the first gap depend on game length and hence on the outcome.  Rows after
     the first gap are listed as post_gap and not scored.  The SPRT verdict is the seed-order decision over the same prefix.
  6. Missing seeds: every seed 0..max seed seen that has no usable row, with the reason (only failed rows / no row on any host).
Callers: issue_check (--score-tag), register_model (--result-from-tag), the ledger (issue_check --iteration), tests/test_score_tag.py.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

# SPRT H0 win rate per protocol, with its source; superseded values are kept (measurement history is never deleted).
PROTOCOL_P0 = {
    "P-8158f6d7": dict(p0=0.41, delta=0.15, source="rb_v7ab139_hard_a6, 180 seeds, 73/89/18, Wilson 0.337-0.479 (6 Nov, aggro6 engine, W240)"),
    "P-77dec01a": dict(p0=0.44, delta=0.15, source="rb_v7ab139_medium_a6, 180 seeds, 80/88/12, Wilson 0.374-0.517 (6 Nov, aggro6 engine, W240)"),
    "P-de71c4ae": dict(p0=0.42, delta=0.15, source="rb_v7ab139_hard_c, 180 seeds, 76/97/7, Wilson 0.352-0.495 (5 Nov)",
                       superseded=[dict(p0=0.53, source="A+B 1.39's 32/60 (provisional); superseded 5 Nov by the 180-seed baseline")]),
}
# aggro6-engine protocols (6 Nov, tools/models.json): the baseline of each is measured by its a6 run (rb_v7ab139_hard_a6 / rb_v7ab139_medium_a6); until then no p0 is
# assumed (a wrong default 0.53 would make the seed-order SPRT mean nothing).  Easy: no baseline job queued.
P0_NOT_MEASURED = {"P-acbc1dca": "Easy"}
LEVEL_DIRS_HINT = "hard_nocheat_oil, medium_nocheat_oil, ..."


def normalise_level(level: str) -> str:
    """--level as bot/online.parse_level reads it ("hard_nocheat+oil") -> the gate dir name ("hard_nocheat_oil")."""
    return level.replace("+", "_")


HOST_RANK = ("hostc", "hostd", "hosta", "hostb")      # = bot.gate_dispatch.HOST_RANK (tests/test_score_tag.py checks they agree)
HOSTS = HOST_RANK
USER = "user"
GATE = "/scratch/user/gate"
MIN_LEN_S = 60


def row_failed(r: dict) -> bool:
    """= bot.v7_gate.row_failed: a game that never played."""
    return bool(r.get("failed")) or ("sent" in r and ((r.get("length_s") or 0) < MIN_LEN_S or not r.get("sent")))


def failed_reason(r: dict) -> str:
    if r.get("failed"):
        return "failed flag"
    return f"length_s {r.get('length_s')} sent {r.get('sent')}"


def pick_rows(rows_by_host: dict) -> tuple[dict, list]:
    """({seed: (host, row)}, [(seed, host, reason)] of the rows that were not used because they never played)."""
    rank = {h: i for i, h in enumerate(HOST_RANK)}
    owned, failed = {}, []
    for h in sorted(rows_by_host, key=lambda x: (rank.get(x, len(rank)), x)):
        for r in rows_by_host[h]:
            if not isinstance(r.get("game"), int):
                continue
            if row_failed(r):
                failed.append((r["game"], h, failed_reason(r)))
                continue
            owned.setdefault(r["game"], (h, r))
    return owned, failed


ROW_REQUIRED = ("game", "won", "length_s", "money_earned", "exit_code")      # same list as bot/adjudicate.py ROW_REQUIRED


def row_problems(r: dict) -> list:
    """A row that lacks a required key, or has None for length_s / money_earned, is flagged (6 Nov: every adjudicated row had money_earned None, unseen).
    The outcome is still scored (the flag never turns a missing value into 0); `won` may be None (a time-out)."""
    return [k for k in ROW_REQUIRED if k not in r] + [k for k in ("length_s", "money_earned") if k in r and r[k] is None]


def classify(r: dict) -> str:
    w = r.get("won")
    return "W" if w is True else "L" if w is False else "T"


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = w / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def sprt_seed_order(seq: list, baseline: float = 0.53, delta: float = 0.15, min_games: int = 12, cap: int = 60, alpha: float = 0.1, beta: float = 0.1) -> dict:
    """Wald SPRT (= bot.sprt.Sprt) over the outcomes in seed order; T counts as a loss."""
    p0, p1 = baseline, baseline + delta
    lo, hi = math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)
    llr, w = 0.0, 0
    for i, c in enumerate(seq[:cap], 1):
        w += c == "W"
        llr += math.log(p1 / p0) if c == "W" else math.log((1 - p1) / (1 - p0))
        if i >= min_games and (llr >= hi or llr <= lo):
            return dict(decision="H1" if llr >= hi else "H0", n=i, W=w, LLR=round(llr, 2))
    return dict(decision=None, n=min(len(seq), cap), W=w, LLR=round(llr, 2))


def score_rows(rows_by_host: dict, protocol: str = "unverified", baseline: float | None = None, expect: int | None = None) -> dict:
    if baseline is None and protocol in P0_NOT_MEASURED and protocol not in PROTOCOL_P0:
        baseline = None                                                  # shown as "p0 not measured yet"
    elif baseline is None:
        baseline = PROTOCOL_P0.get(protocol, {}).get("p0", 0.53)
    """The score of one tag from the rows of all hosts."""
    owned_all, failed = pick_rows(rows_by_host)
    k = 0
    while k in owned_all and (not expect or k < expect):          # seeds >= expect are beyond the protocol cap (a live tag may run on)
        k += 1
    owned = {s: v for s, v in owned_all.items() if s < k}         # the contiguous prefix 0..k-1
    post_gap = sorted(s for s in owned_all if s >= k and (not expect or s < expect))
    beyond = sorted(s for s in owned_all if expect and s >= expect)
    seeds = sorted(owned)
    seq = [classify(owned[s][1]) for s in seeds]
    W, L, T = seq.count("W"), seq.count("L"), seq.count("T")
    top = max(list(owned_all) + [s for s, _, _ in failed] + ([expect - 1] if expect else []), default=-1)
    fail_of = {}
    for s, h, why in failed:
        fail_of.setdefault(s, []).append(f"{h}: {why}")
    missing = {s: ("only never-played rows (" + "; ".join(fail_of[s]) + ")") if s in fail_of else "no row on any host (not finished: killed in flight when the job was cancelled, or never started)"
               for s in range(top + 1) if s not in owned_all and (not expect or s < expect)}
    lo, hi = wilson(W, len(seq))
    adj = sum(1 for _, r in owned.values() if r.get("adjudicated"))
    schema = {str(sd): row_problems(owned[sd][1]) for sd in seeds if row_problems(owned[sd][1])}
    per_seed = {str(sd): dict(outcome=seq[i], host=owned[sd][0], adjudicated=owned[sd][1].get("adjudicated")) for i, sd in enumerate(seeds)}
    return dict(per_seed=per_seed, W=W, L=L, T=T, n=len(seq), win_rate=(W / len(seq) if seq else None), wilson95=[round(lo, 3), round(hi, 3)], seeds=seeds, post_gap=post_gap, beyond_cap=beyond,
                missing=missing, failed_rows=[list(f) for f in failed], adjudicated=adj, schema_flags=schema, owner={s: owned[s][0] for s in seeds},
                sprt_seed_order=(sprt_seed_order(seq, baseline) if baseline is not None else "p0 not measured yet"), baseline=baseline, protocol=protocol)


def read_tag(tag: str, level_dir: str = "hard_nocheat_oil", hosts=HOSTS) -> dict:
    """{host: [row]} of GATE/tag/level_dir/res.jsonl on every host.  No rows at all is an error (never a 0/0/0 result)."""
    level_dir = normalise_level(level_dir)
    out = {}
    for h in hosts:
        p = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", f"{USER}@{h}.example.org", f"cat {GATE}/{tag}/{level_dir}/res.jsonl 2>/dev/null"],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
        rows = []
        for ln in p.stdout.splitlines():
            if ln.strip().startswith("{"):
                try:
                    rows.append(json.loads(ln))
                except ValueError:
                    pass
        out[h] = rows
    if not any(out.values()):
        levels = set()
        for h in hosts:
            p = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", f"{USER}@{h}.example.org", f"ls {GATE}/{tag} 2>/dev/null"],
                               capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)
            levels |= set(p.stdout.split())
        raise SystemExit(f"score_tag: no rows for tag {tag!r} level dir {level_dir!r} on any host; levels that exist for this tag: {sorted(levels) or 'none (tag unknown)'}")
    return out


def score_tag(tag: str, level_dir: str = "hard_nocheat_oil", protocol: str = "unverified", baseline: float | None = None, expect: int | None = None) -> dict:
    return score_rows(read_tag(tag, level_dir), protocol, baseline, expect)


def score_rows_checked(rows_by_host, *a, **k):
    if not any(rows_by_host.values()):
        raise SystemExit("score_tag: no rows given; refusing to report 0/0/0")
    return score_rows(rows_by_host, *a, **k)


def paired(sa: dict, sb: dict) -> dict:
    """Exact McNemar test and paired win-rate difference (A - B, Wald 95% CI) on the common contiguous seed prefix."""
    from math import comb, sqrt
    n = min(sa["n"], sb["n"])
    b = c = both = neither = 0
    for sd in range(n):
        x, y = sa["per_seed"][str(sd)]["outcome"] == "W", sb["per_seed"][str(sd)]["outcome"] == "W"
        if x and y: both += 1
        elif x: b += 1
        elif y: c += 1
        else: neither += 1
    m = b + c
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(0, min(b, c) + 1)) / 2 ** m)
    d = (b - c) / n if n else 0.0
    se = sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n if n else 0.0
    return dict(n=n, both_win=both, a_only=b, b_only=c, neither=neither, mcnemar_exact_p=round(p, 4), diff=round(d, 4),
                diff95=[round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)], a_rate=round((both + b) / n, 3), b_rate=round((both + c) / n, 3))


def result_row(sc: dict, config: str, model: str, level: str, gate_commit: str, source: str, note: str, decision_rule: str = "SPRT p0/0.15 min12 cap60, seed order; one row per seed by HOST_RANK") -> dict:
    """The tools/models.json `results` row of a score."""
    return dict(config=config, model=model, level=level, W=sc["W"], L=sc["L"], T=sc["T"], n=sc["n"], void=False, protocol=sc["protocol"],
                gate_commit=gate_commit, decision_rule=decision_rule, source=source,
                note=f"{note} | scored by tools/score_tag.py: Wilson95 {sc['wilson95'][0]:.3f}-{sc['wilson95'][1]:.3f}; seed-order SPRT {sc['sprt_seed_order']}; "
                     f"missing seeds {sorted(sc['missing'])}; post-gap not scored {len(sc['post_gap'])}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--level", default="hard_nocheat_oil")
    ap.add_argument("--protocol", default="unverified")
    ap.add_argument("--baseline", type=float, default=None, help="SPRT H0 win rate; default = PROTOCOL_P0[protocol] (P-de71c4ae 0.42), else 0.53")
    ap.add_argument("--paired", metavar="OTHER_TAG", help="exact McNemar + paired win-rate difference vs OTHER_TAG on the common contiguous seed prefix")
    ap.add_argument("--expect", type=int, default=None, help="seeds 0..expect-1 are expected (missing ones are listed)")
    ap.add_argument("--rows-file")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.rows_file:
        sc = score_rows(json.load(open(a.rows_file)), a.protocol, a.baseline, a.expect)
    elif a.tag:
        sc = score_tag(a.tag, a.level, a.protocol, a.baseline, a.expect)
    else:
        ap.error("TAG or --rows-file")
    if a.paired:
        so = score_tag(a.paired, a.level, a.protocol, a.baseline, a.expect)
        pr = paired(sc, so)
        print(f"paired {a.tag} (A) vs {a.paired} (B) on seeds 0..{pr['n'] - 1}: {json.dumps(pr)}")
        return
    if a.json:
        print(json.dumps(sc, indent=1))
        return
    print(f"{a.tag or a.rows_file}: W/L/T {sc['W']}/{sc['L']}/{sc['T']} of {sc['n']} (win rate {sc['win_rate'] or 0:.3f}, time-outs = losses), Wilson 95% {sc['wilson95'][0]:.3f}-{sc['wilson95'][1]:.3f}, "
          f"adjudicated rows {sc['adjudicated']}, protocol {sc['protocol']}")
    if sc.get("schema_flags"):
        kinds = {}
        for v in sc["schema_flags"].values():
            for k in v:
                kinds[k] = kinds.get(k, 0) + 1
        print(f"SCHEMA FLAG: {len(sc['schema_flags'])} of {sc['n']} scored rows are incomplete {kinds} (outcome still scored; stats columns are not trustworthy)")
    print(f"seed-order SPRT p0 {sc['baseline'] if sc['baseline'] is not None else '-'}: {sc['sprt_seed_order']}")
    print(f"seeds used ({sc['n']}): {sc['seeds']}")
    print(f"post-gap, not scored ({len(sc['post_gap'])}): {sc['post_gap']}")
    print(f"missing ({len(sc['missing'])}): " + (", ".join(f"{s} [{why}]" for s, why in sc["missing"].items()) or "none"))
    if sc["failed_rows"]:
        print("never-played rows dropped:", sc["failed_rows"])


if __name__ == "__main__":
    main()
