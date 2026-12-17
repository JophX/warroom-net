"""Builds bot/aggro_config.json, the hard_aggro push schedule, from the pro statistics (docs/PRO_PUSH_STATS.md, the output of
tools/pro_push_stats.py). No number is chosen by hand: each is a pro statistic, scaled by ONE documented factor.

    python tools/make_aggro_config.py [--conservative 1.2] [--stats docs/PRO_PUSH_STATS.md] [--out bot/aggro_config.json]

Source rows (section numbers of the stats document):
  1. Pushes      push k: start time (median), army units at start (median), army $ at start (median)   -> push_t_s, min_units, min_value
  2. After a failed push: push start to next push start (median, s)                                       -> gap_s
  2. Push end to next push start (median, s)                                                              -> rebuild_s (no new push earlier than this after a pull-back)
  2. 'Hurt' = army value at the end <= 70% of the value at the start (definition list)                   -> hurt_frac
  3. Bank per 2-minute bin: median of games for the 2-4 min bin (early), pooled p90 over the 4-10 min bins (mid),
     pooled p99 over the 4-10 min bins (late)                                                             -> bank_cap (a measured target, see docs/HARD_AGGRO.md)
The conservative factor c (default 1.2, "a bit more careful than the pros"): every push time and the gap are multiplied by c, every
army size and army value by c (rounded up), so the AI pushes later, with a bigger army, and rebuilds longer than the median pro.
duration_s = (start-to-next-start median - end-to-next-start median) x c: the pro push length, the doc has no duration distribution of its own (a difference of medians, not a median of differences). The rebuild time is scaled too; the hurt share and the bank numbers are not.
bank_caps = [start s of the 2-minute bin, cap $]: from 2:00 the median bank of the 2-4 min bin, from 4:00 the median of the 4-10 min bins'
pooled p90, from 10:00 their pooled p99. While the AI's bank is above the cap in force, the engine queues one army unit per second from
spend_templates (engine template names, the first one a building can make now: the only non-statistical entry, a Crusader tank or a Ranger).
"""
import argparse, json, math, os, re, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def mmss(s):
    m, sec = s.split(":")
    return int(m) * 60 + int(sec)


def parse(text):
    out = {"push": {}, "bank": {}}
    for m in re.finditer(r"^\| (\d) \| \d+ of \d+ \| (\d+:\d+) \[[^\]]*\] \| (\d+) \[[^\]]*\] \(n=\d+\) \| (\d+) \[", text, re.M):
        out["push"][int(m.group(1))] = (mmss(m.group(2)), int(m.group(3)), int(m.group(4)))
    m = re.search(r"Push start to next push start \(s\): (\d+) ", text)
    out["gap_s"] = int(m.group(1))
    m = re.search(r"Push end to next push start \(s\): (\d+) ", text)
    out["rebuild_s"] = int(m.group(1))
    m = re.search(r"'Hurt' = army value at the end <= (\d+)%", text)
    out["hurt_frac"] = int(m.group(1)) / 100.0
    for m in re.finditer(r"^\| (\d+)-(\d+) min \| \d+ \| (\d+) \[[^\]]*\] \| (\d+) \| (\d+) \|", text, re.M):
        out["bank"][int(m.group(1))] = (int(m.group(3)), int(m.group(4)), int(m.group(5)))   # median, pooled p90, pooled p99
    return out


def build(stats_path, c):
    p = parse(open(stats_path, encoding="utf-8").read())
    ks = sorted(p["push"])
    assert ks == [1, 2, 3], ks
    mid = [p["bank"][b] for b in (4, 6, 8)]
    cfg = {
        "conservative_factor": c,
        "source": os.path.basename(stats_path),
        "push_t_s": [round(p["push"][k][0] * c) for k in ks],
        "min_units": [math.ceil(p["push"][k][1] * c) for k in ks],
        "min_value": [math.ceil(p["push"][k][2] * c) for k in ks],
        "gap_s": round(p["gap_s"] * c),
        "rebuild_s": round(p["rebuild_s"] * c),
        "duration_s": round((p["gap_s"] - p["rebuild_s"]) * c),
        "hurt_frac": p["hurt_frac"],
        "bank_caps": [[120, p["bank"][2][0]], [240, int(statistics.median(x[1] for x in mid))], [600, int(statistics.median(x[2] for x in mid))]],
        "spend_templates": ["AmericaTankCrusader", "AmericaInfantryRanger"],
        "bank_cap": {"early_2_4min": p["bank"][2][0], "mid_4_10min": int(statistics.median(x[1] for x in mid)),
                     "late_4_10min_p99": int(statistics.median(x[2] for x in mid))},
        "pro": {"push_t_s": [p["push"][k][0] for k in ks], "min_units": [p["push"][k][1] for k in ks],
                "min_value": [p["push"][k][2] for k in ks], "gap_s": p["gap_s"]},
    }
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conservative", type=float, default=1.2)
    ap.add_argument("--stats", default=os.path.join(ROOT, "docs", "PRO_PUSH_STATS.md"))
    ap.add_argument("--out", default=os.path.join(ROOT, "bot", "aggro_config.json"))
    a = ap.parse_args()
    cfg = build(a.stats, a.conservative)
    json.dump(cfg, open(a.out, "w"), indent=1)
    print(json.dumps(cfg, indent=1))
