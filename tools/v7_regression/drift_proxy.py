"""Move-drift proxy on the bot's own states (5 Nov, fix D): from rs_score rows (tools/gate/rs_score.py, "pmove1" = the model's P(move)
at T 1 in each state the bot played), the model's P(move | the bot's previous kept order was a move), with a play-time move bias b
applied to the logit (p_b = p e^-b / (p e^-b + 1 - p)), against the pros' rate on their own states.

    python drift_proxy.py SCORED.jsonl [SCORED.jsonl ...]       # one per model; rows in each game's order (rs_score writes them so)

v7 on its own Hard states: 0.92 (docs/V7_REGRESSION.md cause 1); the pros' P(move | previous move) on their states 0.74.
"""
import collections
import json
import math
import sys

BIASES = (0.0, 1.0, 1.39)


def with_bias(p, b):
    q = p * math.exp(-b)
    return q / (q + 1.0 - p) if p < 1.0 else 1.0


for path in sys.argv[1:]:
    by_file = collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "pmove1" in r:
            by_file[r["file"]].append(r)
    acc = {b: [] for b in BIASES}
    acc_other = {b: [] for b in BIASES}
    emp = [0, 0]
    for rows in by_file.values():
        rows.sort(key=lambda r: r["frame"])
        for prev, cur in zip(rows, rows[1:]):
            tgt = acc if prev["type"] == "move" else acc_other
            for b in BIASES:
                tgt[b].append(with_bias(cur["pmove1"], b))
            if prev["type"] == "move":
                emp[0] += cur["type"] == "move"
                emp[1] += 1
    n = len(acc[0.0])
    print(f"{path}: {len(by_file)} games, {n} decisions after a move; the bot's own rate there {emp[0] / max(emp[1], 1):.3f}")
    for b in BIASES:
        print(f"  move bias {b:4.2f}: model P(move | prev move) {sum(acc[b]) / max(n, 1):.3f}, "
              f"P(move | prev other) {sum(acc_other[b]) / max(len(acc_other[b]), 1):.3f}  (pros on their states: 0.74)")
