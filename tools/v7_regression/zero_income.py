"""Zero-income games: per game, when the bot bought Capture Building (upgrade 80), when it ran out of cash, and whether
it ever captured an oil derrick. Run on a host against one arm's level directory:

    python3 zero_income.py /scratch/user/gate/<tag>/hard_nocheat_oil > out.jsonl

Reads res.jsonl (outcome, plan, money_earned) and work/rc*<g>_*.session.json.samples.jsonl (the 30 s side samples:
cash, structures, upgrades). On the 3-oil test map the only income is captured oil derricks (the map has no supply
piles), so money_earned 0 means no derrick was ever held; this finds out why.
"""
import glob
import json
import os
import re
import sys

CAPTURE = 80                       # Upgrade_InfantryCaptureBuilding (bot/upgrade_rules.json index)
D = sys.argv[1]
rows = {}
for line in open(os.path.join(D, "res.jsonl")):
    r = json.loads(line)
    rows[r["game"]] = r
for f in sorted(glob.glob(os.path.join(D, "work", "rc*_*.session.json.samples.jsonl"))):
    g = int(re.match(r"rc[a-z]*(\d+)_", os.path.basename(f)).group(1))
    if g not in rows:
        continue
    r = rows[g]
    bot = [json.loads(x) for x in open(f)]
    bot = [s for s in bot if s.get("name") == "WarRoom Bot"]
    t80 = next((s["t"] for s in bot if CAPTURE in s.get("upgrades", [])), None)
    broke = next((s["t"] for s in bot if s["cash"] < 1000 and CAPTURE not in s.get("upgrades", [])), None)
    cc = next((s["t"] for s in bot if not any(k == 210 for k, _ in s.get("structures", []))), None)
    cash60 = next((s["cash"] for s in bot if s["t"] >= 60), None)
    spent60 = next((s["spent"] for s in bot if s["t"] >= 60), None)
    print(json.dumps({"g": g, "won": r["won"], "res": "W" if r["won"] else ("L" if r["stats"].get("defeated") else "T"),
                      "earned": r["money_earned"], "t_capture_upg": t80, "t_broke_without_upg": broke, "t_cc_gone": cc,
                      "cash60": cash60, "spent60": spent60, "derrick": "TechOilDerrick" in r.get("built", []),
                      "queue_upgrade": r["sent_by_type"].get("queue_upgrade", 0),
                      "sells": r["sent_by_type"].get("sell", 0), "plan": r.get("plan"), "len": round(r["length_s"])}))
