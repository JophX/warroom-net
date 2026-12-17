"""regress3nov host report (read only): one JSON line with the runner status, every result row (heavy per-type fields dropped), the
failed starts and the last log lines. usage: python report.py"""
import glob
import json
import os
import socket

R = "/scratch/user/regress3nov"
DROP = ("stats", "sent_by_type", "guards", "built", "oil_t")
out = {"host": socket.gethostname().split(".")[0], "rows": [], "failed": [], "status": None}
try:
    out["status"] = json.load(open(f"{R}/status.json"))
except (OSError, ValueError):
    pass
for p in sorted(glob.glob(f"{R}/*/results.jsonl")):
    for ln in open(p):
        if ln.strip():
            r = json.loads(ln)
            out["rows"].append({k: v for k, v in r.items() if k not in DROP})
for p in sorted(glob.glob(f"{R}/*/failed.jsonl")):
    for ln in open(p):
        if ln.strip():
            r = json.loads(ln)
            out["failed"].append({k: r.get(k) for k in ("item", "game", "attempt", "wall_s", "exit_code", "error")} | {"item": os.path.basename(os.path.dirname(p))})
try:
    out["log"] = open(f"{R}/runner.log").read().splitlines()[-5:]
except OSError:
    out["log"] = []
print(json.dumps(out))
