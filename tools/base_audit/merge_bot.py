"""Merge one gate tag's per-host extraction copies (DIR/<host>/*.npz, index.json, res.jsonl) into DIR/all: one game per seed,
the first host in HOST_RANK that has it (tools/score_tag.py rule 1), with a merged index.json and res.jsonl of the chosen rows.
usage: python merge_bot.py DIR RUN_RES.jsonl [RUN_RES2.jsonl ...]
RUN_RES = the res.jsonl of EVERY host of the run (hostc, hostd, hosta, hostb), in HOST_RANK order: the merged set must have the run's W/L/T
(bot/wlt_guard.py, 5 Nov: the a6 files held 217 of 300 games, 0.433 wins v 0.397, because the hostc/hostd games had no files); it stops otherwise."""
import json, os, shutil, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bot import wlt_guard as WG
if len(sys.argv) < 3:
    sys.exit("merge_bot: give the run's res.jsonl of every host after DIR (the W/L/T survivorship guard needs the whole run)")
D = sys.argv[1]
RUN = {}
for rf in sys.argv[2:]:
    for l in open(rf):
        if l.strip().startswith("{"):
            r = json.loads(l)
            if (r.get("length_s") or 0) >= 60 and r.get("sent", 1) and not r.get("failed"):
                RUN.setdefault(int(r["game"]), WG.classify(r))
RANK = ("hostc", "hostd", "hosta", "hostb")
out = os.path.join(D, "all"); os.makedirs(out, exist_ok=True)
idx, res, seen = {"games": {}}, [], {}
for h in RANK:
    hd = os.path.join(D, h)
    if not os.path.isdir(hd):
        continue
    ix = json.load(open(os.path.join(hd, "index.json")))["games"] if os.path.exists(os.path.join(hd, "index.json")) else {}
    rows = {}
    for l in open(os.path.join(hd, "res.jsonl")):
        if l.strip().startswith("{"):
            r = json.loads(l)
            if (r.get("length_s") or 0) >= 60 and r.get("sent", 1) and not r.get("failed"):
                rows.setdefault(int(r["game"]), r)
    for f in sorted(glob.glob(os.path.join(hd, "*.npz"))):
        g = int(os.path.basename(f).split("_hard_")[1].split("_")[0])
        if g in seen or g not in rows:
            continue
        seen[g] = h
        shutil.copy(f, out)
        key = os.path.basename(f).rsplit("_", 1)[0]
        idx["games"][key] = ix[key]
        res.append(rows[g])
g_ = WG.check(RUN, list(seen), what=f"{D}/all")
print("W/L/T guard ok: set", g_["set"], "run", g_["run"])
json.dump(idx, open(os.path.join(out, "index.json"), "w"))
with open(os.path.join(out, "res.jsonl"), "w") as f:
    for r in res:
        f.write(json.dumps(r) + "\n")
print(D, len(seen), "games", {h: list(seen.values()).count(h) for h in RANK}, "won", sum(bool(r.get("won")) for r in res))
