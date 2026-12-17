"""Stdlib-only: collect finished gate games (res.jsonl row + its per-30s samples) into one gz jsonl, one line per game.
usage: python3 adj_extract.py OUT.jsonl.gz ROOT [ROOT ...]   (ROOT holds <tag>/<level>/[<host>/]{res.jsonl,work/})"""
import gzip, hashlib, json, os, re, sys
out, roots = sys.argv[1], sys.argv[2:]
seen, n, amb, nos = set(), 0, 0, 0
with gzip.open(out, "wt") as fo:
    for root in roots:
        for d, dirs, files in os.walk(root):
            if "stage" in d.split(os.sep) or "res.jsonl" not in files or not os.path.isdir(os.path.join(d, "work")):
                dirs[:] = [x for x in dirs if x not in ("stage", "rs", "trace")]
                if "res.jsonl" not in files or not os.path.isdir(os.path.join(d, "work")):
                    continue
            work = os.listdir(os.path.join(d, "work"))
            sm = [f for f in work if f.endswith(".session.json.samples.jsonl")]
            rel = os.path.relpath(d, root)
            for line in open(os.path.join(d, "res.jsonl")):
                try: r = json.loads(line)
                except Exception: continue
                if "game" not in r or "won" not in r: continue
                g = r["game"]
                m = [f for f in sm if re.match(r"^rc[a-z]+%d_[0-9a-f]+\." % g, f)]
                if len(m) != 1:
                    if m: amb += 1
                    else: nos += 1
                    continue
                raw = open(os.path.join(d, "work", m[0]), "rb").read()
                k = hashlib.md5(raw).hexdigest()
                if k in seen: continue
                seen.add(k)
                rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
                keep = {x: r.get(x) for x in ("won", "length_s", "level", "game", "opponent", "money_earned", "units_lost", "units_destroyed", "buildings_lost", "buildings_destroyed", "resigned", "reward")}
                keep["src"] = os.path.basename(root.rstrip("/")) + "/" + rel
                keep["id"] = k[:12]
                keep["samples"] = rows
                fo.write(json.dumps(keep, separators=(",", ":")) + "\n"); n += 1
sys.stderr.write("games=%d ambiguous=%d no_samples=%d\n" % (n, amb, nos))
