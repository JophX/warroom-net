"""Part A of the 3 Nov parity audit: is a fresh extraction of a game equal to the npz the model trained on?

    python tests/parity_3nov_drift.py OLD_DIR NEW_DIR [--out report.json] [--files-from LIST]

Compares every npz of NEW_DIR with the same-named file of OLD_DIR, field by field, per decision row, rows matched by
frame (a new extraction may keep more rows: the old one stopped at a CRC drift). Per field: rows compared, rows that
differ, max abs diff, first examples. Fields only in one side are listed, not counted.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

PER_ROW = ["frame", "type", "units", "target", "x", "y", "tmpl", "angle", "power", "delay", "ent_n", "planes", "scalars",
           "order_mask", "buildable", "buildable_by", "n_buildable", "powers", "sciences", "sel_n", "own_sciences",
           "enemy_sciences", "upgrades", "enemy_powers", "queue", "events", "applied"]
RAGGED = {"ent": "ent_n", "ids": "ent_n", "unit_mask": "ent_n", "ent_tmpl": "ent_n", "sel": "sel_n"}
SCALAR = ["player", "won", "top", "side", "drift_cut"]


def rows_of(d, name, n_rows):
    """name -> list of per-row arrays."""
    if name in RAGGED:
        cnt = d[RAGGED[name]].astype(np.int64)
        off = np.concatenate([[0], np.cumsum(cnt)])
        a = d[name]
        return [a[off[i]:off[i + 1]] for i in range(n_rows)]
    a = d[name]
    return [a[i] for i in range(n_rows)]


def same(a, b):
    if a.shape != b.shape or a.dtype != b.dtype and not (a.dtype.kind in "fiu" and b.dtype.kind in "fiu"):
        return False, np.inf
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        a32, b32 = a.astype(np.float64), b.astype(np.float64)
        eq = (a32 == b32) | (np.isnan(a32) & np.isnan(b32))
        if eq.all():
            return True, 0.0
        diff = np.abs(np.where(eq, 0, a32 - b32))
        return False, float(np.nanmax(np.where(np.isfinite(diff), diff, 1e30)))
    if np.array_equal(a, b):
        return True, 0.0
    return False, float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def compare_file(old_f, new_f):
    o, n = np.load(old_f), np.load(new_f)
    res = {"old_rows": int(len(o["frame"])), "new_rows": int(len(n["frame"])), "fields": {}, "only_old": sorted(set(o.files) - set(n.files)),
           "only_new": sorted(set(n.files) - set(o.files))}
    of, nf = o["frame"].astype(np.int64), n["frame"].astype(np.int64)
    # rows matched by (frame, occurrence): several decisions can share a frame
    def keyed(f):
        seen, out = defaultdict(int), []
        for v in f.tolist():
            out.append((v, seen[v]))
            seen[v] += 1
        return out
    ko, kn = keyed(of), keyed(nf)
    pos_n = {k: i for i, k in enumerate(kn)}
    pairs = [(i, pos_n[k]) for i, k in enumerate(ko) if k in pos_n]
    res["common_rows"] = len(pairs)
    res["old_rows_missing_in_new"] = len(ko) - len(pairs)
    res["new_rows_missing_in_old"] = len(kn) - len(pairs)
    for name in PER_ROW + list(RAGGED):
        if name not in o.files or name not in n.files:
            continue
        ro, rn = rows_of(o, name, len(of)), rows_of(n, name, len(nf))
        bad, mx, ex = 0, 0.0, []
        for io, in_ in pairs:
            ok, dmax = same(np.asarray(ro[io]), np.asarray(rn[in_]))
            if not ok:
                bad += 1
                mx = max(mx, dmax)
                if len(ex) < 2:
                    a, b = np.asarray(ro[io]), np.asarray(rn[in_])
                    where = None
                    if a.shape == b.shape:
                        w = np.argwhere(a.astype(np.float64) != b.astype(np.float64))
                        where = [int(v) for v in w[0]] if len(w) else None
                        val = (float(a[tuple(w[0])]), float(b[tuple(w[0])])) if len(w) else None
                    else:
                        val = (list(a.shape), list(b.shape))
                    ex.append({"frame": int(of[io]), "at": where, "old_new": val})
        res["fields"][name] = {"rows": len(pairs), "differ": bad, "max_abs": mx, "examples": ex}
    res["scalars_differ"] = {k: [str(o[k]), str(n[k])] for k in SCALAR if k in o.files and k in n.files and str(o[k]) != str(n[k])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a.new, "*.npz")))
    tot = defaultdict(lambda: [0, 0, 0.0, []])
    per_file, missing = {}, []
    for f in files:
        of = os.path.join(a.old, f)
        if not os.path.isfile(of):
            missing.append(f)
            continue
        r = compare_file(of, os.path.join(a.new, f))
        per_file[f] = r
        for k, v in r["fields"].items():
            t = tot[k]
            t[0] += v["rows"]
            t[1] += v["differ"]
            t[2] = max(t[2], v["max_abs"])
            if v["examples"] and len(t[3]) < 3:
                t[3].append({"file": f, **v["examples"][0]})
    n_id = sum(1 for r in per_file.values() if all(v["differ"] == 0 for v in r["fields"].values())
               and r["old_rows"] == r["new_rows"] and not r["scalars_differ"])
    summ = {"files_compared": len(per_file), "files_no_old_counterpart": missing, "files_fully_identical": n_id,
            "files_old_shorter": sum(1 for r in per_file.values() if r["new_rows"] > r["old_rows"]),
            "files_old_longer": sum(1 for r in per_file.values() if r["new_rows"] < r["old_rows"]),
            "rows_old": sum(r["old_rows"] for r in per_file.values()), "rows_new": sum(r["new_rows"] for r in per_file.values()),
            "rows_common": sum(r["common_rows"] for r in per_file.values()),
            "only_old": sorted({x for r in per_file.values() for x in r["only_old"]}),
            "only_new": sorted({x for r in per_file.values() for x in r["only_new"]}),
            "fields": {k: {"rows": v[0], "differ": v[1], "pct_differ": round(100 * v[1] / max(1, v[0]), 3), "max_abs": v[2], "examples": v[3]}
                       for k, v in tot.items()}}
    print(json.dumps(summ, indent=1)[:6000])
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summ, "files": per_file}, f)


if __name__ == "__main__":
    sys.exit(main())
