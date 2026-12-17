"""Merge heads_eval.py --shard I/N outputs into one file of the whole set, in a canonical row order (5 Nov).

Shard I holds files I, I+N, ... of the set, with fid counting within the shard. The merged file has the whole set's file list
('names', in the unsharded order) and global fids, and its rows are sorted by (fid, the row's order within its file): a game's
rows in time order, the games in the set's order. One input (N = 1) only puts an unsharded output in the same canonical order,
so a sharded run can be compared row by row with an unsharded one.
usage: python merge_shards.py OUT.npz SHARD0.npz SHARD1.npz ... (in shard order 0..N-1)"""
import sys
import numpy as np

META = ("names", "sel", "sel_id", "order_types", "model", "ablate", "set", "shard", "prefix")


def merge(paths):
    zs = [np.load(p, allow_pickle=False) for p in paths]
    n = len(zs)
    for i, z in enumerate(zs):
        sh = str(z["shard"]) if "shard" in z.files else ""
        if n > 1 and sh != f"{i}/{n}":
            raise SystemExit(f"{paths[i]}: shard {sh!r}, expected {i}/{n} (give the shards in order)")
    for k in ("sel", "sel_id", "order_types", "model", "ablate", "set", "prefix"):
        vals = {str(z[k].tolist()) for z in zs if k in z.files}
        if len(vals) > 1:
            raise SystemExit(f"shards differ in {k}: {sorted(vals)[:3]}")
    keys = [k for k in zs[0].files if k not in META]
    for i, z in enumerate(zs):
        if sorted(k for k in z.files if k not in META) != sorted(keys):
            raise SystemExit(f"{paths[i]}: other row keys than shard 0")
    n_files = sum(len(z["names"]) for z in zs)
    names = np.empty(n_files, dtype=object)
    fids, pos, cols = [], [], {k: [] for k in keys}
    for i, z in enumerate(zs):
        local = z["names"]
        names[i::n] = list(local)
        f = z["fid"].astype(np.int64)
        if len(f) and (f.min() < 0 or f.max() >= len(local)):
            raise SystemExit(f"{paths[i]}: fid out of range of its {len(local)} files")
        fids.append(i + f * n)
        pos.append(np.arange(len(f)))
        for k in keys:
            cols[k].append(z[k])
    g = np.concatenate(fids)
    p = np.concatenate(pos)
    sh = np.concatenate([np.full(len(f), i) for i, f in enumerate(fids)])
    order = np.lexsort((p, sh, g))       # by global fid, then the row's order within its shard (time order within a file)
    out = {k: np.concatenate(v)[order] for k, v in cols.items()}
    out["fid"] = g[order].astype(np.int32)
    meta = {k: zs[0][k] for k in ("sel", "sel_id", "order_types", "model", "ablate", "set", "prefix") if k in zs[0].files}
    return dict(names=np.array([str(x) for x in names]), shard="", **meta, **out)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    d = merge(sys.argv[2:])
    np.savez_compressed(sys.argv[1], **d)
    print("wrote", sys.argv[1], len(d["fid"]), "rows", len(d["names"]), "files")
