"""actfast-1011: are two games' segments the same? Compares, per segment index k, the decoded bodies (every field, arrays exactly).
    python tools/actfast/seg_cmp.py DIR_A EP_A DIR_B EP_B"""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.environ["PYTHONPATH"].split(":")[0])
from bot import segment as S  # noqa: E402


def load(d, ep):
    out = {}
    for n in sorted(os.listdir(d)):
        if n.startswith(ep + ".") and n.endswith(".seg"):
            h, b = S.decode(open(os.path.join(d, n), "rb").read())
            out[h["k"]] = (h, b)
    return out


def same(x, y, path=""):
    if isinstance(x, dict):
        if set(x) != set(y):
            return f"{path}: keys {sorted(set(x) ^ set(y))}"
        for k in x:
            r = same(x[k], y[k], f"{path}.{k}")
            if r:
                return r
        return ""
    if isinstance(x, (list, tuple)):
        if len(x) != len(y):
            return f"{path}: len {len(x)} v {len(y)}"
        for i, (a, b) in enumerate(zip(x, y)):
            r = same(a, b, f"{path}[{i}]")
            if r:
                return r
        return ""
    if isinstance(x, np.ndarray) or hasattr(x, "numpy"):
        a, b = np.asarray(x), np.asarray(y)
        return "" if a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True) else f"{path}: array differs"
    return "" if x == y or (x != x and y != y) else f"{path}: {x!r} v {y!r}"


A, B = load(sys.argv[1], sys.argv[2]), load(sys.argv[3], sys.argv[4])
print("segments", len(A), len(B))
bad = 0
for k in sorted(set(A) | set(B)):
    if k not in A or k not in B:
        print("missing", k)
        bad += 1
        continue
    r = same(A[k][1], B[k][1], "body")
    hd = {kk for kk in set(A[k][0]) | set(B[k][0]) if A[k][0].get(kk) != B[k][0].get(kk)}
    print(k, "body identical" if not r else r, "| header keys differing:", sorted(hd))
    bad += bool(r)
print("IDENTICAL" if not bad else f"DIFFER ({bad})")
