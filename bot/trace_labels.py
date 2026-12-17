"""Why a label check fails (28 Oct): for one order type, the failing rows with what the player named and what the
bot's view holds for each of those objects.

    python -m bot.trace_labels <extraction folder> <order type> [--what mask|units|target|power] [--n 8]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S  # noqa: E402
from bot.extract import PRO_REPLAYS, decisions  # noqa: E402
from bot.imitate import POWERS, SCIENCE  # noqa: E402
from warroom.replay import ARG_OBJ, read_replay  # noqa: E402

E = S.ENTITY.index
OT = {n: i for i, n in enumerate(S.ORDERS)}
VOC = r"C:\WarRoomBot\Trainer\UserData\WarRoom"
NAMES = [r[0] for r in json.load(open(os.path.join(VOC, "templates.json"), encoding="utf-8"))]
PNAMES = [r[0] for r in json.load(open(os.path.join(VOC, "powers.json"), encoding="utf-8"))]
SNAMES = [r[0] for r in json.load(open(os.path.join(VOC, "sciences.json"), encoding="utf-8"))]


def failing(d, i, t, what):
    if what == "mask":
        return not d["order_mask"][i][t]
    if what == "units":
        return not (d["units"][i] >= 0).any()
    if what == "target":
        return d["target"][i] < 0
    if what == "power":
        pw = int(d["power"][i])
        if pw < 0:
            return True
        if t in POWERS:
            return float(d["powers"][i][pw]) < 0
        if t in SCIENCE:
            return not d["sciences"][i][pw]
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("type")
    ap.add_argument("--what", default="mask")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args(argv)
    t = OT[a.type]
    shown = 0
    for p in sorted(glob.glob(os.path.join(a.folder, "*.npz"))):
        d = np.load(p)
        rows = [i for i in np.where(d["type"] == t)[0] if failing(d, i, t, a.what)]
        if not rows:
            continue
        gid = os.path.basename(p).split("_")[0]
        tmp = os.path.join(r"D:\WarRoomEngine\bot\tmp", f"trace_{gid}.rep")
        with gzip.open(os.path.join(PRO_REPLAYS, gid + ".rep.gz"), "rb") as fi, open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        decs = [x for x in decisions(read_replay(tmp)) if x["player"] == int(d["player"])]
        os.remove(tmp)
        off = np.concatenate([[0], np.cumsum(d["ent_n"])])
        for i in rows:
            if shown >= a.n:
                return
            shown += 1
            f = int(d["frame"][i])
            same = [x for x in decs if x["frame"] == f and OT[x["type"]] == t]
            x = same[0] if same else None
            ids = d["ids"][off[i]:off[i + 1]]
            ent = d["ent"][off[i]:off[i + 1]].astype(np.float32)
            um = d["unit_mask"][off[i]:off[i + 1]]
            row_of = {int(v): k for k, v in enumerate(ids) if v}
            print(f"{os.path.basename(p)} row {i} frame {f} ({f / 60:.1f} s) {a.type}: power label {int(d['power'][i])}"
                  f" tmpl {int(d['tmpl'][i])} target {int(d['target'][i])}")
            if x is None:
                print("   (no matching decision in the replay)")
                continue
            print(f"   message args: {x['args']}")
            named = list(x["units"]) + [v for tt, v in x["args"] if tt == ARG_OBJ and v]
            for oid in named:
                k = row_of.get(oid)
                if k is None:
                    print(f"   object {oid}: NOT IN VIEW")
                    continue
                r = ent[k]
                print(f"   object {oid}: row {k} {NAMES[int(r[E('template')])] if r[E('template')] >= 0 else '?'} rel {int(r[E('relation')])} "
                      f"orderable {int(um[k])} built {r[E('built')]:.2f} contained {r[E('contained')]:.0f} hp {r[E('hp')]:.2f}")
            if t in POWERS:
                own = [(PNAMES[j], round(float(v), 2)) for j, v in enumerate(d["powers"][i]) if v >= 0 and j < len(PNAMES)]
                print(f"   powers owned in the view: {own}")
            if t in SCIENCE:
                pw = int(d["power"][i])
                print(f"   bought: {SNAMES[pw] if 0 <= pw < len(SNAMES) else pw}; buyable in the view: "
                      f"{[SNAMES[j] for j in np.where(d['sciences'][i])[0] if j < len(SNAMES)]}")


if __name__ == "__main__":
    sys.exit(main())
