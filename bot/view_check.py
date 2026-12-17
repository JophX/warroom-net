"""Live view vs training view (30 Oct): does the bot see in play exactly what training extracted?

    python -m bot.view_check RUN_DIR [--tag t0_05] [--slot 1]

RUN_DIR is a bot game played with WARROOM_VIEW_DUMP on (bot/overfit_replay.py writes <tag>.view.bin: every live
observation, frame and raw bridge slot). The game's own replay (<tag>.rep) is re-simulated by the extraction
(extract.run_extract) at the same frames for the bot's slot, and every part of the two observations is compared:
header facts, entity rows (the n the header says), ids, map planes, scalars, masks, buildables, powers, sciences,
upgrades, the queue, events. A replay re-simulates the game exactly, so any difference is the bridge's view not being
the extraction's: what the model learned from is then not what it plays with.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import extract as X, ladder, obs_spec as S  # noqa: E402

OFF = S.offsets()
REC = 4 + OFF["actions"]
FIELDS = [k for k in OFF if k not in ("header", "actions", "order_bytes", "end")]
SAME_HEADER = ("frame", "player_index", "n_entities", "map_w", "map_h", "n_buildable")


def header(b: bytes) -> dict:
    fmt = "<" + "".join("I" if t == "uint32_t" else "i" if t == "int32_t" else "f" for _, t in S.HEADER)
    return dict(zip([n for n, _ in S.HEADER], struct.unpack_from(fmt, b, 0)))


def region(b: bytes, k: str, n: int, nb: int) -> bytes:
    end = OFF[FIELDS[FIELDS.index(k) + 1]] if FIELDS.index(k) + 1 < len(FIELDS) else OFF["actions"]
    if k == "entities":
        end = OFF[k] + n * S.ENTITY_FLOATS * 4
    elif k == "ids":
        end = OFF[k] + n * 4
    elif k == "unit_mask":
        end = OFF[k] + n
    elif k in ("buildable", "buildable_by"):
        end = OFF[k] + nb * 4
    return b[OFF[k]:end]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.view_check")
    ap.add_argument("run")
    ap.add_argument("--tag", default="t0_05")
    ap.add_argument("--slot", type=int, default=1, help="the bot's slot in the drill (overfit_replay: 1)")
    a = ap.parse_args(argv)
    raw = open(os.path.join(a.run, f"{a.tag}.view.bin"), "rb").read()
    live = {}
    for i in range(len(raw) // REC):
        f = struct.unpack_from("<I", raw, i * REC)[0]
        live.setdefault(f, raw[i * REC + 4:(i + 1) * REC])        # the first look of a frame
    name = f"vc_{os.path.basename(os.path.normpath(a.run))}.rep"
    shutil.copyfile(os.path.join(a.run, f"{a.tag}.rep"), os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name))
    work = os.path.join(a.run, "view_check")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    data, _ = X.run_extract(name, [(f, a.slot) for f in live], max(live) / 60 + 5, work)
    chunks = data[a.slot]
    ext = {}
    for i in range(len(chunks) // X.CHUNK):
        c = chunks[i * X.CHUNK:(i + 1) * X.CHUNK]
        ext[header(c)["frame"]] = c
    both = sorted(set(live) & set(ext))
    print(f"{len(live)} live observations, {len(ext)} extracted, {len(both)} at the same frames")
    same, first = Counter(), {}
    for f in both:
        hl, he = header(live[f]), header(ext[f])
        bad = [k for k in SAME_HEADER if hl[k] != he[k]]
        same["header"] += not bad
        if bad and "header" not in first:
            first["header"] = (f, {k: (hl[k], he[k]) for k in bad})
        for k in FIELDS:
            rl = region(live[f], k, hl["n_entities"], hl["n_buildable"])
            re_ = region(ext[f], k, he["n_entities"], he["n_buildable"])
            ok = rl == re_
            same[k] += ok
            if not ok and k not in first:
                if k in ("entities",):
                    al = np.frombuffer(rl, np.float32).reshape(-1, S.ENTITY_FLOATS)
                    ae = np.frombuffer(re_, np.float32).reshape(-1, S.ENTITY_FLOATS)
                    diff = sorted({S.ENTITY[j] for j in np.nonzero((al != ae).any(0))[0]}) if al.shape == ae.shape else "row count"
                elif k == "scalars":
                    al, ae = np.frombuffer(rl, np.float32), np.frombuffer(re_, np.float32)
                    diff = [(S.SCALAR[j] if j < len(S.SCALAR) else j, float(al[j]), float(ae[j])) for j in np.nonzero(al != ae)[0][:6]]
                elif k == "order_mask":
                    diff = [(S.ORDERS[j], rl[j], re_[j]) for j in range(len(S.ORDERS)) if rl[j] != re_[j]]
                else:
                    diff = f"{sum(x != y for x, y in zip(rl, re_))} bytes differ (live {len(rl)}, extracted {len(re_)})"
                first[k] = (f, diff)
    print("part: frames identical / compared, first difference")
    for k in ("header",) + tuple(FIELDS):
        print(f"  {k:15s} {same[k]:5d} / {len(both)}  {first.get(k, '')}")
    bad = [k for k in ("header",) + tuple(FIELDS) if same[k] != len(both)]
    print("IDENTICAL" if not bad and both else f"DIFFERS: {bad}")
    return 0 if not bad and both else 1


if __name__ == "__main__":
    sys.exit(main())
