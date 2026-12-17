"""Test the audit before trusting it: it must pass real top players' games and flag games known to be bad.

    python -m bot.validate_audit

Good games: every player-game in the extracted Vendetta set (top players, first 4:30, observed at each decision).
Bad game: the 28 Oct spar game (bot USA abandoned a Power Plant at 73% and started three Supply Centers), its
bot's observations re-simulated from the replay every 2 s (-wrextract -wrextractslot 1 -wrextractevery 120).
"""
from __future__ import annotations

import glob
import json
import os
import struct
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, obs_spec as S  # noqa: E402
from bot.eval_opening import audit, frames_npz, reference, verdict  # noqa: E402

GOOD = r"D:\WarRoomEngine\bot\data\Vendetta_ZH_v1_270s"
BAD = [r"D:\WarRoomEngine\bot\tmp\spar_obs2.bin"]
E = S.ENTITY.index
OFF = S.offsets()


def frames_bin(path):
    b = open(path, "rb").read()
    ch = OFF["actions"]
    for i in range(len(b) // ch):
        c = b[i * ch:(i + 1) * ch]
        f, n = struct.unpack_from("<I", c, 16)[0], struct.unpack_from("<I", c, 28)[0]
        ent = np.frombuffer(c, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(-1, S.ENTITY_FLOATS)[:n]
        yield f, ent, np.frombuffer(c, np.uint32, S.MAX_ENTITIES, OFF["ids"])[:n]


def main():
    names = B.templates()
    files = sorted(glob.glob(os.path.join(GOOD, "*.npz")))
    # held-out test: the reference comes from half the games, the verdict is taken on the other half
    every = []
    for p in files:
        d = np.load(p)
        every.append((int(os.path.basename(p).split("_")[0]) % 2, int(d["scalars"][0][S.SCALAR.index("faction")]),
                      os.path.basename(p), str(d["side"]), audit(frames_npz(d), names)))
    tested, alarms, examples, per, hist = 0, 0, [], {}, {}
    for fac in sorted({e[1] for e in every}):
        ref = reference([e[4] for e in every if e[1] == fac and e[0] == 0])
        for half, f_, name, side, a in every:
            if f_ != fac or half != 1:
                continue
            tested += 1
            v = verdict(a, ref)
            if v:
                alarms += 1
                examples.append((name, side, v[:2]))
            per.setdefault(side, [0, 0])
            per[side][0] += 1
            per[side][1] += bool(v)
            hist.setdefault(side, Counter())[(len(v), sum("unfinished" in x for x in v))] += 1
    print(f"GOOD (held out): {tested} top-player games; false alarms {alarms} ({alarms / max(1, tested):.1%})")
    print('    by faction:', {k: f'{v[1]}/{v[0]}' for k, v in per.items()})
    print("    (findings, of which abandoned) per held-out game:", {k: sorted(v.items()) for k, v in hist.items()})
    for e in examples[:10]:
        print("   ", e)
    ref = reference([e[4] for e in every if e[1] == 2])
    for path in BAD:
        v = verdict(audit(frames_bin(path), names), ref)
        print(f"BAD: {os.path.basename(path)}: " + ("; ".join(v) if v else "NOT FLAGGED"))


if __name__ == "__main__":
    sys.exit(main())
