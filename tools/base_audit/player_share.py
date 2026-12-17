"""Q4: per-player share of the trained decisions, per stage, before and after the trained-seat player cap (bot/dataset.seat_weights,
as --player-cap applies it), and per-map share. usage: python player_share.py [CAP]"""
import json, os, sys, collections
sys.path.insert(0, os.environ.get("WARROOM_TREE", r"C:\Users\you\WarRoom_v7_retrain"))
os.environ.setdefault("WARROOM_LOAD_PROCS", "0")
E1X = os.environ.get("WARROOM_E1X", r"C:\WarRoomBot\data\x_stage1_e1x\out")
cap = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
from bot import dataset
man = json.load(open(os.path.join(E1X, "DATA_MANIFEST.json")))["files"]
idx = json.load(open(os.environ.get("WARROOM_INDEX", r"C:\WarRoomBot\wrdata\builds\index.json")))
games = idx.get("games", idx)
for st in (1, 2, 3):
    tr = {k: v for k, v in man.items() if v["split"] == "train" and st in v["stages"] }
    try:
        w = {os.path.basename(f): x for f, x in dataset.seat_weights(E1X, [os.path.join(E1X, k) for k in tr], cap).items()}
    except Exception as e:      # signature differs: fall back to uniform
        print("seat_weights:", repr(e)[:200]); w = {}
    for lab, ww in (("uniform", {}), (f"cap {cap}", w)):
        dec = collections.Counter(); tot = 0.0
        for k, v in tr.items():
            x = v["decisions"] * (float(ww[k]) if ww else 1.0)
            dec[v["player"]] += x; tot += x
        top = dec.most_common(5)
        eff = 1.0 / sum((c / tot) ** 2 for c in dec.values())
        print(f"stage {st} {lab}: files {len(tr)}, players {len(dec)}, top-5 decision shares {[round(c / tot, 4) for _, c in top]}, effective players {eff:.0f}")
    mp = collections.Counter()
    for k, v in tr.items():
        g = games.get(v["gid"], {})
        mp[g.get("map", "?")] += v["decisions"]
    s = sum(mp.values())
    print(f"   maps (decision share): {[(m, round(c / s, 3)) for m, c in mp.most_common(6)]}")
