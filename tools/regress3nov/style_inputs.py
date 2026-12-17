"""regress3nov (3 Nov 2026), parity suspect 5 (docs/REGRESSION_3NOV.md): in play the style input is zeros (no style_games), which is
training's own "no style" case (StyleEncoder.forward multiplies by k > 0; 20% of training games had k = 0). The ablation arm ST gives
the bot, instead, the style of the player whose plan it plays, the way training gave it: the order logs (style.game_tokens, cached in
<folder>_style.npz) of up to K_MAX OTHER games of that player from the training folder (style.StyleBook). Deterministic: the first
K_MAX of those games by file name (training drew 1..K_MAX at random).
Writes, for every plan pick_plan can hand the bot on the map (map, side USA, opp USA, general USA, won), the input under its gid:
    style_inputs.npz: keys tok_<gid> (K_MAX, TOKENS, 3) int16 and k_<gid> (); the plans with no other game of their player are left out
usage: python style_inputs.py [--folder C:/WarRoomBot/data/x_uvu] [--map "!1v1 cxn 3 oils"] [--out style_inputs.npz]"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bot import imitate as I  # noqa: E402
from bot.style import K_MAX, TOKENS, StyleBook  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="C:/WarRoomBot/data/x_uvu")
    ap.add_argument("--map", default="!1v1 cxn 3 oils")
    ap.add_argument("--plans", default=I.PLANS)
    ap.add_argument("--out", default="style_inputs.npz")
    a = ap.parse_args()
    z = np.load(a.plans)
    ok = (z["map"] == a.map) & (z["side"] == "USA") & (z["won"] == 1) & (z["general"] == "USA")
    if (ok & (z["opp"] == "USA")).any():
        ok &= z["opp"] == "USA"
    book = StyleBook(a.folder, exclude_held_out=False)
    gi = I.game_index()
    out, rep = {}, []
    for i in np.nonzero(ok)[0]:
        gid, slot = str(z["gid"][i]), int(z["slot"][i])
        me = next((q for q in gi.get(gid, {}).get("players", []) if str(q.get("slot")) == str(slot)), {})
        pid = me.get("id")
        own = f"{gid}_{slot}.npz"
        others = sorted(g for g in book.games_of.get(pid, []) if g != own)[:K_MAX]
        rep.append((gid, str(z["name"][i]), pid, len(others)))
        if not others:
            continue
        tok = np.zeros((K_MAX, TOKENS, 3), np.int16)
        for j, g in enumerate(others):
            tok[j] = book.tokens[book.row[g]]
        out[f"tok_{gid}"], out[f"k_{gid}"] = tok, np.int64(len(others))
    np.savez_compressed(a.out, **out)
    for r in rep:
        print(*r)
    print(f"{int(ok.sum())} plans, {len(out) // 2} with a style ->", a.out)


if __name__ == "__main__":
    main()
