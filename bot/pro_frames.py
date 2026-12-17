"""What the pro did: real frames of the top players' moments the Decision Explorer cites (30 Oct).

    python -m bot.pro_frames C:\\WarRoomBot\\watch\\watch_20261029_105000

For every decision of an explained game whose "who it is imitating" card is a pro who gave the same order, the pro's
own game is replayed and that moment filmed: the pro's screen at their order and 1.5 s later, camera on their click
(or their units). Grouped by pro game, so each pro replay is played once whatever the number of moments taken from it.
Runs in the background at idle priority after an explorer is built (bot/watch.py); the page then shows a third
picture, "what the pro did". Writes frames/p<k>.jpg and adds pro_shot / pro_row to explain.json, then rebuilds the page.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import extract as X, ladder  # noqa: E402
from bot.explain_film import AFTER, HALF, WORLD, capture  # noqa: E402
from bot.explain_game import DATA, build_page  # noqa: E402

MAP = "[RANK] Vendetta ZH v1"


def camera(gid: str, who: str, frame: int) -> tuple[float, float] | None:
    """Where to look at the pro's order: their click, else the units they ordered (world units)."""
    W, H = WORLD[MAP]
    game = json.load(open(X.INDEX, encoding="utf-8"))["games"].get(gid, {})
    slot = next((p.get("slot") for p in game.get("players", []) if p.get("name") == who), None)
    f = os.path.join(DATA, f"{gid}_{slot}.npz")
    if slot is None or not os.path.isfile(f):
        return None
    d = np.load(f)
    r = int(np.argmin(np.abs(d["frame"] - frame)))
    if d["x"][r] > -0.5:
        return float(d["x"][r]) * W, float(d["y"][r]) * H
    off = int(np.sum(d["ent_n"][:r]))
    u = [x for x in d["units"][r] if 0 <= x < d["ent_n"][r]]
    if not u:
        return None
    E = X.S.ENTITY.index
    ent = d["ent"][off:off + d["ent_n"][r]].astype(np.float32)
    return float(ent[u, E("x")].mean()) * W, float(ent[u, E("y")].mean()) * H


def main(run: str, only: set | None = None) -> int:
    from PIL import Image
    try:                                     # idle priority: the trainer it starts inherits it (keeps the PC usable)
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception:
        pass
    path = os.path.join(run, "explain.json")
    D = json.load(open(path, encoding="utf-8"))
    ds = D["decisions"]
    # the moments to film: each decision's nearest pro who gave the same order
    want = defaultdict(list)                 # gid -> [(frame, decision index, who)]
    for i, d in enumerate(ds):
        p = next((p for p in d.get("prec", []) if p.get("same")), None)
        if p:                                # (explorers built before 30 Oct kept only t, to 0.1 s: within 6 frames)
            want[p["game"]].append((int(p.get("frame", round(p["t"] * 60))), i, p["who"]))
    if not want:
        print("no decision has a pro who gave the same order: nothing to film")
        return 0
    fdir = os.path.join(run, "frames")
    os.makedirs(fdir, exist_ok=True)
    n_done = 0
    from bot import jobs
    for gi, (g, items) in enumerate(sorted(want.items())):
        jobs.update("pro_frames", "Filming what the pros did (one pro game at a time)", gi, len(want), "games")
        if only and g not in only:
            continue
        src =os.path.join(X.PRO_REPLAYS, g + ".rep.gz")
        if not os.path.isfile(src):
            continue
        rep_name = f"pro_{g}.rep"
        dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", rep_name)
        with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        # one shot per distinct moment, at least 2 frames apart (the capture's rule)
        moments, last = [], -10
        for fr, i, who in sorted(items):
            if fr >= last + 2:
                cam = camera(g, who, fr)
                if cam is not None:
                    moments.append((fr, cam, [i]))
                    last = fr
            elif moments:
                moments[-1][2].append(i)
        if not moments:
            continue
        # one pass films both pictures of every moment: at the order and AFTER frames later (shared shots kept once)
        shots = sorted({(m[0], m[1]) for m in moments} | {(m[0] + AFTER, m[1]) for m in moments})
        keep_s, last = [], -10
        for f, c in shots:
            if f >= last + 2:
                keep_s.append((f, c))
                last = f
        files = capture(run, f"pro_{g}", [f for f, _ in keep_s], [c for _, c in keep_s], "warroom\\" + rep_name)
        os.remove(dst)
        by_f = {f: files[k] for k, (f, _) in enumerate(keep_s) if k < len(files)}
        near = lambda f: by_f.get(f) or next((by_f[x] for x in sorted(by_f, key=lambda x: abs(x - f)) if abs(x - f) < 2), None)
        at = [near(m[0]) for m in moments]
        later = [near(m[0] + AFTER) for m in moments]
        for k, (fr, cam, idxs) in enumerate(moments):
            if k >= len(at) or at[k] is None:
                continue
            a = Image.open(at[k]).convert("RGB").resize(HALF, Image.LANCZOS)
            b = Image.open(later[k]).convert("RGB").resize(HALF, Image.LANCZOS) if k < len(later) and later[k] else a
            sheet = Image.new("RGB", (2 * HALF[0], HALF[1]))
            sheet.paste(a, (0, 0))
            sheet.paste(b, (HALF[0], 0))
            name = f"frames/p{g}_{fr}.jpg"
            sheet.save(os.path.join(run, name), quality=72)
            for i in idxs:
                ds[i]["pro_shot"], ds[i]["pro_row"], ds[i]["pro_rows"] = name, 0, 1
            n_done += 1
        shutil.rmtree(os.path.join(run, f"raw_pro_{g}"), ignore_errors=True)
        json.dump(D, open(path, "w", encoding="utf-8"))
        print(f"pro game {g}: {len(moments)} moments filmed ({n_done} so far)", flush=True)
    jobs.finish("pro_frames")
    print(f"pro frames: {n_done} moments from {len(want)} pro games -> {build_page(run)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], set(sys.argv[2:]) or None))     # extra args: only these pro games (tests)
