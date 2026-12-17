"""Independent command audit: the pro's game and the bot's game, each read from its own replay file by the same
parser, nothing from the model's log or from the labels (30 Oct: "I need to see, and know in later games as
well, that it's not missing links and alignment of commands... you are notorious for confirming your own bias").

    python -m bot.command_audit PRO_GID PRO_SLOT BOT_REPLAY BOT_SLOT [--orders t0_05.orders.json] [--until 180] [--out report.txt]

Three audits in one report:

A. ROUND TRIP, the bot's emitted orders against the commands the game executed (bot replay): of what the model
   emitted, how many reached the game as the same command (type, template, point within the click grid), how many were
   refused or rewritten, and any executed command the model never emitted.
B. STRICT SIMILARITY to the pro, three levels, side by side so the bias of each is visible:
     lenient  type + template within 1 s              (what the 30 Oct overfit report used)
     placed   + the same point within 30 map units    (about one building)
     exact    + the same point within the click grid  (about 4 map units)
   Every level is counted against ALL the pro's commands and against only those the bot's path can send (the gate-2
   verdict for the game, when its records are given with --gate).
C. THE LIST: every pro command of the first --until seconds next to the bot command it was matched with (or none),
   with the frame offset and the point error, so every number above can be checked by eye.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import extract as X, ladder  # noqa: E402
from bot.explain_film import WORLD  # noqa: E402
from warroom.replay import ARG_INT, ARG_LOC, read_replay  # noqa: E402

CLICK = 3000 / 512 / 2 * math.sqrt(2) + 0.05          # gate 2's click-grid worst case, in map units
PLACED = 30.0
TOL_S = 60                                            # 1 s
TEMPLATED = ("construct", "queue_unit", "queue_upgrade")


def commands(rep_path: str, slot: int, until: int) -> list[dict]:
    rep = read_replay(rep_path)
    occupied = [x.index for x in rep.slots if x.kind not in ("closed", "open")]
    player = X.SLOT_PLAYER + occupied.index(slot)
    out = []
    for d in X.decisions(rep):
        if d["player"] != player or d["frame"] > until * 60:
            continue
        loc = next((v for t, v in d["args"] if t == ARG_LOC), None)
        ints = [v for t, v in d["args"] if t == ARG_INT]
        out.append({"f": d["frame"], "type": d["type"], "loc": (loc[0], loc[1]) if loc else None,
                    "tmpl": ints[0] if d["type"] in TEMPLATED and ints else None, "n": len(d["units"])})
    return out


def executed_flags(emitted: list, bot: list) -> list:
    """For each emitted order (frame, type): did the game execute a command of that type within 4 frames? One command
    accounts for one order. The refused ones are what the model asked for and never got (the dispatcher's 'no units',
    'can't make' ...): the situation stays the same, so it asks again."""
    used, out = set(), []
    for f, typ in emitted:
        j = next((k for k, b in enumerate(bot) if k not in used and b["type"] == typ and 0 <= b["f"] - f <= 4), None)
        if j is not None:
            used.add(j)
        out.append(j is not None)
    return out


def best(p: dict, pool: list, used: set, level: str) -> int | None:
    pick, gap = None, TOL_S + 1
    for j, b in enumerate(pool):
        if j in used or b["type"] != p["type"] or abs(b["f"] - p["f"]) >= gap:
            continue
        if p["tmpl"] is not None and b["tmpl"] != p["tmpl"]:
            continue
        if level != "lenient" and p["loc"] is not None:
            if b["loc"] is None or math.dist(p["loc"], b["loc"]) > (PLACED if level == "placed" else CLICK):
                continue
        pick, gap = j, abs(b["f"] - p["f"])
    return pick


def match_all(pro: list, bot: list, level: str) -> list:
    used, out = set(), []
    for p in pro:
        j = best(p, bot, used, level)
        if j is not None:
            used.add(j)
        out.append(j)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pro_gid")
    ap.add_argument("pro_slot", type=int)
    ap.add_argument("bot_replay")
    ap.add_argument("bot_slot", type=int)
    ap.add_argument("--orders", default="")
    ap.add_argument("--until", type=int, default=180)
    ap.add_argument("--gate", default="", help="gate 2's <gid>_<slot>.out.jsonl for the pro game")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    tmp = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", f"audit_{a.pro_gid}.rep")
    with gzip.open(os.path.join(X.PRO_REPLAYS, a.pro_gid + ".rep.gz"), "rb") as fi, open(tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    try:
        pro = commands(tmp, a.pro_slot, a.until)
    finally:
        os.remove(tmp)
    bot = commands(a.bot_replay, a.bot_slot, a.until)
    W, H = WORLD["[RANK] Vendetta ZH v1"]
    lines = [f"COMMAND AUDIT: pro game {a.pro_gid} slot {a.pro_slot} vs {a.bot_replay} slot {a.bot_slot}, first {a.until} s",
             f"read from the two replay files with the same parser: pro {len(pro)} commands, bot {len(bot)} commands", ""]

    # the pro commands the bot's path cannot send (gate 2): by frame
    unsendable = set()
    if a.gate and os.path.isfile(a.gate):
        for ln in open(a.gate, encoding="utf-8"):
            r = json.loads(ln)
            if r["g"] == 2 and r["result"] not in ("sent", "rewritten"):
                unsendable.add(r["f"])
    for p in pro:
        p["unsendable"] = p["f"] in unsendable

    # A. round trip: emitted orders against executed commands
    if a.orders:
        em = json.load(open(a.orders))["bot"]
        used, hit, err, gone = set(), 0, [], []
        for f, typ, tm, x, y, nu, dl in em:
            j = next((k for k, b in enumerate(bot) if k not in used and b["type"] == typ and 0 <= b["f"] - f <= 4), None)
            if j is None:
                gone.append((f, typ, tm))
                continue
            used.add(j)
            hit += 1
            if bot[j]["loc"] is not None and x >= 0:
                err.append(math.dist(bot[j]["loc"], (x * W, y * H)))
        lines += [f"A. ROUND TRIP: the model emitted {len(em)} orders in this window; the game executed {hit} of them as a command of the same "
                  f"type within 4 frames ({hit / max(1, len(em)):.1%});",
                  f"   {len(gone)} emitted but not executed (refused or dropped), {len(bot) - len(used)} executed that no emitted order accounts for.",
                  ("   point error emitted -> executed: median %.1f, p90 %.1f map units (n=%d; gate 2 on pro labels: 2.1 / 3.1)"
                   % (np.median(err), np.percentile(err, 90), len(err))) if err else "",
                  "   not executed: " + ", ".join(f"{f / 60:.1f}s {t} {m[7:] if m else ''}".strip() for f, t, m in gone[:12]) + ("..." if len(gone) > 12 else ""), ""]

    # B. strict similarity, three levels, on all pro commands and on the sendable ones
    lines.append("B. SIMILARITY TO THE PRO (one-to-one matching, within 1 s):")
    lines.append(f"   {'level':8s} {'all pro commands':>22s} {'only those the bot path can send':>36s} {'build orders (construct/train/upgrade) all':>46s}")
    for level, what in (("lenient", "type+template"), ("placed", "+ point within 30 units"), ("exact", "+ point within the click grid")):
        h = match_all(pro, bot, level)
        sendable = [(p, x) for p, x in zip(pro, h) if not p["unsendable"]]
        bld = [(p, x) for p, x in zip(pro, h) if p["type"] in TEMPLATED]
        f = lambda xs: f"{sum(x is not None for _, x in xs)}/{len(xs)} = {sum(x is not None for _, x in xs) / max(1, len(xs)):.0%}"
        lines.append(f"   {level:8s} {f(list(zip(pro, h))):>22s} {f(sendable):>36s} {f(bld):>46s}   ({what})")
    lines.append("")

    # C. the list
    h = match_all(pro, bot, "placed")
    lines.append("C. EVERY PRO COMMAND AND ITS MATCH (level 'placed'); error = point distance in map units")
    lines.append(f"   {'pro frame':>9s} {'time':>6s} {'command':15s} {'template':>9s} {'pro point':>14s} | {'bot frame':>9s} {'offset':>7s} {'error':>6s}  note")
    for p, j in zip(pro, h):
        pt = f"{p['loc'][0]:6.0f},{p['loc'][1]:6.0f}" if p["loc"] else ""
        note = "bot path cannot send this (gate 2)" if p["unsendable"] else ""
        if j is None:
            lines.append(f"   {p['f']:9d} {p['f'] / 60:5.1f}s {p['type']:15s} {str(p['tmpl'] or ''):>9s} {pt:>14s} | {'-':>9s} {'':>7s} {'':>6s}  NO MATCH {note}")
        else:
            b = bot[j]
            e = f"{math.dist(p['loc'], b['loc']):.0f}" if p["loc"] and b["loc"] else ""
            lines.append(f"   {p['f']:9d} {p['f'] / 60:5.1f}s {p['type']:15s} {str(p['tmpl'] or ''):>9s} {pt:>14s} | {b['f']:9d} {b['f'] - p['f']:+7d} {e:>6s}  {note}")
    text = "\n".join(l for l in lines if l is not None)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
