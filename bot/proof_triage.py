"""Why an interface-proof game diverged (29 Oct): for each failing player-game of a results file, the orders our
dispatcher refused before the first difference and the last orders it sent before it, from the mode's own order log.

    python -m bot.proof_triage --results <results.jsonl> --work <work dir> [--mode exact]
"""
import argparse
import glob
import json
import os
from collections import Counter

from bot.interface_proof import MODES
from bot.imitate import OT
from warroom.replay import ADD_TEAM, CREATE_TEAM, SELECT_TEAM, SELECTION

NAME = {v: k for k, v in OT.items()}
CLEAR, REMOVE = 1003, 1004


SELECTION_FREE = {1043, 1044}                                # rally_point, buy_science
POWERS = {1040, 1041, 1042}                                  # power, at location, at object


def action_diffs(frames: list) -> list:
    """The frames where the player's orders and ours differ, an order being its message with the selection it acts
    on. Each side's selection is replayed from its own messages (the player selects on frames of its own, often
    deselects between orders; we select with each order), so only what reaches the game as an order is compared.
    Returns [(frame, real orders, our orders)]."""
    sel = {"real": [set(), {}], "ours": [set(), {}]}            # selection, hotkey groups

    def orders(side, msgs):
        s, teams = sel[side]
        out = []
        for m in msgs:
            t = m["t"]
            objs = [v[1] for v in m["a"] if v[0] == 3]
            if t in SELECTION:
                if t == CLEAR:
                    s.clear()
                elif t == REMOVE:
                    s.difference_update(objs)
                else:
                    if next((v[1] for v in m["a"] if v[0] == 2), 1):
                        s.clear()
                    s.update(objs)
            elif t in CREATE_TEAM:
                ids = set(objs) or set(s)
                for k in teams:
                    teams[k] -= ids
                teams[t - 1006] = ids
            elif t in SELECT_TEAM:
                s.clear(); s.update(teams.get(t - 1016, set()))
            elif t in ADD_TEAM:
                s.update(teams.get(t - 1026, set()))
            else:
                # (30 Oct) a rally point and a science name all they act on: the selection beside them changes nothing
                # and a power naming its source (the message's last object) ignores the selection too
                free = t in SELECTION_FREE or (t in POWERS and objs and objs[-1])
                out.append((t, json.dumps(m["a"]), () if free else tuple(sorted(s))))
        return out
    bad = []
    for fr in frames:
        real, ours = orders("real", fr["real"]), orders("ours", fr["ours"])
        if real != ours:
            bad.append((fr["f"], real, ours))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--mode", default="exact")
    ap.add_argument("--window", type=float, default=30.0, help="seconds before the first difference")
    a = ap.parse_args(argv)
    proof = MODES[a.mode]
    rows = [json.loads(l) for l in open(a.results, encoding="utf-8") if l.strip()]
    fails = [r for r in rows if (r.get(a.mode) or {}).get("first_diff_s") is not None]
    why = Counter()
    for r in fails:
        m = r[a.mode]
        fd = int(m["first_diff_s"] * 60)
        logs = glob.glob(os.path.join(a.work, "w*", f"{r['game']}_{r['slot']}.{proof}.out.jsonl"))
        if not logs:
            print(f"{r['game']}_{r['slot']}: no order log"); continue
        recs = [json.loads(l) for l in open(logs[0], encoding="utf-8") if '"g": 2' in l]
        before = [x for x in recs if fd - a.window * 60 <= x["f"] <= fd]
        refused = [x for x in before if x["result"] not in ("sent", "rewritten")]
        print(f"{r['game']}_{r['slot']}  differs {m['first_diff_s']} s: {m['what']} {m.get('template') or ''} {m.get('detail') or ''}")
        for x in refused:
            print(f"    REFUSED {x['f'] / 60:7.1f} s  {NAME.get(x['type'], x['type'])}: {x['result']}  {x.get('why', '')}")
            why[(NAME.get(x["type"], x["type"]), x["result"])] += 1
        for x in before[-4:]:
            print(f"    last    {x['f'] / 60:7.1f} s  {NAME.get(x['type'], x['type'])}: {x['result']}" + (f" moved {x['moved']}" if x.get("moved", -1) >= 0 else ""))
        # the player's recorded messages vs ours (engine WARROOM_GATE_DIFF): the orders that differ, each with the
        # selection it acts on, the first one in the game and the last 3 before the first difference
        dpath = logs[0].replace(".out.jsonl", ".diff.jsonl")
        if os.path.exists(dpath):
            frames = [json.loads(l) for l in open(dpath, encoding="utf-8") if l.strip()]
            bad = action_diffs(frames)
            near = [d for d in bad if fd - a.window * 60 <= d[0] <= fd]
            print(f"    orders that differ from the player's: {len(bad)} in the game, {len(near)} in the window")
            for f, real, ours in ([bad[0]] if bad and bad[0] not in near else []) + near[-3:]:
                print(f"    DIFF    {f / 60:7.1f} s  real {real}")
                print(f"                       ours {ours}")
            if near:
                why[("order differs", "")] += 1
                refused = refused or ["order differs"]
        if not refused:
            why[("nothing refused", "")] += 1
    print(f"\n{len(fails)} of {len(rows)} diverged ({a.mode}); refusals in the {a.window:.0f} s before:", why.most_common(15))


if __name__ == "__main__":
    main()
