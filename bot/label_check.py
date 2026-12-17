"""Label check (30 Oct): are the training labels the units the game really commanded?

    python -m bot.label_check --games 20 --parallel 6 [--ids GID_SLOT,...] [--data DIR] [--out FILE]

Each player-game's replay is played as it is (gate_engine "ref") with WARROOM_GROUP_LOG on: the game writes, for every
order message, the group it applies the order to (GameLogic::logicMessageDispatcher builds it from the player's
selection; members in the group's order). Each training row is matched to its message (same frame, same order type,
in message order) and its units compared with that group:
  same       the label's units are the group
  missing    the game commanded units the label lacks (beyond MAX_UNITS, or not in the observation's rows)
  extra      the label has units the game did not command
  no_group   the game applied the order to nobody (empty or foreign selection), the label has units
Order types that do not use the selection (buy_science) are not counted. The interface proof can only show a label fault
when it changes the game; this check reads every row.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NO_SELECTION = {"buy_science", "noop"}


def read_groups(path: str, player: int) -> dict:
    """(frame, order name) -> [group id lists, in message order] for this player's order messages."""
    from bot.extract import TYPE
    out = defaultdict(list)
    if not os.path.isfile(path):
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = line.split()
        if len(parts) < 3 or int(parts[1]) != player:
            continue
        name = TYPE.get(int(parts[2]))
        if name is None:
            continue
        ids = [int(x) for x in parts[3].split(",") if x] if len(parts) > 3 else []
        out[(int(parts[0]), name)].append(ids)
    return out


def one(npz: str, work: str) -> dict:
    from bot import gate_engine as G, obs_spec as S
    from bot.imitate import units_of
    gid, slot = os.path.basename(npz)[:-4].split("_")
    os.makedirs(work, exist_ok=True)
    log = os.path.join(work, f"{gid}_{slot}.groups.txt")
    if os.path.isfile(log):
        os.remove(log)
    os.environ["WARROOM_GROUP_LOG"] = log
    t0 = time.time()
    res = {"game": gid, "slot": slot}
    try:
        ref = G.one_game(npz, work, proof="ref")
        if "skipped" in ref:
            return {**res, "skipped": ref["skipped"]}
        if os.path.isfile(ref.get("state") or ""):
            os.remove(ref["state"])
        d = np.load(npz, allow_pickle=True)
        player = int(d["player"])
        groups = read_groups(log, player)
        units = units_of(d)
        off = np.concatenate([[0], np.cumsum(d["ent_n"])])
        used = Counter()
        cnt, ex = Counter(), defaultdict(list)
        for i, (f, t) in enumerate(zip(d["frame"], d["type"])):
            name = S.ORDERS[int(t)]
            if name in NO_SELECTION:
                continue
            k = (int(f), name)
            occ = used[k]
            used[k] += 1
            if occ >= len(groups.get(k, [])):
                cnt["no_message"] += 1
                ex["no_message"].append((int(f), name))
                continue
            game = groups[k][occ]
            row_ids = d["ids"][off[i]:off[i + 1]]
            label = [int(row_ids[r]) for r in units[i] if r >= 0]
            g, l = set(game), set(label)
            if g == l:
                kind = "same"
            elif not g:
                kind = "no_group"
            elif g - l and not l - g:
                kind = "missing_cap" if len(label) >= S.MAX_UNITS else "missing"
            else:
                kind = "extra" if not g - l else "different"
            cnt[kind] += 1
            cnt[f"{kind}:{name}"] += 1
            if kind != "same" and len(ex[kind]) < 6:
                ex[kind].append({"f": int(f), "type": name, "game": game, "label": label,
                                 "not_in_obs": sorted(set(game) - set(int(x) for x in row_ids))})
        res.update({"rows": int(sum(v for k, v in cnt.items() if ":" not in k)), "counts": dict(cnt), "examples": dict(ex)})
    except Exception as e:                                          # one bad game must not stop the batch
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    res["seconds"] = round(time.time() - t0, 1)
    return res


def summary(path: str):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    tot = Counter()
    for r in rows:
        tot.update(r.get("counts", {}))
    n = sum(v for k, v in tot.items() if ":" not in k)
    print(f"{len(rows)} player-games, {n} order rows that use a selection")
    for k in ("same", "missing", "missing_cap", "extra", "different", "no_group", "no_message"):
        print(f"  {k:12s} {tot[k]:6d}  {tot[k] / max(1, n):6.2%}")
    print("  by order type (not 'same'):", sorted(((k, v) for k, v in tot.items() if ":" in k and not k.startswith("same:")),
                                               key=lambda kv: -kv[1])[:15])


def main(argv=None):
    from bot import jobs
    from bot.interface_proof import pick
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--maps", default="all")
    ap.add_argument("--ids", default="")
    ap.add_argument("--data", default=os.environ.get("WARROOM_DATA", r"C:\WarRoomBot\data\all_maps_v4"))
    ap.add_argument("--work", default=r"C:\WarRoomBot\eval\labels")
    ap.add_argument("--out", default="")
    ap.add_argument("--summary", default="")
    a = ap.parse_args(argv)
    if a.summary:
        return summary(a.summary)
    files = [os.path.join(a.data, i + ".npz") for i in a.ids.split(",")] if a.ids else pick(a.data, a.games, a.maps, 0)
    out = a.out or os.path.join(a.work, "label_check.jsonl")
    os.makedirs(a.work, exist_ok=True)
    done = set()
    if os.path.isfile(out):
        done = {(r["game"], r["slot"]) for r in map(json.loads, open(out, encoding="utf-8")) if r}
    todo = [f for f in files if tuple(os.path.basename(f)[:-4].split("_")) not in done]
    print(f"{len(files)} player-games ({len(todo)} to run)", flush=True)
    with ProcessPoolExecutor(a.parallel) as ex, open(out, "a", encoding="utf-8") as fo:
        futs = {ex.submit(one, f, os.path.join(a.work, f"w{k % a.parallel}")): f for k, f in enumerate(todo)}
        for n, fu in enumerate(as_completed(futs)):
            r = fu.result()
            fo.write(json.dumps(r, default=str) + "\n")
            fo.flush()
            c = r.get("counts", {})
            print(f"[{n + 1}/{len(todo)}] {r['game']}_{r['slot']}: {r.get('rows')} rows, same {c.get('same', 0)} "
                  f"{r.get('skipped') or r.get('error') or ''} [{r['seconds']} s]", flush=True)
            jobs.update("labels", "Label check: training labels vs the game's own groups", n + 1, len(todo), "games")
    jobs.finish("labels")
    summary(out)


if __name__ == "__main__":
    main()
