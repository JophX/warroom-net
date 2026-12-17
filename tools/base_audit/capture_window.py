"""it12 capture-drop diagnosis (5 Nov): is the Capture Building upgrade a per-decision coin in the window where it
can be bought, so that fewer eligible decisions mean fewer captures?

Runs on a gate host (python, the gate tree's warroom.replay on sys.path; stdlib otherwise), one JSON line per game of a tag:
  orders     the bot's orders from the game's replay (work/rchon<g>_*.rep): its player's commands minus selection, team and
             bookkeeping messages (warroom.replay SELECTION, CREATE/SELECT/ADD_TEAM, NON_ACTIONS, ENABLE_RETALIATION_MODE).
             They equal res.jsonl's sent orders (game 101 of rb_wena01: 596 and 596, one per frame)
  t_barracks the bot's first Barracks finished (session.json sides[bot].built, seconds)
  cash       the bot's 30-s state samples (work/rchon<g>_*.session.json.samples.jsonl): t_low = the first sample at or after
             t_barracks with cash < 1000 (the upgrade's price), so the crossing lies in (t_low - 30, t_low]
  eligible   orders with t_barracks <= t < min(t_low, 300 s), before the capture order (n_elig, the coin count; n_elig_lo
             with the window ending at t_low - 30 s); n_window counts the same window without the capture cut
  capture    QUEUE_UPGRADE of the capture upgrade in the replay (id 2277: the first upgrade order before 80 shows in the
             samples), its time and its index among the eligible orders, and the upgrade (80) owned in any state sample
             (the look's definition)
  rally2s    rally orders overwritten by the same building's next rally within 2 s (the rally audit's R2: v7 34.7%, pros 15.9%)
usage (host): python capture_window.py --host LEVEL_DIR TREE [PROCS] [GMAX]      -> stdout JSON lines (games < GMAX)
      (PC):   python capture_window.py --tags TAG,TAG2 [--hosts hostc,hostd,hosta,hostb] [--gmax TAG=360] --out OUT.jsonl"""
import glob
import json
import os
import re
import sys

FPS = 60.0           # the trainer's logic frames per second (res.jsonl frames / quit_s)
CAPTURE = 80
CAPTURE_CMD = 2277   # the capture upgrade's id in a replay's QUEUE_UPGRADE
RP = None
PROCS = {"hostc": 4, "hostd": 4, "hostb": 10, "hosta": 24}     # spare capacity only (nproc - ours - normal-priority others)


def _init(tree):
    global RP
    sys.path.insert(0, tree)
    from warroom import replay as rp_
    RP = rp_


def one_game(rep):
    skip = RP.SELECTION | RP.CREATE_TEAM | RP.SELECT_TEAM | RP.ADD_TEAM | RP.NON_ACTIONS | {1097}
    m = re.match(r"rchon(\d+)_", os.path.basename(rep))
    sess, samp = rep[:-4] + ".session.json", rep[:-4] + ".session.json.samples.jsonl"
    if not m or not os.path.isfile(sess) or not os.path.isfile(samp):
        return None
    try:
        r = RP.read_replay(rep, allow_unfinished=True)
        s = json.load(open(sess))
        rows = [json.loads(ln) for ln in open(samp) if ln.strip()]
    except Exception:                               # a game still being written
        return None
    slot = next((x.index for x in r.slots if x.kind == "human" and "WarRoom" in (x.name or "")), None)
    if slot is None:
        return None
    pl = slot + 2                                   # the replay's player number of a slot (the Hard AI's slot 2 is player 4)
    bot = next((x for x in s.get("sides", []) if x.get("name") == "WarRoom Bot"), None)
    if bot is None:
        return None
    built = bot.get("built") or []
    tb = next((float(t) for n, t, _ in built if n == "AmericaBarracks"), None)
    mine = [x for x in rows if x.get("name") == "WarRoom Bot"]
    owned = [float(x["t"]) for x in mine if CAPTURE in (x.get("upgrades") or [])]
    t_low = None
    if tb is not None:
        t_low = next((float(x["t"]) for x in mine if float(x["t"]) >= tb and int(x.get("cash", 0)) < 1000), None)
    orders = [(c.frame / FPS, c.type, c.args) for c in r.commands if c.player == pl and c.type not in skip]
    ups = [(t, [v for k, v in a if k == RP.ARG_INT]) for t, ty, a in orders if ty == 1045]
    cap_t = next((t for t, ints in ups if CAPTURE_CMD in ints), None)
    cap_check = (cap_t is not None) == bool(owned)  # an order that never completed, or 80 without an order: False
    end = min(t_low if t_low is not None else 1e9, 300.0)
    win = [(t, ty) for t, ty, _ in orders if tb is not None and tb <= t < end]
    elig = [(t, ty) for t, ty in win if cap_t is None or t < cap_t]
    elig_lo = [(t, ty) for t, ty in elig if t < end - 30.0] if t_low is not None and t_low < 300 else elig
    idx = len(elig) if cap_t is not None and tb is not None and tb <= cap_t < end else None
    by = {}
    for _, ty in win:
        nm = RP.MSG.get(ty, str(ty))
        by[nm] = by.get(nm, 0) + 1
    # rally re-aims: a building's rally overwritten by its next rally within 2 s
    ral = [(t, next((v for k, v in a if k == RP.ARG_OBJ), None)) for t, ty, a in orders if ty == 1043]
    last, ow = {}, 0
    for t, b_ in ral:
        if b_ in last and t - last[b_] <= 2.0:
            ow += 1
        last[b_] = t
    return json.dumps({"game": int(m.group(1)), "t_barracks": tb, "t_low": t_low, "cash_at": [[x["t"], x.get("cash")] for x in mine[:12]],
                       "n_orders": len(orders), "n_window": len(win), "n_elig": len(elig), "n_elig_lo": len(elig_lo),
                       "capture_owned": bool(owned), "capture_owned_t": owned[0] if owned else None, "capture_order_t": cap_t,
                       "capture_in_window": idx is not None, "order_matches_owned": cap_check, "capture_idx": idx, "window_by_type": by,
                       "upgrade_orders": [[round(t, 1), ints] for t, ints in ups[:6]],
                       "rally": len(ral), "rally_over2s": ow})


def host(level_dir, tree, procs=1, gmax=10 ** 9):
    from multiprocessing import Pool
    reps = []
    for rep in sorted(glob.glob(os.path.join(level_dir, "work", "rchon*_*.rep"))):
        m = re.match(r"rchon(\d+)_", os.path.basename(rep))
        if m and int(m.group(1)) < gmax:
            reps.append(rep)
    with Pool(max(1, procs), initializer=_init, initargs=(tree,)) as pool:
        for line in pool.imap_unordered(one_game, reps, chunksize=2):
            if line:
                print(line, flush=True)


def pc(tags, hosts, out, gmax):
    import subprocess
    import threading
    me = open(os.path.abspath(__file__)).read()
    lock = threading.Lock()
    f = open(out, "w")

    def run(tag, h):
        d = f"/scratch/user/gate/{tag}/hard_nocheat_oil"
        cmd = (f"test -d {d} && T=$(ls -d /scratch/user/gate/trees/4e63e334* | head -1) && "
               f"nice -n 19 /scratch/user/venv/bin/python - --host {d} $T {PROCS.get(h, 2)} {gmax.get(tag, 10 ** 9)}")
        p = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", f"user@{h}.example.org", cmd],
                           input=me, capture_output=True, text=True, timeout=3600)
        n = 0
        with lock:
            for ln in p.stdout.splitlines():
                try:
                    j = json.loads(ln)
                except ValueError:
                    continue
                j.update(tag=tag, host=h)
                f.write(json.dumps(j) + "\n")
                n += 1
            f.flush()
            print(f"{tag} {h}: {n} games" + (f" (stderr: {p.stderr.strip()[-300:]})" if p.returncode else ""), flush=True)

    ts = [threading.Thread(target=run, args=(t, h)) for t in tags for h in hosts]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    f.close()


if __name__ == "__main__":
    a = sys.argv
    if "--host" in a:
        i = a.index("--host")
        host(a[i + 1], a[i + 2], int(a[i + 3]) if len(a) > i + 3 else 1, int(a[i + 4]) if len(a) > i + 4 else 10 ** 9)
    else:
        tags = a[a.index("--tags") + 1].split(",")
        hosts = a[a.index("--hosts") + 1].split(",") if "--hosts" in a else ["hostc", "hostd", "hosta", "hostb"]
        gmax = dict(x.split("=") for x in a[a.index("--gmax") + 1].split(",")) if "--gmax" in a else {}
        pc(tags, hosts, a[a.index("--out") + 1], {k: int(v) for k, v in gmax.items()})
