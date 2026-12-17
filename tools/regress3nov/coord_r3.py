"""regress3nov PC side (3 Nov 2026, docs/REGRESSION_3NOV.md): push the kit, install, start, queue the ablation arms on the hosts, report
and fetch. Every remote command is `ssh -x -o BatchMode=yes user@<host>.example.org '...' < /dev/null`; files go by `scp -o BatchMode=yes`.
usage:
  python coord_r3.py push HOST..            kit (in/ + tools/regress3nov) to HOST:/scratch/user/regress3nov/in
  python coord_r3.py install HOST [TREES]   install_r3.sh on HOST
  python coord_r3.py start HOST SLOTS       start_r3.sh
  python coord_r3.py queue WAVE             write the wave's jobs per host (arms in ARMS, placement in place()) and append them on the hosts
  python coord_r3.py status                 runner status + rows per host -> LOCAL/rows.json
  python coord_r3.py fetch                  results + r3 traces + session files per host -> LOCAL/hosts/<host>/
"""
import json
import os
import subprocess
import sys
import time

HOSTS = ("hosta", "hostb", "hostc", "hostd")
RHOME = "/scratch/user/regress3nov"
LOCAL = r"C:\WarRoomBot\v10games\regress3nov"
TOOLS = os.path.dirname(os.path.abspath(__file__))
KIT = [os.path.join(LOCAL, "in", f) for f in os.listdir(os.path.join(LOCAL, "in"))] if os.path.isdir(os.path.join(LOCAL, "in")) else []
KIT += [os.path.join(TOOLS, f) for f in ("r3_trace.py", "runner_r3.py", "report_r3.py", "install_r3.sh", "start_r3.sh", "cleanup_r3.sh", "hostcheck_r3.sh")]

S16E = [0, 1, 2, 3, 4, 5, 6, 7, 9, 14, 40, 55, 68, 76, 81, 89]       # 10 of the baseline's 20 Easy seeds + the demo's 8 "easy" seeds
S10 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 14]                                # the baseline seeds among them (exact reproduction)
S16H = [0, 1, 2, 3, 4, 5, 6, 7, 8, 17, 22, 25, 36, 47, 48, 92]       # baseline hard g0-8 + the demo's 8 hard_nocheat+oil seeds
EZ, HD = "easy_nocheat+oil", "hard_nocheat+oil"
# arm: tree, wrapper, flag set, level, seeds, env (bot/imitate.py ablation switches; unset = HEAD's behaviour)
ARMS = {
    1: {"A": ("A", False, "base", EZ, S10, {}),            # baseline code, no wrapper: reproduces p18base rows?
        "At": ("A", True, "base", EZ, S16E, {}),           # baseline code, trace wrapper (neutral?)
        "H": ("H", True, "head", EZ, S16E, {}),            # HEAD at the baseline's level: the code effect
        "HNP": ("H", True, "head_noplan", EZ, S16E, {}),   # parity 2: no borrowed plan (z_on 0, training's plan-free case)
        "Hd": ("H", True, "head", "easy", S16E, {}),       # HEAD at the demo's "easy" (cheats, no oil): the demo, and the level effect
        "B": ("A", True, "base", "easy", S16E, {})},       # baseline code at the demo's "easy"
    # wave 2: HEAD's tree, one input changed each (r3_trace.py switches), at the baseline's level; arm H is the control (but see wave 3:
    # tree H also lacks the terrain grid, so BT did not reproduce At)
    2: {"NR": ("H", True, "head", EZ, S16E, {"WARROOM_PLAN_REOPEN": "0"}),                 # parity 2: cancels reopen nothing
        "US": ("H", True, "head", EZ, S16E, {"WARROOM_PLAN_UPSYNC": "1"}),                 # efe648c undone: upgrades re-synced
        "MK": ("H", True, "head", EZ, S16E, {"WARROOM_PLAN_TRACK": "marks"}),              # prefix undone: the marks shown
        "BT": ("H", True, "head", EZ, S16E, {"WARROOM_PLAN_REOPEN": "0", "WARROOM_PLAN_UPSYNC": "1",
                                              "WARROOM_PLAN_TRACK": "marks"}),             # all three: tree_A's tracker in HEAD
        "ZK": ("H", True, "head", EZ, S16E, {"WARROOM_PLAN_TRACK": "zk"}),                 # training's literal z_k
        "NP": ("H", True, "head", EZ, S16E, {"WARROOM_PLAN_TRACK": "none"}),               # parity 3: no plan (--no-plan, z_on 0)
        "W0": ("H", True, "head", EZ, S16E, {"WARROOM_PLAY_WON": "0"}),                    # parity 4: won 0
        "CNT": ("H", True, "head", EZ, S16E, {"WARROOM_COUNTS_SCALE": f"{RHOME}/in/counts_factors.json"})},  # parity 1
    # wave 3: tree HT = tree H + tree_A's bot/terrain/1v1_cxn_3_oils.grid (untracked in git: HEAD's tree and the demo's tree had none,
    # so place_rules.Legal fell back to the observation's coarse planes). The wave 2 switches again on HT, the demo's level, and hard
    3: {"HT": ("HT", True, "head", EZ, S16E, {}),
        "BTT": ("HT", True, "head", EZ, S16E, {"WARROOM_PLAN_REOPEN": "0", "WARROOM_PLAN_UPSYNC": "1", "WARROOM_PLAN_TRACK": "marks"}),  # = At?
        "NRT": ("HT", True, "head", EZ, S16E, {"WARROOM_PLAN_REOPEN": "0"}),
        "UST": ("HT", True, "head", EZ, S16E, {"WARROOM_PLAN_UPSYNC": "1"}),
        "MKT": ("HT", True, "head", EZ, S16E, {"WARROOM_PLAN_TRACK": "marks"}),
        "ZKT": ("HT", True, "head", EZ, S16E, {"WARROOM_PLAN_TRACK": "zk"}),
        "NPT": ("HT", True, "head", EZ, S16E, {"WARROOM_PLAN_TRACK": "none"}),
        "W0T": ("HT", True, "head", EZ, S16E, {"WARROOM_PLAY_WON": "0"}),
        "CNTT": ("HT", True, "head", EZ, S16E, {"WARROOM_COUNTS_SCALE": f"{RHOME}/in/counts_factors.json"}),
        "HTd": ("HT", True, "head", "easy", S16E, {}),
        "Ah": ("A", True, "base", HD, S16H, {}),
        "Hh": ("H", True, "head", HD, S16H, {}),
        "HTh": ("HT", True, "head", HD, S16H, {})},
}
# wave 4: the demo's own 64 games (its 8 levels x its 8 seeds each, coord/demo.json) again, (a) HEAD with the one switch that recovered
# Easy in wave 2 (WARROOM_PLAN_UPSYNC=1: upgrade entries done as the game shows them), (b) the baseline code (tree_A). Arm "X:level".
DEMO_SETS = {"hard_nocheat+oil": [7, 17, 22, 25, 36, 47, 48, 92], "hard+oil": [5, 8, 26, 56, 57, 61, 77, 96], "hard": [23, 29, 34, 43, 46, 53, 54, 98],
             "easy": [9, 14, 40, 55, 68, 76, 81, 89], "easy+oil": [2, 27, 41, 42, 44, 51, 86, 95], "medium_nocheat+oil": [10, 19, 24, 37, 63, 72, 90, 97],
             "medium+oil": [0, 1, 3, 4, 6, 31, 35, 38], "medium": [11, 16, 20, 21, 49, 62, 64, 71]}
ARMS[4] = {**{f"USd:{lv}": ("H", True, "head", lv, s, {"WARROOM_PLAN_UPSYNC": "1"}) for lv, s in DEMO_SETS.items()},
           **{f"Ad:{lv}": ("A", True, "base", lv, s, {}) for lv, s in DEMO_SETS.items()}}
# wave 5: parity suspect 5 (play's style input is zeros): the plan's own player's style (WARROOM_STYLE_GAMES, style_inputs.py), on H and HT.
# 4 of the 16 seeds draw plan 3986392 (!kkk!), whose player has no other game: those play unchanged (a built-in control)
ARMS[5] = {"ST": ("H", True, "head", EZ, S16E, {"WARROOM_STYLE_GAMES": f"{RHOME}/in/style_inputs.npz"}),
           "STT": ("HT", True, "head", EZ, S16E, {"WARROOM_STYLE_GAMES": f"{RHOME}/in/style_inputs.npz"})}
# wave 6: does the switch that recovered Easy (US) also hold at Hard? Matched to Ah / Hh / HTh (S16H)
ARMS[6] = {"USh": ("H", True, "head", HD, S16H, {"WARROOM_PLAN_UPSYNC": "1"}),
           "USTh": ("HT", True, "head", HD, S16H, {"WARROOM_PLAN_UPSYNC": "1"})}
# wave 8 (3 Nov, the Opus parity worker's A/B): tree U = HEAD 96157c6, where 42b5194 made arm US the play default (F2-C reopen + the
# 31 Oct upgrade re-sync, PLAN_SYNC "all"). UUS = that default, no switch: the one-change control on the same code, and a check of
# 42b5194 against arm US (tree H + WARROOM_PLAN_UPSYNC). Each candidate changes one input. All three draw the same plan per seed
# (pick_plan, checked on trees H and U with both libraries: 4280508 x6, 3986392 x4, 4214155 x4, 3939234 x2)
ARMS[8] = {"UUS": ("U", True, "head", EZ, S16E, {}),
           "USY": ("U", True, "head", EZ, S16E, {"WARROOM_PLAN_SYNC": "player"}),                    # arm 1: only player upgrades close from state
           "UNL": ("U", True, "head", EZ, S16E, {"WARROOM_PLANS": f"{RHOME}/in/plans_net_ab.npz"})}  # arm 2: net-rule library, plans.npz's rows
# hosts with free slots when the wave was queued. Wave 8: hosta was 95% busy (another user's jobs at nice 0, load 141 on 128 threads),
# where our nice-19 games would only get what is left
WAVE_HOSTS = {5: ("hostc", "hostd"), 6: ("hosta", "hostc", "hostd"), 8: ("hostb", "hostc", "hostd")}
CAP = {"hosta": 80, "hostb": 26, "hostc": 11, "hostd": 11}       # runner slots per host (start_r3.sh)
# a wave's job split when queued, if not CAP. Wave 8 by measured speed (median wall of a full-length game in waves 1-6: hostc/hostd
# 160 s at 11 games, hostb 570 s at up to 26): hostb 14 at once, hostc and hostd 11 at once and 6 more as slots free
WAVE_CAP = {8: {"hostb": 14, "hostc": 17, "hostd": 17}}
# where the baseline (p18base, coord/p18.json) and the demo (p18demo, coord/demo.json) played each seed: same host for exact reproduction
BASE_HOST = {EZ: {g: ("hostb" if g <= 8 else "hostc" if g <= 13 else "hostd") for g in range(20)},
             HD: {g: ("hostb" if g <= 8 else "hostc" if g <= 14 else "hostd") for g in range(20)}}
DEMO_HOST = {"easy": {9: "hostb", 14: "hostc", 40: "hostb", 55: "hostd", 68: "hostb", 76: "hostb", 81: "hostc", 89: "hostd"},
             HD: {7: "hostd", 17: "hostb", 22: "hostd", 25: "hostc", 36: "hostb", 47: "hostc", 48: "hostc", 92: "hostb"}}
SPLIT_AT = {4: "hostc", 5: "hostc", 6: "hostd", 7: "hostd"}          # At g4-7 off hostb (its slots), a cross-host check against A


def place(arm, tree, flags, level, g):
    if tree == "A" and flags == "base" and level in BASE_HOST:
        if arm == "At" and g in SPLIT_AT:
            return SPLIT_AT[g]
        return BASE_HOST[level].get(g, "hosta")
    if arm in ("Hd", "Hh") and level in DEMO_HOST and g in DEMO_HOST[level] and g not in (68, 76):
        return DEMO_HOST[level][g]
    return "hosta"


def run(cmd, timeout=600, out=None):
    if out:
        with open(out, "wb") as f:
            return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.PIPE, timeout=timeout)
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)


def ssh(host, cmd, timeout=600, out=None):
    return run(["ssh", "-x", "-o", "BatchMode=yes", f"user@{host}.example.org", cmd], timeout, out)


def scp(host, files, dest):
    return run(["scp", "-q", "-o", "BatchMode=yes", *files, f"user@{host}.example.org:{dest}"], 900)


def jobs_of(wave):
    per = {h: [] for h in HOSTS}
    arms = ARMS[wave]
    keys = list(arms)
    longest = max(len(a[4]) for a in arms.values())
    for i in range(longest):                       # interleaved by seed index, so a slow host does not hold back one whole arm
        for arm in keys:
            tree, wrap, flags, level, seeds, env = arms[arm]
            if i < len(seeds):
                g = seeds[i]
                j = dict(item=arm.split(":")[0], level=level, g=g, tree=tree, wrap=wrap, flags=flags, env=env)
                if wave == 1:
                    h = place(arm, tree, flags, level, g)
                else:                              # games replay identically on every host (wave 1: A g6 hostb = At g6 hostd): by free slots
                    cap = WAVE_CAP.get(wave, CAP)
                    h = max(WAVE_HOSTS.get(wave, HOSTS), key=lambda x: (cap[x] - len(per[x])) / cap[x])
                per[h].append(j)
    return per


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    os.makedirs(LOCAL, exist_ok=True)
    if cmd == "push":
        for h in args:
            ssh(h, f"mkdir -p {RHOME}/in")
            r = scp(h, KIT, f"{RHOME}/in/")
            print(h, "push", r.returncode, r.stderr.strip()[:300])
    elif cmd == "install":
        h, trees = args[0], " ".join(args[1:])
        r = ssh(h, f"bash {RHOME}/in/install_r3.sh {trees}", 1800)
        print(r.stdout[-3000:], r.stderr[-1500:])
    elif cmd == "wrapper":                          # the wrapper (and its data) into the trees, without re-installing (games may be running:
        for h in (args or HOSTS):                   # copied beside, then renamed, so a game starting meanwhile reads one whole file)
            r = scp(h, [os.path.join(TOOLS, "r3_trace.py"), os.path.join(TOOLS, "style_check.py"), os.path.join(LOCAL, "an", "counts_factors.json"),
                        os.path.join(LOCAL, "an", "style_inputs.npz")], f"{RHOME}/in/")
            r2 = ssh(h, f"cd {RHOME} && for t in trees/*/; do cp in/r3_trace.py $t/r3_trace.py.new && mv $t/r3_trace.py.new $t/r3_trace.py; done "
                        f"&& md5sum in/r3_trace.py trees/*/r3_trace.py in/counts_factors.json in/style_inputs.npz")
            print(h, "wrapper", r.returncode, r2.stdout.strip().replace("\n", " | "), r2.stderr.strip()[:200])
    elif cmd == "start":
        r = ssh(args[0], f"bash {RHOME}/in/start_r3.sh {int(args[1])}")
        print(r.stdout, r.stderr[-500:])
    elif cmd == "queue":
        wave = int(args[0])
        per = jobs_of(wave)
        for h, js in per.items():
            print(h, len(js), "jobs:", " ".join(f"{j['item']}:{j['g']}" for j in js))
            if not js or "--dry" in args:
                continue
            fn = os.path.join(LOCAL, f"queue_w{wave}_{h}.jsonl")
            with open(fn, "w", newline="\n") as f:
                for j in js:
                    f.write(json.dumps(j) + "\n")
            r = scp(h, [fn], f"{RHOME}/in/")
            r2 = ssh(h, f"cat {RHOME}/in/{os.path.basename(fn)} >> {RHOME}/queue.jsonl && wc -l < {RHOME}/queue.jsonl")
            print("  ", h, "queued", r.returncode, r2.stdout.strip(), r2.stderr.strip()[:200])
    elif cmd == "status":
        allrows = {}
        for h in (args or HOSTS):
            r = ssh(h, f"/scratch/user/venv/bin/python {RHOME}/report.py", 120)
            try:
                d = json.loads(r.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                print(h, "no report", r.stderr[-300:])
                continue
            st = d.get("status") or {}
            print(f"{h}: slots {st.get('slots')} running {st.get('n_run')} pending {st.get('pending')} done {st.get('done')} "
                  f"failed {len(d['failed'])} reason {st.get('reason')!r} age {time.time() - st.get('t', 0):.0f}s")
            for ln in d.get("log", [])[-2:]:
                print("    ", ln[:160])
            allrows[h] = d
        json.dump(allrows, open(os.path.join(LOCAL, "rows.json"), "w"))
    elif cmd == "fetch":
        for h in (args or HOSTS):
            dst = os.path.join(LOCAL, "hosts", h)
            os.makedirs(dst, exist_ok=True)
            tgz = os.path.join(dst, "pull.tgz")
            r = ssh(h, f"cd {RHOME} && tar czf - --ignore-failed-read $(ls -d */results.jsonl */failed.jsonl */reps/*.json 2>/dev/null)", 900, out=tgz)
            import tarfile
            with tarfile.open(tgz) as tf:              # results and traces only: regular json/jsonl files, relative paths inside dst
                ms = [m for m in tf.getmembers() if m.isfile() and m.name.endswith((".json", ".jsonl"))
                      and not os.path.isabs(m.name) and ".." not in m.name.replace("\\", "/").split("/")]
                for m in ms:
                    p = os.path.join(dst, *m.name.split("/"))
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p, "wb") as fo:
                        fo.write(tf.extractfile(m).read())
            print(h, "fetch", r.returncode, os.path.getsize(tgz), len(ms), "files")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
