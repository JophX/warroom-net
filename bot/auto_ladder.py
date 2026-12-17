"""Plan v2 P2: a pass's checkpoint plays the quick check on hosta; the result joins the run's curve.

    python -m bot.auto_ladder <run folder>\\pass_N.pt [--games 12]
    python -m bot.auto_ladder --curve <run folder>

Fixed test set, quick check (scope since 30 Oct): vanilla USA v vanilla USA on 3 oils, 12 games a level, both starts, fixed
seeds, T 0.8, no plan, 40-minute limit. Started by training (--ladder-every); it never holds training up.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import tarfile
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import jobs  # noqa: E402

HOST = "user@compute-host.example.org"
ROOT = "/scratch/user/auto_ladder"
# the copy without the map's scripts (bot/make_test_map.py): on the real map the stock AI does nothing
THREE_OILS = r"UserData\Maps\!1v1 cxn 3 oils test\!1v1 cxn 3 oils test.map"
REPLAYS = r"C:\WarRoomBot\Trainer\UserData\Replays\warroom"
# gate preflight. Verified read-only over ssh 3 Nov (md5 of e1u = 7890b236...): the gate kit that really holds e1u + the base .big files on hosta is
# /scratch/user/v10games (lean/WarRoomTrainer_e1u.exe, preflight.py, preflight_manifest.json); base archives are /scratch/user/GeneralsBase.
# rl/speed_w/lean has NO e1u on hosta or hostd (only hostc), so it is not used here.
# FIXME(deploy): /scratch/user/wr/bot (the --code-dir below) has no preflight.py, and v10games/preflight_manifest.json (md5 77486b92...) differs from
# the repo's bot/preflight_manifest.json (3878695d...). Deploy the current bot/ to GATE_TREE and re-verify before relying on this gate.
GATE_LEAN, GATE_EXE, GATE_BASE = "/scratch/user/v10games/lean", "WarRoomTrainer_e1u.exe", "/scratch/user/GeneralsBase"
GATE_PF, GATE_MANIFEST, GATE_TREE = "/scratch/user/v10games/preflight.py", "/scratch/user/v10games/preflight_manifest.json", "/scratch/user/wr"
PREFLIGHT_SH = ('nice -n 19 /scratch/user/venv/bin/python {pf} --lean {lean} --exe {exe} --role play --base {base} --prefix "$WINEPREFIX" --code-ref {remote}/code_ref.json '
                '--manifest {manifest} --code-dir {tree}/bot > {remote}/preflight.log 2>&1 < /dev/null || {{ grep -E "^(FAIL|PREFLIGHT)" {remote}/preflight.log > {remote}/REFUSED; exit 78; }}; ')
QUIET = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def ssh(cmd: str, timeout: int = 40) -> str:
    return subprocess.run(["ssh", "-x", HOST, cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
                          creationflags=QUIET, check=True).stdout


def scp(src: str, dst: str, timeout: int = 600) -> None:
    subprocess.run(["scp", "-q", src, dst], stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, creationflags=QUIET, check=True)


def fetch_dir(remote: str, local: str, timeout: int = 600) -> None:
    """A folder of replays, compressed on the way: 24 games are 191 MB raw, which timed out over the link, and 7 MB compressed."""
    tmp = local.rstrip("\/") + ".tgz"
    with open(tmp, "wb") as f:
        subprocess.run(["ssh", "-x", HOST, f"tar cz -C {remote} ."], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.PIPE, timeout=timeout,
                       creationflags=QUIET, check=True)
    with tarfile.open(tmp) as t:
        t.extractall(local)
    os.remove(tmp)


def retry(fn, *a, tries: int = 10, wait: int = 60):
    """hosta is a shared server and the link sometimes drops."""
    for k in range(tries):
        try:
            return fn(*a)
        except (subprocess.SubprocessError, OSError) as e:
            print("retry:", type(e).__name__, flush=True)
            if k == tries - 1:
                raise
            time.sleep(wait)


def summarise(rows: list, name: str) -> dict:
    failed = sum(not r["length_s"] for r in rows)       # the game never ran: not a result for either side
    rows = [r for r in rows if r["length_s"]]
    out = {"checkpoint": name, "games": len(rows), "failed_starts": failed}
    for level in sorted({r["level"] for r in rows}):
        g = [r for r in rows if r["level"] == level]
        out[level] = {"won": sum(r["won"] is True for r in g), "lost": sum(r["won"] is False for r in g), "none": sum(r["won"] is None for r in g),
                      "war_factory": sum(any("WarFactory" in b for b in r.get("built", [])) for r in g),
                      "buildings_destroyed_median": statistics.median(r["buildings_destroyed"] or 0 for r in g),
                      "money_median": statistics.median(r["money_earned"] or 0 for r in g),
                      "units_destroyed_median": statistics.median(r["units_destroyed"] or 0 for r in g),
                      "length_median_s": statistics.median(r["length_s"] or 0 for r in g)}
    return out


def curve(folder: str) -> None:
    p = os.path.join(folder, "ladder_curve.jsonl")
    for r in map(json.loads, open(p, encoding="utf-8")) if os.path.isfile(p) else []:
        print(r["checkpoint"], " ".join(f"{k}: {r[k]['won']}/{r[k]['lost']}/{r[k]['none']} wf {r[k]['war_factory']} destroyed {r[k]['buildings_destroyed_median']}"
                                        for k in r if isinstance(r[k], dict)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.auto_ladder")
    ap.add_argument("checkpoint", nargs="?", default="")
    ap.add_argument("--curve", default="")
    ap.add_argument("--games", type=int, default=12, help="per level")
    ap.add_argument("--map", default=THREE_OILS)
    ap.add_argument("--map-name", default="!1v1 cxn 3 oils", help="the map the model is told it is on; empty: the map's own name")
    ap.add_argument("--opponent", default="FactionAmerica", help="the AI's side; empty: all three in turn")
    ap.add_argument("--levels", default="easy,easy+oil,medium_nocheat+oil,medium,medium+oil,hard_nocheat+oil,hard,hard+oil")
    ap.add_argument("--tag", default="", help="kept apart from other test sets of the same checkpoint")
    ap.add_argument("--parallel", type=int, default=20, help="games at once on hosta, per ladder")
    ap.add_argument("--upgrade-mask", action="store_true", help="upgrades only as the game's buttons allow")
    ap.add_argument("--power-lock", action="store_true", help="powers only once the upgrade the game requires is done")
    ap.add_argument("--button-rules", action="store_true", help="makers, rally buildings, cancels and power targets as the game's buttons allow")
    ap.add_argument("--seed-offset", type=int, default=100, help="fresh seeds for a gate, apart from the quick checks")
    a = ap.parse_args(argv)
    if a.curve:
        curve(a.curve)
        return 0
    folder, base = os.path.split(os.path.abspath(a.checkpoint))
    run, name = os.path.basename(folder), base[:-3] + a.tag
    remote = f"{ROOT}/{run}/{name}"
    job = f"ladder_{run}_{name}"
    total = len(a.levels.split(",")) * a.games
    jobs.update(job, f"ladder {run} {name}: copying to hosta", 0, total, "games")
    retry(ssh, f"mkdir -p {remote}")
    retry(scp, a.checkpoint, f"{HOST}:{remote}/model.pt")
    # run preflight (3 Nov): the PC's bot/*.py md5s go next to the gate; run.sh checks engine e1u, game data, base archives, prefix and code first and refuses (REFUSED file, exit 78)
    ref = os.path.join(folder, "code_ref.json")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "preflight.py"), "--write-code-ref", ref], check=True, stdin=subprocess.DEVNULL)
    retry(scp, ref, f"{HOST}:{remote}/code_ref.json")
    # all of it runs on hosta under nice 19 and needs no connection once started; the game folders go when it is done
    script = (f'eval "$(sed -n 1p /scratch/user/run_m.sh)"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; cd /scratch/user/wr; export WINEPREFIX=/scratch/user/.wine90 DISPLAY=:90; '
              + PREFLIGHT_SH.format(remote=remote, lean=GATE_LEAN, exe=GATE_EXE, base=GATE_BASE, pf=GATE_PF, manifest=GATE_MANIFEST, tree=GATE_TREE) + f'(while sleep 60; do find /scratch/user/UserData/CrashDumps -name *.dmp -mmin +1 -delete; done) & DP=$!; sleep 2; '
              f"nice -n 19 /scratch/user/venv/bin/python -m bot.refusal_count --model {remote}/model.pt --games {a.games} --levels {a.levels} "
              f"--map '{a.map}' --map-name '{a.map_name}' --opponent '{a.opponent}' --minutes 40 --temperature 0.8 --seed-offset {a.seed_offset} --parallel {a.parallel} --work {remote}/work --out {remote}/games.jsonl > {remote}/log 2>&1; "
              f"mkdir -p {remote}/reps; cp {remote}/work/*.rep {remote}/work/*.session.json {remote}/reps/; rm -rf {remote}/work {remote}/model.pt; kill $DP; touch {remote}/DONE")
    script = script.replace(chr(13), "")     # never a CR in run.sh: sh on the host would fail on it
    retry(ssh, f"cat > {remote}/run.sh << 'EOF_RUN'\n{script}\nEOF_RUN\nnohup sh {remote}/run.sh > /dev/null 2>&1 < /dev/null &")
    t0 = time.time()
    while time.time() - t0 < 4 * 3600:
        time.sleep(60)
        try:
            state = ssh(f"wc -l < {remote}/games.jsonl 2>/dev/null; ls {remote}/DONE 2>/dev/null").split()
        except (subprocess.SubprocessError, OSError):
            continue
        done = int(state[0]) if state and state[0].isdigit() else 0
        jobs.update(job, f"ladder {run} {name}: games on hosta", done, total, "games")
        if any(x.endswith("DONE") for x in state):
            break
        try:
            refused = ssh(f"cat {remote}/REFUSED 2>/dev/null").strip()
        except (subprocess.SubprocessError, OSError):
            refused = ""
        if refused:
            print(f"PREFLIGHT REFUSED on hosta, no gate game was started: {refused}", flush=True)
            jobs.finish(job)
            return 78
    local = os.path.join(folder, name + ".games.jsonl")
    retry(scp, f"{HOST}:{remote}/games.jsonl", local)
    # the games, to watch in the trainer
    reps = os.path.join(REPLAYS, f"{run}_{name}")
    os.makedirs(reps, exist_ok=True)
    retry(fetch_dir, f"{remote}/reps", reps)
    retry(ssh, f"rm -rf {remote}/reps")     # /scratch is nearly full, and they are safe here now
    rows = [json.loads(x) for x in open(local, encoding="utf-8") if x.strip()]
    s = summarise(rows, name)
    with open(os.path.join(folder, "ladder_curve.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s), flush=True)
    jobs.finish(job)
    return 0


if __name__ == "__main__":
    sys.exit(main())
