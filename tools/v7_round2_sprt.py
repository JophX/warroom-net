"""Round 2 of the v7 play-time fixes (5 Nov, docs/V7_REGRESSION.md): SPRT arms on Hard no-cheat + oil, each through v7_gate --sprt
(the dispatcher, Fishtest SPRT: baseline 0.53 = A+B 1.39's 32/60, delta 0.15, alpha = beta = 0.1, cap 60, no decision before 12 games),
one commit's code on every host (--tree), the v7 model, plan on (host_gate/task_gate: seed-offset 2700, T 0.8, 40 min).

    python tools/v7_round2_sprt.py start TREE [ARM ...]      # each arm a background v7_gate, its log C:\\WarRoomBot\\gate\\<tag>\\sprt.log
    python tools/v7_round2_sprt.py status                    # the SPRT line of each arm (log tail)

Arms run in parallel on disjoint hosts (HOSTS below, sized by measured free cores: tools/host_capacity.py), so no two dispatchers share a
host's slots. Every arm is A + B 1.39 plus one change, except the move-bias neighbours.
Tags r2s_*: the test reads the games in seed order (bot/gate_dispatch.py, 5 Nov). The first r2* tags read them as they finished, which
left the long time-outs out of the early decisions (r2mb12 PASS 14/3/0 of 17, r2mb18 FAIL); they were stopped and are not results.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")
MODEL = os.path.join(WRB, "checkpoints", "v7", "v7_s3w_last.pt")       # md5 ca10ce60
LEVEL = "hard_nocheat+oil"
BASE = "--units-decode any --move-bias 1.39"
B = "tools/v7_regression/bias_ab139.json"
ARMS = {      # tag: (refusal_count arguments, hosts, games at once per host)
    "r2s_type": (f"{BASE} --type-bias {B}", "hostb", 10),
    "r2s_end": (f"{BASE} --end-bias {B}", "hostb", 10),
    "r2s_both": (f"{BASE} --type-bias {B} --end-bias {B}", "hostb", 10),
    "r2s_guard": (f"{BASE} --type-bias tools/v7_regression/bias_ab139_guard.json", "hosta", 7),
    "r2s_mb12": ("--units-decode any --move-bias 1.2", "hostd", 10),
    "r2s_mb18": ("--units-decode any --move-bias 1.8", "hostc", 10),
    # (added after r2s_type showed move 78%: the vector's move entry undoes fix B) the vector without move, with the END vector
    "r2s_nmend": (f"{BASE} --type-bias tools/v7_regression/bias_ab139_nomove.json --end-bias {B}", "hostc,hostd", 10),
}


def start(tree, arms):
    for i, tag in enumerate(arms):
        extra, hosts, par = ARMS[tag]
        d = os.path.join(WRB, "gate", tag)
        os.makedirs(d, exist_ok=True)
        cmd = [sys.executable, "-m", "bot.v7_gate", "--model", MODEL, "--tag", tag, "--sprt", "--level", LEVEL, "--baseline", "0.42",
               "--sprt-delta", "0.15", "--sprt-alpha", "0.1", "--sprt-beta", "0.1", "--sprt-cap", "60", "--sprt-min-games", "12",
               "--sprt-wave", str(par * len(hosts.split(","))), "--parallel", str(par), "--hosts", hosts, "--pl-host", hosts.split(",")[0],
               "--tree", tree, "--pl-games", "0", "--no-open", "--no-bats", "--extra", extra]
        log = open(os.path.join(d, "sprt.log"), "a")
        log.write(f"\n{time.strftime('%F %T')} {' '.join(cmd)}\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=ROOT),
                             creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        print(f"{tag}: pid {p.pid}, hosts {hosts} x {par}, '{extra}'")
        if i + 1 < len(arms):
            time.sleep(90)            # the pushes (tree, tools, model per tag) one after the other, not racing on the same host files


def status():
    for tag in ARMS:
        f = os.path.join(WRB, "gate", tag, "sprt.log")
        if not os.path.isfile(f):
            continue
        lines = open(f, errors="replace").read().splitlines()
        last = next((ln for ln in reversed(lines) if "SPRT" in ln), lines[-1] if lines else "")
        print(f"{tag:8s} {last[:200]}")


def report():
    """Per arm: the SPRT result (C:\\WarRoomBot\\gate\\<tag>\\sprt_hard_nocheat_oil.json) and, over every valid row the arm's host holds
    (rs/frag/g*.res.jsonl: the games the test scored and any that finished after its decision), move share, orders per minute,
    units per move / attack, guard_position per minute and zero-income games. Written to C:\\WarRoomBot\\gate\\v7round2.json."""
    import json
    out = {}
    for tag, (extra, hosts, _) in ARMS.items():
        f = os.path.join(WRB, "gate", tag, "sprt_hard_nocheat_oil.json")
        sp = json.load(open(f)) if os.path.isfile(f) else {}
        rows = []
        for h in hosts.split(","):
            txt = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", f"user@{h}.example.org",
                                  f"cat /scratch/user/gate/{tag}/hard_nocheat_oil/rs/frag/g*.res.jsonl 2>/dev/null"],
                                 capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
            rows += [json.loads(x) for x in txt.splitlines() if x.startswith("{")]
        rows = [r for r in rows if r.get("sent") and (r.get("length_s") or 0) >= 60]
        sent, units, mins = {}, {}, sum(r["length_s"] for r in rows) / 60
        for r in rows:
            for k, v in r["sent_by_type"].items():
                sent[k] = sent.get(k, 0) + v
            for k, v in r.get("sent_units_by_type", {}).items():
                units[k] = units.get(k, 0) + v
        tot = sum(sent.values()) or 1
        out[tag] = {"extra": extra, "hosts": hosts, "sprt": {k: sp.get(k) for k in ("verdict", "decision", "w", "l", "t", "n", "llr", "seconds")},
                    "rows": len(rows), "move_share": sent.get("move", 0) / tot, "orders_per_min": tot / mins if mins else 0,
                    "units_per_move": units.get("move", 0) / max(sent.get("move", 0), 1),
                    "units_per_attack": units.get("attack_object", 0) / max(sent.get("attack_object", 0), 1),
                    "guard_per_min": sent.get("guard_position", 0) / mins if mins else 0,
                    "queue_upgrade_per_min": sent.get("queue_upgrade", 0) / mins if mins else 0,
                    "zero_income": sum(1 for r in rows if not r.get("money_earned")),
                    "all_rows_wlt": [sum(1 for r in rows if r["won"] is True), sum(1 for r in rows if r["won"] is False), sum(1 for r in rows if r["won"] is None)]}
        s = out[tag]
        print(f"{tag:8s} SPRT {s['sprt']['verdict']} {s['sprt']['w']}/{s['sprt']['l']}/{s['sprt']['t']} n {s['sprt']['n']} LLR {s['sprt']['llr'] if s['sprt']['llr'] is None else round(s['sprt']['llr'], 2)}"
              f" | rows {s['rows']} W/L/T {s['all_rows_wlt']} move {s['move_share']:.0%} orders/min {s['orders_per_min']:.1f} units/move "
              f"{s['units_per_move']:.2f} units/attack {s['units_per_attack']:.2f} guard/min {s['guard_per_min']:.2f} zero-income {s['zero_income']}")
    with open(os.path.join(WRB, "gate", "v7round2.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "start":
        start(sys.argv[2], sys.argv[3:] or list(ARMS))
    elif sys.argv[1] == "report":
        report()
    else:
        status()
