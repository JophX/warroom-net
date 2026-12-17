"""(5 Nov) Guarded replay bats (bot/replay_guard.publish: .rep + .wr.json sidecar, headless CRC check to the recorded end) for
2 wins and 2 losses of one fix A/B arm (tools/v7_fixab_gate.py). The games are the lowest game ids of each outcome (no picking by
look), fetched from their assigned host. usage: python tools/v7_fixab_bats.py TAG "C:\\WarRoomBot\\watch\\<batch>" """
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import replay_guard as RG
from bot import v7_gate as G
import importlib.util

spec = importlib.util.spec_from_file_location("fx", os.path.join(os.path.dirname(os.path.abspath(__file__)), "v7_fixab_gate.py"))
FX = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FX)


def main(tag, bats_dir):
    res, _ = FX.collect()
    rows = res[tag]
    assign = FX.load(FX.ASSIGN, {})[tag]
    host_of = {g: h for h, gs in assign.items() for g in gs}
    wins = sorted(g for g, r in rows.items() if r.get("won"))[:2]
    losses = sorted(g for g, r in rows.items() if not r.get("won") and (r.get("stats") or {}).get("defeated"))[:2]
    stage = os.path.join(G.WRB, "gate", "v7fixab", "reps", tag)
    os.makedirs(stage, exist_ok=True)
    os.makedirs(bats_dir, exist_ok=True)
    bias = FX.ARMS[tag].split("--move-bias")[-1].strip() if "--move-bias" in FX.ARMS[tag] else "0"
    k = 0
    for outcome, games in (("win", wins), ("loss", losses)):
        for g in games:
            h = host_of[g]
            wd = f"{G.HOME_GATE}/{tag}/{G.level_dir(FX.LEVEL)}/work"
            name = G.ssh(h, f"ls {wd} | grep -E '^rc[a-z]+{g}_[0-9a-f]+\\.rep$' | head -1", check=False).strip()
            if not name:
                print(f"game {g}: no replay on {h}")
                continue
            local = os.path.join(stage, name)
            for suf in ("", ".wr.json"):
                subprocess.run(["scp", "-q", f"{G.USER}@{h}.example.org:{wd}/{name}{suf}", local + suf], stdin=subprocess.DEVNULL, check=suf == "")
            k += 1
            r = rows[g]
            rep_name = f"fixab_{tag}_g{g}.rep"
            bname = f"{k} {outcome} - fix A+B move bias {bias} - Hard game {g} ({r['length_s'] / 60:.0f} min).bat"
            why = RG.publish(local, rep_name, bats_dir, bname, r["length_s"], need_sidecar=True)
            print(f"{bname}: {'OK' if why is None else 'REFUSED: ' + why}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
