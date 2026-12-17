"""Gate 4 (standing rule, 28 Oct): overfit one winning top-player game, play it live, compare to 3:00.

    venv\\Scripts\\python -m bot.gate_overfit [--game GID --slot S]

1. Train a fresh network (unit pointer, rotation, type masks) on that one player's decisions only, ~5 minutes.
2. Play it live: same map, side, start and colour, against a computer player of the opponent's side, to 3:00
   (lockstep, so the bot is never late).
3. Film both: the real game (the replay) and the bot's game, same camera over the player's base, same clock.
4. Compare: the build timeline (when each building and unit first finished), money spent, units and buildings.
Pass (fixed before running): by 3:00 the bot has finished every building type the player had by 3:00, and spent
at least 80% of what the player spent.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, ladder, obs_spec as S, reel  # noqa: E402
from bot.imitate import (ANGLE_BINS, CONT, Data, Net, Policy, evaluate, losses, vocab_sizes)  # noqa: E402

OUT = r"D:\WarRoomEngine\bot\eval\gate4"
DATA = r"D:\WarRoomEngine\bot\data\all_maps_3600s"
INDEX = r"D:\WarRoomEngine\wrdata\builds\index.json"
FACTIONS = {2: "FactionAmerica", 3: "FactionChina", 4: "FactionGLA", 5: "FactionAmericaSuperWeaponGeneral",
            6: "FactionAmericaLaserGeneral", 7: "FactionAmericaAirForceGeneral", 8: "FactionChinaTankGeneral",
            9: "FactionChinaInfantryGeneral", 10: "FactionChinaNukeGeneral", 11: "FactionGLAToxinGeneral",
            12: "FactionGLADemolitionGeneral", 13: "FactionGLAStealthGeneral"}
UNTIL = 180 * 60


def pick() -> str:
    idx = json.load(open(INDEX, encoding="utf-8"))["games"]
    for p in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
        g = os.path.basename(p).split("_")[0]
        if idx.get(g, {}).get("map") != "[RANK] Vendetta ZH v1":
            continue
        d = np.load(p)
        if int(d["scalars"][0][S.SCALAR.index("faction")]) == 2 and int(d["won"]) and d["frame"][-1] > UNTIL:
            return p
    raise SystemExit("no winning top-USA Vendetta game extracted yet")


def overfit(npz: str, out: str, minutes: float) -> str:
    dev = "cuda"
    data = Data("", dev, files=[npz], split="train")
    data.val_idx = data.train_idx                      # we measure memorisation: scored on the game it learns
    nt, nu = vocab_sizes()
    net = Net(nt, nu, history=True, cont=CONT, pointer=True, angle_bins=ANGLE_BINS).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.0)
    t0, step = time.time(), 0
    while time.time() - t0 < minutes * 60:
        perm = data.train_idx[torch.randperm(len(data.train_idx), device=dev)]
        for i in range(0, len(perm), 64):
            b = data.batch(perm[i:i + 64])
            with torch.autocast("cuda", torch.bfloat16):
                loss, _ = losses(net, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
    ev = evaluate(net, data)
    print(f"overfit {data.n} decisions for {minutes:.0f} min ({step} steps): " + ", ".join(f"{k} {v:.2f}" for k, v in ev.items()), flush=True)
    cfg = {"n_tmpl": nt, "n_upg": nu, "d": 256, "layers": 4, "history": True, "cont": CONT, "pointer": True, "angle_bins": ANGLE_BINS}
    path = os.path.join(out, "overfit.pt")
    torch.save({"cfg": cfg, "state": net.state_dict(), "memorised": ev}, path)
    return path, ev


def base_camera(rep_path: str, slot: int, owner_index: int) -> list:
    """The player's starting Command Center, in world units: the camera for both films."""
    from warroom import trainer
    st = trainer.replay_state(rep_path, "gate4cam", stop_s=5, every=30)
    for oid, (tm, pl, first, last) in st["objects"].items():
        if "CommandCenter" in tm and pl == owner_index:
            for fr, rows in st["samples"]:
                for r in rows:
                    if r[0] == int(oid):
                        return [r[1], r[2]]
    raise RuntimeError("player's Command Center not found")


def film(drill: dict, out: str, tag: str, bot_model: str | None, frames_every: int = 4) -> tuple[list[str], dict]:
    dp = os.path.join(out, f"{tag}.drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    for n in os.listdir(reel.SHOTS):
        if n.startswith("wrcap_"):
            os.remove(os.path.join(reel.SHOTS, n))
    exe = os.path.join(ladder.TRAINER, "WarRoomTrainer_gate.exe")
    args = [exe, "-wrdrill", dp, "-nologo", "-win", "-xres", "960", "-yres", "540", "-wrhidden", "-noaudio"]
    if bot_model:
        args += ["-wrgym", tag]
    proc = subprocess.Popen(args, cwd=ladder.TRAINER)
    if bot_model:
        env, pol = B.Env(tag), Policy(bot_model, seed=0, temperature=0.5)
        names = B.templates()
        track = []                      # what the bot had at each decision: the presentation's numbers
        log = open(os.path.join(out, f"{tag}.decisions.txt"), "w", encoding="utf-8")
        while True:
            obs = env.observe(timeout_s=900, alive=lambda: proc.poll() is None)
            if obs is None:
                break
            orders = pol.act(obs)
            env.act(orders)
            own = (obs.col("relation") == 0) & (obs.col("built") >= 1)
            track.append([int(obs.header["frame"]), float(obs.scalars[0]),
                          [names[int(t)][0] for t in obs.col("template")[own] if t >= 0]])
            o = orders[0]
            log.write(f"{obs.header['frame'] / 60:7.1f}s  ${obs.scalars[0]:7,.0f}  {o.type}"
                      + (f" {names[o.tmpl][0]}" if o.tmpl >= 0 and o.type in ("construct", "queue_unit") else "")
                      + f"  units {len(o.units)}\n")
        log.close()
        json.dump(track, open(os.path.join(out, f"{tag}.track.json"), "w"))
    proc.wait(timeout=1800)
    time.sleep(2)
    fdir = os.path.join(out, f"frames_{tag}")
    os.makedirs(fdir, exist_ok=True)
    shots = sorted(n for n in os.listdir(reel.SHOTS) if n.startswith("wrcap_"))
    paths = []
    for n in shots:
        shutil.move(os.path.join(reel.SHOTS, n), os.path.join(fdir, n))
        paths.append(os.path.join(fdir, n))
    sess = {}
    if os.path.isfile(drill["session"]):
        sess = json.load(open(drill["session"], encoding="utf-8"))
    return paths, sess


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.gate_overfit")
    ap.add_argument("--game", default="")
    ap.add_argument("--slot", type=int, default=-1)
    ap.add_argument("--minutes", type=float, default=5)
    args = ap.parse_args(argv)
    npz = os.path.join(DATA, f"{args.game}_{args.slot}.npz") if args.game else pick()
    gid, slot = os.path.basename(npz)[:-4].split("_")
    slot = int(slot)
    out = os.path.join(OUT, time.strftime(f"gate4_{gid}_{slot}_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    print(f"GATE 4 on {gid} slot {slot}", flush=True)
    model, memorised = overfit(npz, out, args.minutes)
    from warroom.replay import read_replay
    rep_local = os.path.join(out, "game.rep")
    with gzip.open(os.path.join(r"D:\WarRoomEngine\wrdata\builds\replays", gid + ".rep.gz"), "rb") as fi, open(rep_local, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    rep = read_replay(rep_local)
    me = rep.slots[slot]
    other = next(s for s in rep.slots if s.occupied and s.index != slot and not s.observer)
    d = np.load(npz)
    owner = int(d["player"])
    cam = base_camera(rep_local, slot, owner)
    seg = [{"from": 0, "to": UNTIL, "every": 4, "path": [[0, cam[0], cam[1]]]}]
    staged = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", f"gate4_{gid}.rep")
    shutil.copyfile(rep_local, staged)
    # what is supposed to happen: the real game
    real_drill = {"title": "Gate 4: the real game", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True,
                  "you_slot": 0, "holograms": False, "steps": [], "session": os.path.join(out, "real.session.json"),
                  "capture": {"replay": f"warroom\\gate4_{gid}.rep", "segments": seg}}
    real_frames, real_sess = film(real_drill, out, "real", None)
    # what happens: the bot, overfit on that game, live from the same start
    bot_drill = {"title": "Gate 4: the bot", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True,
                 "end_on_win": True, "max_s": UNTIL / 60 + 2, "seed": 1234, "you_slot": 0, "holograms": False, "steps": [],
                 "session": os.path.join(out, "bot.session.json"),
                 "bots": [{"slot": 1, "faction": FACTIONS.get(me.template, "FactionAmerica"), "start": me.start_pos, "color": me.color}],
                 "ais": [{"slot": 2, "level": "easy", "faction": FACTIONS.get(other.template, "FactionChina"),
                          "start": other.start_pos, "color": other.color}],
                 "capture": {"segments": seg}}
    bot_frames, bot_sess = film(bot_drill, out, "bot", model)
    json.dump({"game": gid, "slot": slot, "npz": npz, "memorised": memorised, "camera": cam,
               "real_frames": real_frames, "bot_frames": bot_frames, "me": me.__dict__, "other": other.__dict__},
              open(os.path.join(out, "gate4.json"), "w"), indent=1, default=str)
    print(f"filmed: real {len(real_frames)} frames, bot {len(bot_frames)} frames -> {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
