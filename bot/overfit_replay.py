"""Gate 4 again, on the v4 net (30 Oct: "overfit a model to play exactly as a pro, 100% of the time").

    python -m bot.overfit_replay [--game GID --slot S] [--minutes 5] [--until 180] [--temps 0.05,1.0]

1. A fresh v4 net (memory core, events, plan, map: the real architecture) learns ONE pro game's first --until+60 s,
   with its own plan, for --minutes. The same rows are scored teacher-forced: that is "memorised".
2. It then plays that game's opening live: same map, side, start and colour, lockstep (never late), against an Easy
   computer player of the opponent's side. Greedy (temperature 0.05, min_p 1) and as it really plays (temperature 1).
3. Order by order against the pro (first --until seconds): of the pro's orders that did something, how many does the
   bot give, of the same kind, within 2 frames / 0.25 s / 1 s; where it first departs; its orders a minute and how
   often it repeats itself; the time each building first stood against the pro's.
What this tells: if a net that has MEMORISED a game cannot replay it, the fault is in the loop (labels, the delay, the
view in play), not in capacity, data or training time. Pass line, fixed before running: >= 90% of the pro's build
orders (construct, train, upgrade, sell) reproduced within 1 s, every building type of the pro's built by --until.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, extract as X, jobs, ladder, obs_spec as S  # noqa: E402
from bot.imitate import (ANGLE_BINS, CONT, LOC_MARGIN, N_BO, Data, Net, Policy, Streams, evaluate, game_index, keep_rows,  # noqa: E402
                         losses, map_name_of, map_vocab, obs_env, reset_state, seq_losses, vocab_sizes)

DATA = os.path.join(ladder.ROOT, "data", "all_maps_v4")
OUT = os.path.join(ladder.ROOT, "eval")
E = S.ENTITY.index
FACTIONS = {2: "FactionAmerica", 3: "FactionChina", 4: "FactionGLA", 5: "FactionAmericaSuperWeaponGeneral",
            6: "FactionAmericaLaserGeneral", 7: "FactionAmericaAirForceGeneral", 8: "FactionChinaTankGeneral",
            9: "FactionChinaInfantryGeneral", 10: "FactionChinaNukeGeneral", 11: "FactionGLAToxinGeneral",
            12: "FactionGLADemolitionGeneral", 13: "FactionGLAStealthGeneral"}
BUILD = ("construct", "queue_unit", "queue_upgrade", "sell")
SEQ = 8
COORD = os.environ.get("WARROOM_COORD", "0") == "1"   # test the coordinate planes (imitate.Net coord)
OFF_ACTIONS = S.offsets()["actions"]                   # the observation part of a bridge slot


def pick(until: int) -> str:
    """The first winning top vanilla-USA Vendetta player-game (by id) that lasts past `until` + 60 s."""
    idx = game_index()
    for p in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
        g = os.path.basename(p).split("_")[0]
        gi = idx.get(g, {})
        if gi.get("map") != "[RANK] Vendetta ZH v1":
            continue
        slot = os.path.basename(p)[:-4].split("_")[1]
        me = next((q for q in gi.get("players", []) if str(q.get("slot")) == slot), {})
        if me.get("general") not in (None, "USA") or not me.get("won"):
            continue
        d = np.load(p)
        if int(d["top"]) == 1 and str(d["side"]) == "USA" and d["frame"][-1] > (until + 60) * 60:
            return p
    raise SystemExit("no winning top vanilla-USA Vendetta game in the data")


def overfit(npz: str, out: str, minutes: float, cut_s: int, lr: float = 1e-3, memory: bool = True, tag: str = "overfit"):
    dev = "cuda"
    maps = map_vocab()
    data = Data("", dev, files=[npz], split="train", maps=maps)
    fr = np.load(npz)["frame"][data.file_rows[0].numpy() - 0]
    k = int((fr <= cut_s * 60).sum())
    data.file_rows[0] = data.file_rows[0][:k]                    # its first cut_s seconds, in order
    data.val_idx = data.train_idx = data.file_rows[0].to(dev)
    nt, nu = vocab_sizes()
    net = Net(nt, nu, d=256, layers=4, history=True, cont=CONT, pointer=True, angle_bins=ANGLE_BINS, v2=True,
              loc_margin=LOC_MARGIN, v3=True, memory=memory, n_maps=len(maps), events=True, delay_fine=True, coord=COORD, offset=True, plan_next=True, n_bo=N_BO).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = np.random.default_rng(0)
    t0, step, last = time.time(), 0, 0
    print(f"overfitting {k} decisions (first {cut_s} s) for up to {minutes:.0f} min", flush=True)
    while time.time() - t0 < minutes * 60:
        if not memory:                                  # no memory core: shuffled batches, as the 28 Oct gate did
            perm = data.train_idx[torch.randperm(len(data.train_idx), device=dev)]
            for i in range(0, len(perm), 64):
                for g in opt.param_groups:
                    g["lr"] = lr * max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - t0) / (minutes * 60)))))
                b = data.batch(perm[i:i + 64])
                b["z_on"] = torch.ones(b["type"].shape[0], device=dev)
                with torch.autocast("cuda", torch.bfloat16):
                    loss, _ = losses(net, b)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                step += 1
                jobs.update(tag, f"Overfit {tag}: memorising (stops early once it has)", time.time() - t0, minutes * 60, "s")
            if time.time() - t0 - last > 30:
                last = time.time() - t0
                ev = evaluate(net, data)
                print(f"  {last:.0f} s, step {step}: " + ", ".join(f"{a} {v:.3f}" for a, v in ev.items() if a in ("type", "tmpl", "units_f1", "target", "loc_within2", "delay_within1")), flush=True)
                if min(ev["type"], ev["delay_within1"], ev["loc_within2"], ev["units_f1"]) > 0.985 and ev["tmpl"] > 0.99:   # all heads
                    break
            continue
        st, state = Streams(data.file_rows, 1, SEQ, rng, z_drop=0.0), None      # always with its own plan
        while True:
            idx, w, reset, zon, done = st.next()
            if done:
                break
            b = data.batch(idx.flatten().to(dev))
            b["z_on"] = zon.repeat_interleave(SEQ).to(dev)
            state = reset_state(state, reset)
            with torch.autocast("cuda", torch.bfloat16):
                loss, parts, state = seq_losses(net, b, 1, SEQ, state, w.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            for g in opt.param_groups:                  # decay to 2% over the time given
                g["lr"] = lr * max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - t0) / (minutes * 60)))))
            jobs.update(tag, f"Overfit {tag}: memorising (stops early once it has)", time.time() - t0, minutes * 60, "s")
        if time.time() - t0 - last > 30:
            last = time.time() - t0
            ev = evaluate(net, data)
            print(f"  {last:.0f} s, step {step}: " + ", ".join(f"{a} {v:.3f}" for a, v in ev.items() if a in ("type", "tmpl", "units_f1", "target", "loc_within2", "delay_within1")), flush=True)
            if min(ev["type"], ev["delay_within1"], ev["loc_within2"], ev["units_f1"]) > 0.985 and ev["tmpl"] > 0.99:   # all heads
                break
    ev = evaluate(net, data)
    print(f"memorised {k} decisions in {time.time() - t0:.0f} s ({step} steps), teacher-forced: "
          + ", ".join(f"{a} {v:.3f}" for a, v in ev.items()), flush=True)
    cfg = {"n_tmpl": nt, "n_upg": nu, "d": 256, "layers": 4, "history": True, "cont": net.cont, "pointer": True,
           "angle_bins": net.angle_bins, "v2": True, "loc_margin": net.loc_margin, "v3": True, "memory": memory,
           "n_maps": len(maps), "maps": maps, "events": True, "delay_fine": True, "coord": COORD, "offset": True, "plan_next": True, "n_bo": N_BO}
    path = os.path.join(out, "overfit.pt")
    torch.save({"cfg": cfg, "state": net.state_dict(), "memorised": ev}, path)
    plan = {"bo": data.z_bo[0].cpu().numpy(), "cum": data.z_cum[0].cpu().numpy()}
    return path, ev, plan


def pro_orders(npz: str, until: int):
    """The pro's orders that did something, with the units' template names: [(frame, type, template name)]."""
    names = [n[0] for n in B.templates()]
    d = np.load(npz)
    typ = d["type"].astype(np.int64)
    keep, _ = keep_rows(d, typ)
    rows = [(int(d["frame"][r]), S.ORDERS[typ[r]], names[int(d["tmpl"][r])] if d["tmpl"][r] >= 0 else "",
             float(d["x"][r]), float(d["y"][r])) for r in np.nonzero(keep)[0] if d["frame"][r] <= until * 60]
    # the first time each own finished thing stood, at the pro's decision moments
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    first = {}
    for r in range(len(d["frame"])):
        if d["frame"][r] > until * 60:
            break
        ent = d["ent"][off[r]:off[r + 1]].astype(np.float32)
        tm = d["ent_tmpl"][off[r]:off[r + 1]]
        for t, e in zip(tm, ent):
            if round(float(e[E("relation")])) == 0 and e[E("built")] >= 1 and t >= 0:
                first.setdefault(names[int(t)], int(d["frame"][r]))
    return rows, first


def pro_cc(npz: str) -> tuple[float, float]:
    """Where the pro's Command Center stood at their first decision (map 0..1): the replay header's start position is
    -1 (random), so the spawn has to be read from what the player saw."""
    names = [n[0] for n in B.templates()]
    d = np.load(npz)
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    ent = d["ent"][off[0]:off[1]].astype(np.float32)
    for t, e in zip(d["ent_tmpl"][off[0]:off[1]], ent):
        if round(float(e[E("relation")])) == 0 and "CommandCenter" in names[int(t)]:
            return float(e[E("x")]), float(e[E("y")])
    raise RuntimeError("no own Command Center in the first observation")


def bot_start(rep, slot: int, npz: str, out: str) -> int:
    """The start index (0 or 1) that puts the bot where the pro began: start the game with 0, read the bot's own
    Command Center from its first observation, and keep 0 if it is within 0.15 of the pro's, else use 1."""
    want = pro_cc(npz)
    me = rep.slots[slot]
    other = next(s for s in rep.slots if s.occupied and s.index != slot and not s.observer)
    tag = "ovf_probe"
    drill = {"title": "Overfit: spawn probe", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "max_s": 3,
             "seed": 1234, "you_slot": 0, "holograms": False, "steps": [], "session": os.path.join(out, "probe.session.json"),
             "bots": [{"slot": 1, "faction": FACTIONS.get(me.template, "FactionAmerica"), "start": 0, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": FACTIONS.get(other.template, "FactionChina"), "start": 1, "color": 1}]}
    proc, env = B.start_trainer(drill, os.path.join(out, "probe.drill.json"), tag)   # (Wine + TCP on hosta)
    obs = env.observe(timeout_s=300, alive=lambda: proc.poll() is None)
    got = None
    if obs is not None:
        names = [n[0] for n in B.templates()]
        for r in np.nonzero(obs.col("relation") == 0)[0]:
            if "CommandCenter" in names[int(obs.col("template")[r])]:
                got = (float(obs.col("x")[r]), float(obs.col("y")[r]))
        env.act([B.Order(delay_frames=30)])
    proc.kill()
    time.sleep(2)
    if got is None:
        raise RuntimeError("the probe game gave no first observation")
    start = 0 if math.dist(got, want) < 0.15 else 1
    print(f"the pro began at {want[0]:.2f},{want[1]:.2f}; start 0 puts the bot at {got[0]:.2f},{got[1]:.2f}: using start {start}", flush=True)
    return start


def play(model: str, plan: dict, gid: str, slot: int, rep, until: int, temp: float, out: str, tag: str, start: int = 0,
         first_frame: int = 0, delay_temp: float | None = None, player=None, seed: int = 0):
    me = rep.slots[slot]
    other = next(s for s in rep.slots if s.occupied and s.index != slot and not s.observer)
    drill = {"title": "Overfit: " + tag, "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True,
             "end_on_win": True, "max_s": until + 5, "seed": 1234, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(out, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": FACTIONS.get(me.template, "FactionAmerica"), "start": start, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": FACTIONS.get(other.template, "FactionChina"),
                      "start": 1 - start, "color": 1}]}
    proc, env = B.start_trainer(drill, os.path.join(out, f"{tag}.drill.json"), tag,
                                extra_env={**obs_env(model),
                                           "WARROOM_BOT_RETALIATION": "1" if X.retaliation_of(rep, slot) else "0"})
    pol = Policy(model, seed=seed, temperature=temp, min_p=1.0 if temp < 0.2 else 0.0, map_name=map_name_of(D2.VENDETTA), plan=plan,
                 delay_temperature=delay_temp, player=player)
    names = [n[0] for n in B.templates()]
    orders, first = [], {}
    # (30 Oct) WARROOM_VIEW_DUMP: every live observation as the bot got it (frame, raw slot up to the actions), for
    # bot/view_check.py to compare with the extraction of this game's own replay (the view training learns from)
    dump = open(os.environ["WARROOM_VIEW_DUMP"], "wb") if os.environ.get("WARROOM_VIEW_DUMP") else None
    while True:
        obs = env.observe(timeout_s=900, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        f = int(obs.header["frame"])
        if dump:
            slot = env.mm if hasattr(env, "mm") else env.buf       # shared memory, or the TCP bridge's copy
            dump.write(struct.pack("<I", f) + bytes(slot[:OFF_ACTIONS]))
        if f < first_frame:                 # diagnostic (--wait-first): no order before the pro's first one
            env.act([B.Order(delay_frames=first_frame - f)])
            continue
        o = pol.act(obs)[0]
        env.act([o])
        jobs.update("overfit", f"Overfit: live game ({tag})", min(f, until * 60), until * 60, "frames")
        own = (obs.col("relation") == 0) & (obs.col("built") >= 1)
        for t in obs.col("template")[own]:
            if t >= 0:
                first.setdefault(names[int(t)], f)
        tm = obs.col("template")      # (30 Oct) what the order was given to: v6 sold twice, the 2nd sale took a building
        orders.append((f, o.type, names[o.tmpl] if o.tmpl >= 0 else "", float(o.x), float(o.y), len(o.units), int(o.delay_frames),
                       [names[int(tm[u])] if 0 <= u < len(tm) and tm[u] >= 0 else "?" for u in o.units[:6]]))
        if f > until * 60 + 300:
            break
    if dump:
        dump.close()
    try:
        proc.wait(timeout=120)
    except Exception:
        proc.kill()
    return [r for r in orders if r[0] <= until * 60], first


def match(pro: list, bot: list, tol: int) -> list:
    """Each pro order -> the nearest unused bot order of the same kind (type and template) within tol frames, or None."""
    used, hit = set(), []
    for fr, typ, tm, *_ in pro:
        best, bd = None, tol + 1
        for j, (bf, bt, btm, *_r) in enumerate(bot):
            if j in used or bt != typ or (tm and btm != tm):
                continue
            if abs(bf - fr) < bd:
                best, bd = j, abs(bf - fr)
        if best is not None:
            used.add(best)
        hit.append(best)
    return hit


def report(pro, pro_first, bot, bot_first, until, tag) -> dict:
    res = {"tag": tag, "pro_orders": len(pro), "bot_orders": len(bot)}
    probuild = [p for p in pro if p[1] in BUILD]
    for tol, name in ((2, "2 frames"), (15, "0.25 s"), (60, "1 s")):
        h = match(pro, bot, tol)
        hb = match(probuild, bot, tol)
        res[f"all_within_{name}"] = round(sum(x is not None for x in h) / max(1, len(h)), 3)
        res[f"build_within_{name}"] = round(sum(x is not None for x in hb) / max(1, len(hb)), 3)
    h = match(pro, bot, 60)
    res["first_departure_s"] = next((round(p[0] / 60, 1) for p, x in zip(pro, h) if x is None), None)
    hb = match(probuild, bot, 60)
    res["first_build_departure_s"] = next((round(p[0] / 60, 1) for p, x in zip(probuild, hb) if x is None), None)
    mins = until / 60
    res["pro_orders_per_min"] = round(len(pro) / mins, 1)
    res["bot_orders_per_min"] = round(len(bot) / mins, 1)
    rep = sum(1 for a, b2 in zip(bot, bot[1:]) if a[1:6] == b2[1:6] and b2[0] - a[0] <= 60)
    res["bot_repeats_pct"] = round(100 * rep / max(1, len(bot) - 1), 1)
    res["pro_repeats_pct"] = round(100 * sum(1 for a, b2 in zip(pro, pro[1:]) if a[1:5] == b2[1:5] and b2[0] - a[0] <= 60) / max(1, len(pro) - 1), 1)
    missing = [k for k in pro_first if k not in bot_first and ("Center" in k or "Factory" in k or "Barracks" in k or "Plant" in k or "Airfield" in k or "Strategy" in k)]
    res["buildings_missing"] = missing
    res["timeline"] = {k: [round(v / 60, 1), round(bot_first[k] / 60, 1) if k in bot_first else None]
                       for k, v in sorted(pro_first.items(), key=lambda kv: kv[1])
                       if any(w in k for w in ("Center", "Factory", "Barracks", "Plant", "Airfield", "Dozer", "Humvee", "Ranger", "Missile"))}
    res["pass"] = bool(res["build_within_1 s"] >= 0.9 and not missing)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.overfit_replay")
    ap.add_argument("--game", default="")
    ap.add_argument("--slot", type=int, default=-1)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--until", type=int, default=180)
    ap.add_argument("--temps", default="0.05,1.0")
    ap.add_argument("--delay-temp", type=float, default=None, help="when to act next: its own temperature (default: as --temps)")
    ap.add_argument("--no-plan", action="store_true", help="no build plan: what the model does on its own (or as --player)")
    ap.add_argument("--seed", type=int, default=0, help="the model's sampling seed")
    ap.add_argument("--player", default="", help="who to play like (models with player vectors): a name or id, or 'game' "
                                                 "for the pro whose game this is; empty: anyone")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-memory", action="store_true", help="a net without the memory core (is the memory the trouble?)")
    ap.add_argument("--train-only", action="store_true", help="memorisation only: no live game")
    ap.add_argument("--tag", default="overfit")
    ap.add_argument("--from-dir", default="", help="play the overfit.pt of an earlier run (no training)")
    ap.add_argument("--wait-first", action="store_true", help="diagnostic: hold the bot until the pro's first order frame")
    ap.add_argument("--data", default="", help="the folder of extracted games (default all_maps_v4)")
    a = ap.parse_args(argv)
    npz = os.path.join(a.data or DATA, f"{a.game}_{a.slot}.npz") if a.game else pick(a.until)
    gid, slot = os.path.basename(npz)[:-4].split("_")
    slot = int(slot)
    out = a.from_dir or os.path.join(OUT, time.strftime(f"overfit_{gid}_{slot}_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    print(f"OVERFIT GATE on {gid} slot {slot} -> {out}", flush=True)
    if a.from_dir:
        model = os.path.join(out, "overfit.pt")
        ck = torch.load(model, map_location="cpu", weights_only=False)
        memorised = ck.get("memorised")
        dd = Data("", "cpu", files=[npz], split="train", maps=ck["cfg"]["maps"])
        plan = {"bo": dd.z_bo[0].numpy(), "cum": dd.z_cum[0].numpy()}
        print("playing the saved model; memorised teacher-forced:", {k: round(v, 3) for k, v in (memorised or {}).items() if k in ("type", "delay_within1", "tmpl", "units_f1", "target", "loc_within2")}, flush=True)
    else:
        model, memorised, plan = overfit(npz, out, a.minutes, a.until + 60, a.lr, not a.no_memory, a.tag)
    if a.no_plan:
        plan = None
    if a.train_only:
        jobs.finish(a.tag)
        print("done (training only):", out, flush=True)
        return
    rep_local = os.path.join(out, "game.rep")
    with gzip.open(os.path.join(X.PRO_REPLAYS, gid + ".rep.gz"), "rb") as fi, open(rep_local, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    rep = X.read_replay(rep_local)
    pro, pro_first = pro_orders(npz, a.until)
    print(f"the pro gave {len(pro)} effective orders in the first {a.until} s", flush=True)
    results = []
    start = bot_start(rep, slot, npz, out)
    who = a.player or None
    if who == "game":     # the pro whose game is replayed: does "play like X" play like X?
        me = next((q for q in game_index().get(gid, {}).get("players", []) if str(q.get("slot")) == str(slot)), {})
        who = me.get("id")
        print(f"playing like the game's own player: {me.get('name')} (id {who})", flush=True)
    for temp in [float(x) for x in a.temps.split(",")]:
        tag = f"t{temp}".replace(".", "_")
        bot, bot_first = play(model, plan, gid, slot, rep, a.until, temp, out, tag + ("_wait" if a.wait_first else ""), start,
                              first_frame=pro[0][0] if a.wait_first else 0, delay_temp=a.delay_temp, player=who, seed=a.seed)
        r = report(pro, pro_first, bot, bot_first, a.until, f"temperature {temp}")
        results.append(r)
        json.dump({"pro": pro, "bot": bot}, open(os.path.join(out, tag + ".orders.json"), "w"))
        print(json.dumps({k: v for k, v in r.items() if k != "timeline"}, indent=1), flush=True)
        print("   building first stood (pro s, bot s):", r["timeline"], flush=True)
    json.dump({"game": gid, "slot": slot, "memorised": memorised, "results": results}, open(os.path.join(out, "result.json"), "w"), indent=1)
    jobs.finish("overfit")
    jobs.finish(a.tag)
    print("done:", out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
