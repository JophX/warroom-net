"""Watch WarRoom-Net play, in the real game, with nothing filtered.

The trainer opens on your screen with you as observer (no fog for you, camera anywhere), the bot against a stock
computer player. Every order the bot gives appears on screen as the game applies it (blue = accepted, orange =
refused, with the reason). Afterwards, decisions.txt lists every decision: game time, money, the order, its units
and target, and the alternatives the model weighed with their probabilities, so any moment can be checked.

    venv\\Scripts\\python -m bot.watch                                   # the latest practice model vs Easy
    venv\\Scripts\\python -m bot.watch --model imitation --level medium --side FactionChina

Offline only: War Room's own trainer, never GeneralsOnline (the launcher refuses while GeneralsOnline runs).
"""
from __future__ import annotations

import argparse
import math
import json
import os
import shutil
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, ladder, obs_spec as S  # noqa: E402
from bot.imitate import Policy  # noqa: E402
from bot.policy_flags import roll_flags  # noqa: E402

E = S.ENTITY.index
OUT = r"C:\WarRoomBot\watch"
MODELS = {"v6": r"C:\WarRoomBot\models\v6_s3w\last.pt",       # 3 Nov: the v6 gate / watch games' model (button state, hist kept, net plan rule)
          "v5": r"C:\WarRoomBot\models\v5_a100b\best.pt",       # 30 Oct: x_v5 + offset heads, 1 A100 pass (Modal)
          "v4": r"C:\WarRoomBot\models\v4_a100\best.pt",         # 29 Oct night: + the events a player is told (Modal)
          "v3": r"C:\WarRoomBot\models\v3\best.pt",               # 29 Oct: full screen, memory, plans
          "demo": r"C:\WarRoomBot\models\v2_full\demo.pt",        # 28 Oct evening: the full run's checkpoint
          "smoke": r"C:\WarRoomBot\models\smoke_v2\best.pt",       # 28 Oct: 149 games, every order type
          "practice": r"D:\WarRoomEngine\bot\rl\run_20261028_072304_easy\it020.pt",
          "imitation": r"D:\WarRoomEngine\bot\models\d2E\best.pt"}


BRIDGE = "wview"                 # (4 Nov) its own shared-memory name: a second watcher on this PC (name "watch") no longer collides
OFF_NOTE, NOTE_TAG, NOTE_MAX = 261800, 0x45544F4E, 240     # WarRoomBridge.cpp (e1x_view): uint32 tag, uint32 length, text


def _pretty(name: str) -> str:
    """'AmericaWarFactory' -> 'War Factory' (the engine's own short name rule, then a space before each capital)."""
    n = name.split("_", 1)[1] if "_" in name[:6] else name
    for f in ("America", "China", "GLA"):
        if n.startswith(f) and len(n) > len(f):
            n = n[len(f):]
    return "".join((" " + c) if i and c.isupper() and n[i - 1].islower() else c for i, c in enumerate(n))


_PNAMES = None


def _power_name(i: int) -> str:
    global _PNAMES
    if _PNAMES is None:
        _PNAMES = [r[0] for r in json.load(open(os.path.join(ladder.TRAINER, "UserData", "WarRoom", "powers.json"), encoding="utf-8"))]
    return _pretty(_PNAMES[i].split("_", 1)[-1]) if 0 <= i < len(_PNAMES) else f"power {i}"


def plan_next_text(pol, tname) -> str:
    """The plan's next open step (what the pro does next), '' without a plan or at its end."""
    tr = getattr(pol, "plan_tr", None)
    if tr is None:
        return ""
    k = tr.first_open()
    if k >= tr.n or tr.kind[k] <= 0:
        return ""
    return _pretty(tname(int(tr.idx[k]))) if tr.kind[k] == 1 else "an upgrade"


def build_note(orders, pol, tname) -> str:
    """'construct|94%  (Barracks 3%, Fire Base 2%)  PLAN next: War Factory': the order type it belongs to (the engine shows
    the note on that order's line only), the chosen building's share, the next two choices and the plan's next step; a
    power's name and target. Display text only."""
    o = orders[0] if orders else None
    if o is None:
        return ""
    info = getattr(pol, "last", None) or {}
    tag = o.type.replace("_", " ") + "|"
    nxt = plan_next_text(pol, tname)
    plan = f"  PLAN next: {nxt}" if nxt else ""
    if o.type == "construct" and o.tmpl >= 0:
        top = list(info.get("tmpl_top", []))
        pick = info.get("tmpl_pick")
        p = next((v for t, v in top if t == o.tmpl), pick[1] if pick and pick[0] == o.tmpl else None)
        if p is None:
            return tag + plan.strip() if plan else ""
        alts = [f"{_pretty(tname(t))} {v:.0%}" for t, v in top if t != o.tmpl][:2]
        return tag + f"{p:.0%}" + (f"  ({', '.join(alts)})" if alts else "") + plan
    if o.type == "queue_unit" and plan:
        return tag + plan.strip()
    if o.type.startswith("power") and o.power >= 0:
        at = f" at ({o.x:.2f}, {o.y:.2f})" if getattr(o, "x", -1) is not None and o.x >= 0 else ""
        return tag + f"= {_power_name(o.power)}{at}"
    return ""


def put_note(env, text: str) -> None:
    """Write the note beside the live slot (shared memory) before the orders are sent; no note = length 0."""
    mm = getattr(env, "mm", None)
    if mm is None:
        return
    b = text.encode("ascii", "replace")[:NOTE_MAX]
    struct.pack_into("<II", mm, OFF_NOTE, NOTE_TAG, len(b))
    if b:
        mm[OFF_NOTE + 8:OFF_NOTE + 8 + len(b)] = b


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.watch")
    if not os.path.isfile(MODELS["v3"]) and os.path.isfile(r"C:\WarRoomBot\models\v3\try.pt"):
        MODELS["v3"] = r"C:\WarRoomBot\models\v3\try.pt"     # (mid-training: the latest checkpoint copied for trying)
    default_model = "v6" if os.path.isfile(MODELS["v6"]) else "v5" if os.path.isfile(MODELS["v5"]) else "v4" if os.path.isfile(MODELS["v4"]) else "v3" if os.path.isfile(MODELS["v3"]) else "demo"
    ap.add_argument("--model", default=default_model, help="v6 (default), v5, v4, v3, demo, smoke, or a checkpoint path")
    ap.add_argument("--buildings-only", action="store_true",
                    help="(4 Nov) on screen only the building orders (with the model's confidence) and the build-order panel")
    ap.add_argument("--shots", default="", help="seconds of game time for engine screenshots, e.g. 100,150 (UserData/Screenshots; no window focus needed)")
    ap.add_argument("--exe", default="WarRoomTrainer_e1x_view.exe",
                    help="the trainer build: e1x_view = e1x + build confidence on the order line + the build-order panel (display only)")
    ap.add_argument("--plan", default="auto", help="v3 models: auto (a top player's winning game on this map and "
                                                   "matchup), none, or a player's name (play like them)")
    ap.add_argument("--player", default=None, help="(30 Oct) play like this player (name or index id): the model's "
                                                  "vector for them, and one of their own plans on this map")
    ap.add_argument("--min-p", type=float, default=0.0, help="drop options under this share of the favourite's chance")
    ap.add_argument("--top-p", type=float, default=1.0, help="(4 Nov, DESIGN_NOTES (C)) keep the most likely options holding this "
                    "share of the mass (nucleus); 1 = off, the decided default")
    ap.add_argument("--level", default="easy", help="easy, medium or hard")
    ap.add_argument("--side", default="FactionAmerica", help="the computer player's side")
    ap.add_argument("--no-cheat", action="store_true", default=None,
                    help="fair play: suppress SkirmishScripts money cheats and enable fair economy (default True for Hard)")
    ap.add_argument("--cheat", action="store_true", help="force vanilla money cheat handouts for Hard AI")
    ap.add_argument("--map", default="UserData\\Maps\\!1v1 cxn 3 oils test\\!1v1 cxn 3 oils test.map",
                    help="(31 Oct) the scope's map; the copy with the bot's slots")
    ap.add_argument("--map-name", default="!1v1 cxn 3 oils", help="the map's name in the plan library")
    ap.add_argument("--fast", action="store_true", help="run the game as fast as it draws (several times real time)")
    ap.add_argument("--replay", action="store_true",
                    help="(30 Oct) play the game hidden and fast, then open its replay at normal speed: you fast-forward "
                         "and pause yourself with the replay's own controls")
    ap.add_argument("--temperature", type=float, default=0.8, help="0.8: what training and the gate games play at")
    ap.add_argument("--delay-temperature", type=float, default=None,
                    help="when to act next. 30 Oct, 20 held-out sandbox games: choices at 0.5 with pacing at 1.0 kept the "
                         "pros' order rate (median 0.95x) and lost 0 games; pacing at 0.5 too ran 138-234 orders/min "
                         "(the delay head's most likely wait is short)")
    ap.add_argument("--test", action="store_true", help="hidden, fast, 2 minutes: checks the launcher works")
    ap.add_argument("--test-minutes", type=float, default=1.0, help="with --test: the game length")
    ap.add_argument("--view-dump", action="store_true",
                    help="(30 Oct night) write every live observation to watch.view.bin, for bot.view_check RUN --tag watch")
    args = ap.parse_args(argv)
    if ladder.user_playing():
        print("GeneralsOnline is running: close it first (the trainer never runs beside it).")
        return 1
    model = MODELS.get(args.model, args.model)
    import torch
    if not torch.load(model, map_location="cpu", weights_only=False)["cfg"].get("v2"):
        print(f"{model} was trained before 28 Oct (33 order types, no powers or sciences): the current bot can't run it.")
        return 1
    out = os.path.join(OUT, time.strftime("watch_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    no_cheat = (not args.cheat) if args.cheat else (args.no_cheat if args.no_cheat is not None else (args.level.lower().startswith("hard")))
    # (4 Nov) as the v6 gate games (bot/refusal_count.py): 10,500 start cash (the 3 oils map's script sets it), 30 min cap, the
    # oil-capture assist only against Hard ("hard+oil"; Easy plays "easy" without it), the AI never on fair_economy
    drill = {"title": "Watch WarRoom-Net", "map": args.map, "faction": "FactionAmerica", "observer": True,
             "end_on_win": True, "cash": 10500, "max_s": 1800, "seed": int(time.time()) % 100000, "you_slot": 0, "holograms": False, "steps": [],
             "show_orders": True, "test_shots": [float(x) for x in args.shots.split(",") if x], "session": os.path.join(out, "watch.session.json"),
             **({"max_s": int(args.test_minutes * 60)} if args.test else {}),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": 0, "color": 2}],
             "ais": [{"slot": 2, "level": args.level, "faction": args.side, "start": 1, "color": 1,
                      "no_cheat": bool(no_cheat), "oil_capture": args.level.lower().startswith("hard")}]}
    dp = os.path.join(out, "watch.drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    from warroom import trainer
    w, h = trainer._screen_size()
    w, h = w * 7 // 8, h * 7 // 8     # (4 Nov) a window of 7/8 of the screen: the full-screen size lost its bottom edge to the title bar and taskbar
    exe = os.path.join(ladder.TRAINER, args.exe)
    cmd = [exe, "-wrdrill", dp, "-nologo", "-win", "-xres", str(w), "-yres", str(h), "-wrbot", BRIDGE]
    if no_cheat:
        cmd.append("-wrnocheat")
    if args.fast or args.replay:
        cmd.append("-wrfast")
    if args.replay:
        cmd += ["-wrhidden", "-noaudio"]          # nothing on screen until the replay opens
        cmd[cmd.index("-wrbot")] = "-wrgym"       # lockstep: the game waits for every decision, as in a real game's pace
        print("Playing the game hidden first (a few minutes); its replay opens when it is done.", flush=True)
    if args.test:
        cmd = [c for c in cmd if c not in (str(w), str(h))]
        cmd = [exe, "-wrdrill", dp, "-nologo", "-win", "-xres", "800", "-yres", "600", "-wrhidden", "-noaudio",
               "-wrbot", BRIDGE] + (["-wrfast"] if args.test_minutes > 1 else [])
    # the bot is loaded before the game starts: in live mode the game never waits for it
    from bot.imitate import map_name_of, pick_plan, play_library, PLANS_NET
    cfg = torch.load(model, map_location="cpu", weights_only=False)["cfg"]
    plan = None
    if cfg.get("v3") and args.plan != "none":
        # as the v6watch gate games: a net-rule model draws from plans_net.npz; (v7) a v7 model from plans_v7.npz (play_library)
        plan = pick_plan(args.map_name, "USA", args.side[7:].replace("America", "USA"),
                         name=args.player if args.plan == "auto" and args.player else None if args.plan == "auto" else args.plan,
                         general="USA",   # the bot plays vanilla USA
                         path=play_library(cfg, PLANS_NET if cfg.get("plan_rule") == "net" else None))
        print(f"Plan: {plan['name']}'s winning game {plan['gid']} against {plan['opp']}" if plan else
              f"No plan found for {args.plan}: playing without one", flush=True)
    try:   # one known code version, recorded in the run folder
        import hashlib
        md = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        try:
            rev = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        except Exception:
            rev = ""
        with open(os.path.join(out, "code_version.txt"), "w") as f:
            f.write(f"code_root {root}"+chr(10)+f"git_rev {rev or chr(110)+chr(111)+chr(110)+chr(101)}"+chr(10)+f"model {model} md5 {md(model)}"+chr(10)+f"exe {exe} md5 {md(exe)}"+chr(10))
            for fn in ("watch.py", "imitate.py", "bridge.py", "policy_flags.py"):
                fp = os.path.join(root, "bot", fn)
                if os.path.isfile(fp):
                    f.write(f"bot/{fn} md5 {md(fp)}"+chr(10))
            f.write(f"imitate_loaded_from {sys.modules[chr(98)+chr(111)+chr(116)+chr(46)+chr(105)+chr(109)+chr(105)+chr(116)+chr(97)+chr(116)+chr(101)].__file__}"+chr(10))
    except Exception as e:
        print("code_version.txt failed:", e, flush=True)
    pol = Policy(model, seed=int(time.time()) % 1000, temperature=args.temperature, delay_temperature=args.delay_temperature,
                 explain=True, min_p=args.min_p, top_p=args.top_p, player=args.player,
                 map_name=args.map_name, plan=plan, **roll_flags(True))   # the gate games' and the roll's own flags (bot/policy_flags.py)
    try:
        with open(os.path.join(out, "code_version.txt"), "a") as f:
            f.write(f"type_logit_adjust {pol.type_w is not None}"+chr(10)+f"tail_cut min_p {pol.min_p} top_p {pol.top_p}"+chr(10)+(f"type_w {[round(float(x), 4) for x in pol.type_w]}"+chr(10) if pol.type_w is not None else ""))
    except Exception as e:
        print("code_version.txt type_w failed:", e, flush=True)
    from bot.explain_game import Recorder, build_page, finish
    rec = Recorder()                 # what it weighed at every decision: the Decision Explorer of this very game
    from bot.imitate import obs_env
    proc = subprocess.Popen(cmd, cwd=ladder.TRAINER, env={**os.environ, **obs_env(model),   # the view it trained on
                                                          **({"WARROOM_SHOW_BUILDINGS_ONLY": "1"} if args.buildings_only else {})})
    env = B.Env(BRIDGE)
    names = B.templates()
    tname = lambda t: names[t][0] if 0 <= t < len(names) else "?"
    print(f"Watching {os.path.basename(os.path.dirname(model)) or model} vs {args.level} {args.side[7:]}. "
          f"The bot's orders scroll on screen; the full log goes to {out}\\decisions.txt", flush=True)
    log = open(os.path.join(out, "decisions.txt"), "w", encoding="utf-8")
    log.write("time   money   order (units -> target)   | what it weighed (order type: probability)\n")
    n = 0
    dump = open(os.path.join(out, "watch.view.bin"), "wb") if args.view_dump else None
    while True:
        obs = env.observe(timeout_s=3600, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        if dump:            # the live view as the bot got it (frame, raw slot up to the actions): bot/view_check.py
            slot = env.mm if hasattr(env, "mm") else env.buf
            dump.write(struct.pack("<I", int(obs.header["frame"])) + bytes(slot[:S.offsets()["actions"]]))
        orders = pol.act(obs)
        put_note(env, build_note(orders, pol, tname))      # (4 Nov) the confidence on a building order's line (e1x_view)
        env.act(orders)
        rec.record(obs, dict(pol.last))
        o = orders[0]
        f = obs.header["frame"] / 60
        units = [tname(int(obs.entities[u, E("template")])) for u in o.units if u < len(obs.entities)]
        who = {}
        for u in units:
            who[u] = who.get(u, 0) + 1
        what = o.type.replace("_", " ")
        if o.tmpl >= 0 and o.type in ("construct", "queue_unit"):
            what += " " + tname(o.tmpl)
        is_power = o.type.startswith("power") and o.power >= 0
        if is_power:
            what += ": " + _power_name(o.power)          # (4 Nov) the power's name; the issuing building apart from the target
        if o.type == "construct":
            what += f" rotated {math.degrees(o.angle):.0f} deg"
        if getattr(o, "x", -1) is not None and o.x >= 0:
            what += f" at ({o.x:.3f}, {o.y:.3f})"          # map fractions (30 Oct: where a building went)
        tgt = ""
        if o.target_kind == "entity" and 0 <= o.target_row < len(obs.entities):
            tgt = " -> " + tname(int(obs.entities[o.target_row, E("template")]))
        info = getattr(pol, "last", {}) or {}
        weighed = ", ".join(f"{t.replace('_', ' ')} {p:.0%}" for t, p in info.get("type_top", []))
        alts = ", ".join(f"{tname(t)} {p:.0%}" for t, p in info.get("tmpl_top", []))
        log.write(f"{int(f) // 60:2d}:{int(f) % 60:02d}  ${obs.scalars[0]:6,.0f}  {what} "
                  f"{' issued from ' if is_power else ''}[{', '.join(f'{v} {k}' if v > 1 else k for k, v in who.items())}]{tgt}"
                  f"   | {weighed}" + (f"  | build choices: {alts}" if alts else "") +
                  (f"  | PLAN next: {plan_next_text(pol, tname)}" if plan_next_text(pol, tname) else "") + "\n")
        n += 1
        if n % 50 == 0:
            log.flush()
    log.close()
    if proc.poll() is None:
        proc.wait(timeout=60)
    r = ladder.result(drill["session"]) or {}
    sides = r.get("sides", [])
    bot = next((s for s in sides if s.get("name") == "WarRoom Bot"), {})
    print(f"Game over after {(r.get('length_s') or 0) / 60:.1f} min. Bot: earned ${bot.get('money_earned', 0):,}, "
          f"units lost {bot.get('units_lost')}, destroyed {bot.get('units_destroyed')}; "
          f"buildings lost {bot.get('buildings_lost')}, destroyed {bot.get('buildings_destroyed')}. "
          f"{n} decisions logged in {out}\\decisions.txt")
    if args.test or not rec.decisions:
        return 0
    # the Decision Explorer of the game just watched: precedents, the real frames, the page
    # (30 Oct) the game's OWN replay, which the trainer writes beside the session file. The old lookup guessed
    # 00000000.rep by name and took a stale game's file: the explorer's pictures were of another game (218 orders vs
    # this game's 2,556). A fallback file is accepted only if it was written after this run started.
    rep = os.path.join(out, "watch.rep")
    if not os.path.isfile(rep):
        for n in (f"00000000_wr{proc.pid}.rep", "00000000.rep"):
            c = os.path.join(ladder.TRAINER, "UserData", "Replays", n)
            if os.path.isfile(c) and os.path.getmtime(c) >= t_start:
                rep = c
                break
    if not os.path.isfile(rep):
        print("no replay of this game was saved: no explorer")
        return 0
    shutil.copyfile(rep, os.path.join(out, "game.rep"))
    # (4 Nov) no second game window after the game: the replay stays saved as game.rep in the run folder
    print("Building the Decision Explorer of this game (a few minutes; you can close the game window)...", flush=True)
    finish(out, rec, model, {"seconds": (r.get("length_s") or 0), "temperature": args.temperature,
                             "what": f"the game you watched: the bot against {args.level} {args.side[7:]}",
                             "plan": {k: plan[k] for k in ("gid", "name", "opp", "general")} if plan else None})
    from bot.explain_film import film
    film(out)
    mark_executed(out)
    print(f"Explorer ready: {build_page(out)}", flush=True)
    # (30 Oct) "what the pro did": the cited pros' own moments filmed from their replays, in the background
    # at idle priority (~11 s a pro game); the page gains a third picture as each pro game is done (reload it)
    subprocess.Popen([sys.executable, "-m", "bot.pro_frames", out], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     stdout=open(os.path.join(out, "pro_frames.log"), "w"), stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
    print("Filming what the pros did at the same moments, in the background (the page fills in; reload it).", flush=True)
    return 0


def mark_executed(out: str, slot: int = 1) -> None:
    """Round trip (30 Oct: "I need to know it's not missing links"): which of the model's orders the game
    really executed, read from the game's own replay. Each decision gets `executed`; the page shows the rest as refused."""
    from collections import Counter
    from bot.command_audit import commands, executed_flags
    path = os.path.join(out, "explain.json")
    D = json.load(open(path, encoding="utf-8"))
    ds = D["decisions"]
    flags = executed_flags([(d["frame"], d["type"]) for d in ds], commands(os.path.join(out, "game.rep"), slot, 10 ** 6))
    refused = Counter()
    for d, ok in zip(ds, flags):
        d["executed"] = bool(ok)
        if not ok:
            refused[d["type"]] += 1
    D["roundtrip"] = {"emitted": len(ds), "executed": int(sum(flags)), "refused": dict(refused.most_common())}
    json.dump(D, open(path, "w", encoding="utf-8"))
    print(f"Round trip: the game executed {sum(flags)} of {len(ds)} orders; refused: {dict(refused.most_common(5))}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
