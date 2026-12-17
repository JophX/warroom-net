"""The bot takes over a real game at a moment (30 Oct): the base of the game analyser and of RL from take-overs.

    python -m bot.takeover MODEL_PT --game GID --slot S --t SECONDS [--play 120] [--runs 4] [--style-games F1,F2]

The trainer plays the real game exactly up to t (warroom.trainer.make_takeover, the War Room app's own take-over
drill), then the model plays slot S through the bridge, and the other side plays on with its real orders (a ghost,
rewritten to survive a game that went differently). Each run's army values, every second as the trainer counts them,
are written next to the real game's from the same moment, so a run can be judged against what really happened: a
move is a blunder when, played from the same moment many times, what follows it goes worse than what follows the
alternative. Runs differ by the model's sampling seed.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, extract as X, ladder  # noqa: E402
from bot.imitate import Policy, game_index, map_name_of, obs_env  # noqa: E402


def gamedata():
    """The app's game data (templates, costs) from the trainer's own files, so it also loads on hosta."""
    from warroom import gamedata as gdm
    t = ladder.TRAINER
    return gdm.get_gamedata({"game_dir": t, "mod_dir": os.path.join(t, "UserData", "GeneralsOnlineGameData"),
                             "generals_dir": os.environ.get("WARROOM_GENERALS") or None})


def make_drill(gid: str, slot: int, t: float) -> dict:
    from warroom import trainer as tr
    idx = game_index()
    me = next(q for q in idx[str(gid)]["players"] if str(q.get("slot")) == str(slot))
    app = SimpleNamespace(buildlib=SimpleNamespace(game=lambda g: idx.get(str(g)), rep_dir=X.PRO_REPLAYS),
                          gamedata=gamedata(), library=None)
    d = tr.make_takeover(app, {"gid": gid}, t, me["name"])
    d["bots"] = [{"slot": int(slot)}]
    return d


def run(model: str, drill: dict, out: str, tag: str, play_s: float, seed: int, temp: float, style_games=None, idle: bool = False):
    d = dict(drill)
    frame = d["takeover"]["frame"]
    d["max_s"] = frame / 60 + play_s
    d["session"] = os.path.join(out, f"{tag}.session.json")
    d.pop("state", None)
    gid, slot = d["source"]["gid"], d["bots"][0]["slot"]
    proc, env = B.start_trainer(d, os.path.join(out, f"{tag}.drill.json"), tag, extra_env=obs_env(model))
    pol = None if idle else Policy(model, seed=seed, temperature=temp, delay_temperature=1.0, map_name=map_name_of(d["map"]),
                                   style_games=style_games)
    n, t0 = 0, time.time()
    while True:
        obs = env.observe(timeout_s=900, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        env.act([B.Order(delay_frames=60)] if idle else pol.act(obs)[:1])     # idle: the control, its side gets no orders
        n += 1
        if obs.header["frame"] > frame + play_s * 60 + 120:
            break
    try:
        proc.wait(timeout=120)
    except Exception:
        proc.kill()
    s = json.load(open(d["session"])) if os.path.isfile(d["session"]) else {}
    return {"decisions": n, "wall_s": round(time.time() - t0, 1), "takeover": s.get("takeover"), "gid": gid, "slot": slot}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--game", required=True)
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--t", type=float, required=True, help="the moment, in seconds of the real game")
    ap.add_argument("--play", type=float, default=120, help="seconds played from the moment")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--style-games", default="", help="(v8) comma-separated npz files: play like their player")
    ap.add_argument("--out", default=os.path.join(ladder.ROOT, "takeover"))
    ap.add_argument("--idle", action="store_true", help="the control: the side gets no orders from the moment on")
    ap.add_argument("--seeds", type=int, default=0, help="this many runs side by side, plus the idle control")
    ap.add_argument("--drill-file", default="", help="(internal) the drill already made")
    a = ap.parse_args(argv)
    out = os.path.join(a.out, f"{a.game}_{a.slot}_{int(a.t)}")
    os.makedirs(out, exist_ok=True)
    if a.drill_file:
        drill = json.load(open(a.drill_file, encoding="utf-8"))
        drill["bots"] = [{"slot": a.slot}]
    else:
        drill = make_drill(a.game, a.slot, a.t)
    if abs(drill["takeover"]["frame"] / 60 - a.t) > 5:      # make_takeover moves a moment past the game's end back into it: not the moment asked for
        print(f"{a.game} slot {a.slot}: the game never reaches {a.t:.0f} s", flush=True)
        return 2
    if a.seeds:           # the drill once, then one process per run
        import subprocess
        base = [sys.executable, "-m", "bot.takeover", a.model, "--game", a.game, "--slot", str(a.slot), "--t", str(a.t), "--play", str(a.play),
                "--temp", str(a.temp), "--out", a.out, "--drill-file", drill["path"]] + (["--style-games", a.style_games] if a.style_games else [])
        def start(extra, tag):      # each run's errors are kept: a failed run must not look like a finished one
            return subprocess.Popen(base + extra, stdout=subprocess.DEVNULL, stderr=open(os.path.join(out, f"{tag}.err.log"), "w"))
        procs = [start(["--seed", str(i)], f"s{i}") for i in range(a.seeds)] + [start(["--idle", "--seed", "999"], "s999")]
        failed = [q.args[-1] for q in procs if q.wait() != 0]
        missing = [i for i in list(range(a.seeds)) + [999] if not os.path.isfile(os.path.join(out, f"s{i}.result.json"))]
        print(f"{a.game} slot {a.slot} at {a.t:.0f} s: {a.seeds + 1 - len(missing)}/{a.seeds + 1} runs wrote a result; failed {failed}", flush=True)
        return 1 if missing else 0
    r = run(a.model, drill, out, f"s{a.seed}", a.play, a.seed, a.temp,
            [f for f in a.style_games.split(",") if f] or None, a.idle)
    r["idle"] = a.idle
    r["real"] = drill["takeover"].get("real")
    json.dump(r, open(os.path.join(out, f"s{a.seed}.result.json"), "w"), indent=1)
    tk = r.get("takeover") or {}
    print(f"take-over of {a.game} slot {a.slot} at {a.t:.0f} s: {r['decisions']} decisions in {r['wall_s']} s; "
          f"session keys {list(tk)[:12]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
