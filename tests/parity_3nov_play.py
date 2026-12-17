"""Part B (play side) of the 3 Nov parity audit: what pass_18 is actually handed in a live game on the play engine.

    python tests/parity_3nov_play.py --model pass_18.pt --gid 3596495 --slot 0 --frames 1800,5400 --out DIR [--decisions 3]

For each frame F: a take-over drill of the real game at F (bot.takeover.make_drill, the replay plays exactly up to F), the play
engine (WARROOM_TRAINER_EXE, e1u) with a bot seat over the bridge (the same start_trainer / TcpEnv path the games use), and a
Policy built the way the gate games build theirs (refusal_count.game: roll_flags, plan from pick_plan, no style games). Nothing
in the Policy is changed: three wrappers only record
  - the Observation the bridge parsed (every field, as the bridge gave it),
  - the batch dict handed to Net.encode (what the model really sees: observation_batch + Policy.extra),
  - the type logits the first sample was drawn from (the final order-type mask, after all play-time rules).
The first N decisions per run are written to DIR/<gid>_<slot>_<F>.pkl. tests/parity_3nov_compare.py compares them with the rows.
Runs on hosta (Wine) or the PC.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, imitate as I, takeover as TK  # noqa: E402
from bot.imitate import Policy, map_name_of, obs_env, pick_plan  # noqa: E402
from bot.policy_flags import roll_flags  # noqa: E402


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy() if x.dtype in (torch.bfloat16, torch.float16) else x.detach().cpu().numpy()
    return np.asarray(x)


def obs_dump(obs) -> dict:
    out = {}
    for k, v in vars(obs).items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, dict):
            out[k] = dict(v)
    return out


def own_plan(gid: str, slot: int):
    """The plan of this very game (plans.npz row), so z_bo / z_cum / z_done can be compared with the row they were trained on."""
    z = np.load(I.PLANS)
    hit = np.nonzero((z["gid"] == str(gid)) & (z["slot"] == int(slot)))[0]
    if not len(hit):
        return None
    i = int(hit[0])
    return {"bo": z["bo"][i], "cum": z["cum"][i], "gid": str(z["gid"][i]), "name": str(z["name"][i]), "opp": str(z["opp"][i]), "general": str(z["general"][i])}


def run_one(model: str, gid: str, slot: int, frame: int, out_dir: str, decisions: int, tag: str, seed: int = 0, play_s: float = 12,
            plan_mode: str = "own") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    drill = TK.make_drill(gid, slot, frame / 60.0)
    d = dict(drill)
    tk_frame = d["takeover"]["frame"]
    d["max_s"] = tk_frame / 60 + play_s
    d["session"] = os.path.join(out_dir, f"{tag}.session.json")
    d.pop("state", None)
    proc, env = B.start_trainer(d, os.path.join(out_dir, f"{tag}.drill.json"), tag, extra_env=obs_env(model))
    map_name = I.game_index()[str(gid)]["map"]      # what the gate games are told (--map-name); map_name_of(d["map"]) gives "maps" here
    rec_map_name_of = map_name_of(d["map"])
    plan = (own_plan(gid, slot) if plan_mode == "own" else None) or pick_plan(map_name, "USA", "USA", rng=np.random.default_rng(seed), general="USA")
    pol = Policy(model, plan=plan, seed=seed, temperature=0.8, map_name=map_name, **roll_flags(True))
    rec = {"gid": gid, "slot": slot, "req_frame": frame, "takeover_frame": tk_frame, "plan_gid": (plan or {}).get("gid"), "map_name": map_name, "map_name_of_drill": rec_map_name_of, "plan_mode": plan_mode, "decisions": []}
    cur = {}
    enc0 = pol.net.encode

    def enc(b):
        cur["b"] = {k: to_np(v).copy() for k, v in b.items() if isinstance(v, torch.Tensor)}
        return enc0(b)
    pol.net.encode = enc
    samp0 = pol._sample

    def samp(logits, temp=None):
        if "type_logits" not in cur:
            cur["type_logits"] = to_np(logits).copy()
        return samp0(logits, temp)
    pol._sample = samp
    n = 0
    try:
        while n < decisions:
            obs = env.observe(timeout_s=900, alive=lambda: proc.poll() is None)
            if obs is None:
                break
            cur.clear()
            od = obs_dump(obs)
            orders = pol.act(obs)
            rec["decisions"].append({"frame": int(obs.header["frame"]), "obs": od, "b": cur.get("b"), "type_logits": cur.get("type_logits"),
                                     "orders": [vars(o) for o in orders[:1]]})
            env.act(orders[:1])
            n += 1
    finally:
        try:
            proc.wait(timeout=60)
        except Exception:
            proc.kill()
        for r in (B.reap_explorers(proc) if hasattr(B, "reap_explorers") else []):
            pass
    with open(os.path.join(out_dir, f"{tag}.pkl"), "wb") as f:
        pickle.dump(rec, f)
    return {"tag": tag, "n": n, "frames": [x["frame"] for x in rec["decisions"]], "takeover_frame": tk_frame}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gid", required=True)
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decisions", type=int, default=3)
    ap.add_argument("--plan", default="own", choices=["own", "library"])
    ap.add_argument("--play-s", type=float, default=12)
    a = ap.parse_args(argv)
    for fr in [int(x) for x in a.frames.split(",")]:
        t0 = time.time()
        try:
            r = run_one(a.model, a.gid, a.slot, fr, a.out, a.decisions, f"{a.gid}_{a.slot}_{fr}", play_s=a.play_s, plan_mode=a.plan)
        except Exception as e:
            r = {"tag": f"{a.gid}_{a.slot}_{fr}", "error": f"{type(e).__name__}: {e}"[:300]}
        r["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    sys.exit(main())
