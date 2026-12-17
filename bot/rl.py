"""Practice games (milestone M6, first stage): PPO from the imitation model, anchored to it.
(4 Nov) Not the current RL, which is bot/online.py (actors) + bot/gpu_learner.py (learner); online.py uses only building_lead,
outcome and shape from here. act_dist refuses angle_loc models (see there).

The bot plays the stock computer players through the bridge (several trainer processes in lockstep), and learns
from the result. Three rules keep it honest:
  * one action distribution: `act_dist` both samples an action and scores a given one, so the probability the
    learner uses is exactly the probability the action was played with (`python -m bot.rl check` tests it);
  * the reward is the game's own result (won +1, lost -1, no result 0, from the ladder's result reader, which the
    controls in bot/eval_games.py validated); nothing shaped until it passes the same kind of test;
  * a KL penalty to the imitation model keeps it playing like the players it learned from while it improves.

    venv\\Scripts\\python -m bot.rl check --model D:\\WarRoomEngine\\bot\\models\\d2E\\best.pt
    venv\\Scripts\\python -m bot.rl train --model D:\\WarRoomEngine\\bot\\models\\d2E\\best.pt --level easy
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, ladder, obs_spec as S  # noqa: E402
from bot.imitate import (DELAY_BINS, ENTITY_TARGET, LOC_GRID, OT, POINT, TEMPLATE, History, Net, T, angle_bin,  # noqa: E402
                         bin_angle, make_order, mlp, observation_batch, template_allowed)

E = S.ENTITY.index
OUT = r"D:\WarRoomEngine\bot\rl"
ATTACKS = {OT["attack_object"], OT["force_attack_object"]}
PAD_KEYS = ("ent", "valid", "umask", "since", "ltype")


# ---------------------------------------------------------------- the one action distribution

def _cat_lp(logits, mask, idx):
    """log-probability of idx under softmax(logits) restricted to mask; 0 where idx < 0."""
    lp = torch.log_softmax(logits.float().masked_fill(~mask, -1e9), -1)
    return torch.where(idx >= 0, lp.gather(-1, idx.clamp(min=0)[:, None]).squeeze(-1), torch.zeros_like(lp[:, 0]))


def _sample(logits, mask, gen):
    p = torch.softmax(logits.float().masked_fill(~mask, -1e9), -1)
    return torch.multinomial(p, 1, generator=gen).squeeze(-1)


def masks(net: Net, b: dict, typ: torch.Tensor | None = None):
    """The legality masks every head uses, the same for sampling and scoring."""
    B_ = b["valid"].shape[0]
    omask = b["omask"].clone()
    omask[:, OT["noop"]] = False
    # a build or train order needs something of its own kind to make: otherwise its type is not offered at all
    for t in TEMPLATE:
        none = ~template_allowed(net, b, torch.full((B_,), t, device=omask.device)).any(1)
        omask[none, t] = False
    allowed = template_allowed(net, b, typ) if typ is not None else None
    enemy = (b["ent"][..., E("relation")] == 2) & (b["ent"][..., E("ghost")] == 0) & b["valid"]
    out = {"type": omask}
    if typ is not None:
        out["tmpl"] = allowed
        is_att = torch.isin(typ, torch.tensor(sorted(ATTACKS), device=typ.device))
        out["target"] = torch.where(is_att[:, None], enemy, b["valid"])
    return out


def act_dist(net: Net, b: dict, act: dict | None = None, gen=None, parts: dict | None = None):
    """Sample an action (act=None) or score a given one. Returns (act, logp, value-features c).

    act: type (B,), tmpl (B,) -1 none, units (B, L) 0/1, target (B,) -1 none, loc (B,) -1 none, delay (B,) bin.
    Units are independent Bernoullis over the rows that can take orders; the other heads are categoricals.
    parts (optional dict) receives each head's own log-prob, so drift and clipping can be attributed."""
    if net.angle_bins and getattr(net, "angle_loc", False):
        # (4 Nov) not ported: this M6 copy of the distribution is not the current RL's (bot/online.py, bot/gpu_learner.py), and it
        # lacks the memory core, the map and plan inputs and the Policy masks (online.py's docstring), so it would not give a v6
        # model's log-probabilities even with the rotation read at the click
        raise NotImplementedError("bot/rl.py act_dist cannot score an angle_loc model (cfg angle_loc: the rotation is read at the "
                                  "click). Score it with bot/gpu_learner.py (Recorder kinds angle_at, loc_mass; 6e17ca4, "
                                  "tests/test_gpu_angle_loc.py), which replays imitate.Policy._act as bot/online.Scored does")
    if getattr(net, "hist_split", False):
        raise NotImplementedError("a hist_split net (production heads read a blanked pass) is not supported by bot/rl.py: RL and the GPU learner need the split's recorder first")
    c, ents, m, xy = net.encode(b)
    valid, um = b["valid"], b["umask"]
    Bn, L = valid.shape
    dev = valid.device
    mk = masks(net, b)
    tl = net.type_head(c)
    sampling = act is None
    if sampling:
        act = {"type": _sample(tl, mk["type"], gen)}
    typ = act["type"]
    lp = _cat_lp(tl, mk["type"], typ)
    put = (lambda k, v: parts.__setitem__(k, v)) if parts is not None else (lambda k, v: None)
    put("type", lp)
    is_t = torch.isin(typ, torch.tensor(sorted(TEMPLATE), device=dev))
    is_u = typ == OT["queue_upgrade"]
    mk = masks(net, b, typ)
    zero_units = torch.zeros(Bn, L, device=dev)
    first = net.heads(c, ents, m, xy, valid, typ, torch.full_like(typ, -1), zero_units)
    if sampling:
        tm = _sample(first["tmpl"], mk["tmpl"], gen)
        up = _sample(first["upg"], torch.ones_like(first["upg"], dtype=torch.bool), gen)
        act["tmpl"] = torch.where(is_t, tm, torch.where(is_u, up, torch.full_like(tm, -1)))
    tmpl = act["tmpl"]
    none = torch.full_like(tmpl, -1)
    x = _cat_lp(first["tmpl"], mk["tmpl"], torch.where(is_t, tmpl, none))       # each head scores only its rows
    x = x + _cat_lp(first["upg"], torch.ones_like(first["upg"], dtype=torch.bool), torch.where(is_u, tmpl, none))
    put("template", x)
    lp = lp + x
    second = net.heads(c, ents, m, xy, valid, typ, torch.where(is_t, tmpl, torch.full_like(tmpl, -1)), zero_units)
    if net.pointer:
        if sampling:
            act["useq"], _ = net.unit_decode(second["ctx_units"], ents, um, gen=gen)
        seq = act["useq"]
        m_ = (seq >= 0).sum(1)
        K = int(m_.max()) if Bn else 0
        lg, msk = net.unit_teacher(second["ctx_units"], ents, um, seq[:, :K])
        lg = torch.log_softmax(lg.float().masked_fill(~msk, -1e9), -1)
        steps = torch.arange(K + 1, device=dev).unsqueeze(0)
        tgt = torch.cat([seq[:, :K], torch.full_like(seq[:, :1], -1)], 1)
        tgt = torch.where(steps < m_.unsqueeze(1), tgt, torch.full_like(tgt, L))
        take = (steps <= m_.unsqueeze(1)) & um.any(1, keepdim=True)
        x = (lg.gather(2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) * take).sum(1)
        hot = torch.zeros(Bn, L + 1, device=dev)
        hot.scatter_(1, torch.where(seq >= 0, seq, L), 1.0)
        hot = hot[:, :L]
        act["units"] = hot
    else:
        ul = second["units"].float()
        if sampling:
            u = torch.rand(Bn, L, device=dev, generator=gen)
            act["units"] = ((u < torch.sigmoid(ul)) & um).float()
        hot = act["units"] * um
        x = ((hot * F.logsigmoid(ul) + (1 - hot) * F.logsigmoid(-ul)) * um).sum(1)
    put("units", x)
    lp = lp + x
    out = net.heads(c, ents, m, xy, valid, typ, torch.where(is_t, tmpl, torch.full_like(tmpl, -1)), hot)
    needs_t = torch.isin(typ, torch.tensor(sorted(ENTITY_TARGET), device=dev)) & mk["target"].any(1)
    needs_p = torch.isin(typ, torch.tensor(sorted(POINT), device=dev))
    full = torch.ones_like(out["loc"], dtype=torch.bool)
    if sampling:
        act["target"] = torch.where(needs_t, _sample(out["target"], mk["target"] | ~needs_t[:, None], gen), torch.full_like(typ, -1))
        act["loc"] = torch.where(needs_p, _sample(out["loc"], full, gen), torch.full_like(typ, -1))
        act["delay"] = _sample(out["delay"], torch.ones_like(out["delay"], dtype=torch.bool), gen)
    if net.angle_bins:                  # (an angle_loc model was refused above)
        is_c = typ == OT["construct"]
        if sampling:
            act["angle"] = torch.where(is_c, _sample(out["angle"], torch.ones_like(out["angle"], dtype=torch.bool), gen),
                                       torch.full_like(typ, -1))
        x = _cat_lp(out["angle"], torch.ones_like(out["angle"], dtype=torch.bool), torch.where(is_c, act["angle"], torch.full_like(typ, -1)))
        put("angle", x)
        lp = lp + x
    for k, x in (("target", _cat_lp(out["target"], mk["target"] | ~needs_t[:, None], torch.where(needs_t, act["target"], torch.full_like(typ, -1)))),
                 ("point", _cat_lp(out["loc"], full, torch.where(needs_p, act["loc"], torch.full_like(typ, -1)))),
                 ("delay", _cat_lp(out["delay"], torch.ones_like(out["delay"], dtype=torch.bool), act["delay"]))):
        put(k, x)
        lp = lp + x
    return act, lp, c


def to_order(act: dict, obs) -> tuple:
    """The sampled action as a bridge order (built by imitate.make_order, as the bot does), and the ids it moved."""
    typ = int(act["type"][0])
    rows = ([int(x) for x in act["useq"][0] if x >= 0] if "useq" in act
            else torch.nonzero(act["units"][0] > 0).squeeze(1).tolist())[:S.MAX_UNITS]
    ang = int(act["angle"][0]) if "angle" in act else -1
    o = make_order(typ, rows, int(act["tmpl"][0]), int(act["target"][0]), int(act["loc"][0]), ang,
                   int(DELAY_BINS[int(act["delay"][0])]))
    return o, [obs.ids[r] for r in rows if r < len(obs.ids)]


def collate(samples: list[dict], dev: str) -> dict:
    """Stack single-observation batches (entity rows padded to the longest)."""
    L = max(s["valid"].shape[1] for s in samples)
    out = {}
    for k in samples[0]:
        xs = [s[k] for s in samples]
        if k in PAD_KEYS or k == "units":
            fill = 9 if k == "ltype" else 0     # ltype pads with "no order"; recomputed below
            xs = [F.pad(x, (0, 0, 0, L - x.shape[1]) if x.dim() == 3 else (0, L - x.shape[1]), value=fill) for x in xs]
        out[k] = torch.cat(xs).to(dev, non_blocking=True)
    out["ltype"] = out["ltype"].masked_fill(~out["valid"], T)
    return out


class ActorCritic(nn.Module):
    def __init__(self, net: Net):
        super().__init__()
        self.net = net
        self.value = mlp(net.d, net.d, 1)

    def forward(self, b, act=None, gen=None):
        act, lp, c = act_dist(self.net, b, act, gen)
        return act, lp, self.value(c.float()).squeeze(-1)


def load(path: str, dev: str) -> Net:
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = Net(**ck["cfg"]).to(dev)
    net.load_state_dict(ck["state"])
    return net, ck["cfg"]


# ---------------------------------------------------------------- check: sampling and scoring agree

def check(args):
    """Play a short game with sampling, then re-score every action in one batch: the two log-probabilities must
    match. Also: an update with a positive advantage must raise the action's probability."""
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, _ = load(args.model, dev)
    net.eval()
    gen = torch.Generator(device=dev).manual_seed(0)
    out = os.path.join(OUT, "check")
    os.makedirs(out, exist_ok=True)
    drill = game_drill(out, "chk", "easy", 0, 120)
    proc = launch(drill, "chk")
    env, hist, prev, last = B.Env("chk"), History(), T, None
    samples, acts, lps = [], [], []
    while True:
        obs = env.observe(timeout_s=300, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        f = obs.header["frame"]
        b = observation_batch(obs, prev, min(600, f - last) if last is not None else min(600, f), dev, hist)
        if b["valid"].shape[1] == 0:
            env.act([B.Order(delay_frames=30)])
            continue
        with torch.no_grad():
            a, lp, _ = act_dist(net, b, None, gen)
        o, moved = to_order(a, obs)
        samples.append({k: v.cpu() for k, v in b.items()} | {"units": a["units"].cpu()})
        acts.append({k: v.cpu() for k, v in a.items()})
        lps.append(float(lp))
        hist.record(f, int(a["type"][0]), moved)
        prev, last = int(a["type"][0]), f
        env.act([o])
    proc.wait(timeout=600)
    bt = collate(samples, dev)
    keys = [k for k in ("type", "tmpl", "target", "loc", "delay", "useq", "angle") if k in acts[0]]
    at = {k: torch.cat([a[k] for a in acts]).to(dev) for k in keys}
    at["units"] = bt.pop("units")
    with torch.no_grad():
        _, lp2, _ = act_dist(net, bt, at)
    d = (lp2.cpu() - torch.tensor(lps)).abs()
    print(f"{len(lps)} sampled actions; |log p sampled - log p re-scored|: max {d.max():.2e}, mean {d.mean():.2e}")
    ok1 = bool(d.max() < 1e-3)
    # positive advantage raises the probability
    net.train()
    opt = torch.optim.SGD(net.parameters(), lr=1e-3)
    sub = slice(0, min(64, len(lps)))
    bs = {k: v[sub] for k, v in bt.items()}
    as_ = {k: v[sub] for k, v in at.items()}
    _, before, _ = act_dist(net, bs, as_)
    (-before.mean()).backward()
    opt.step()
    with torch.no_grad():
        _, after, _ = act_dist(net, bs, as_)
    up = float((after - before.detach()).mean())
    ok2 = up > 0
    print(f"one step with positive advantage: mean log p change {up:+.4f}")
    print("CHECK", "PASSED" if ok1 and ok2 else "FAILED")
    return 0 if ok1 and ok2 else 1


# ---------------------------------------------------------------- games

def game_drill(out: str, tag: str, level: str, g: int, max_s: float) -> dict:
    sides = ["FactionGLA", "FactionChina", "FactionAmerica"]
    d = {"title": "rl", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
         "max_s": max_s, "seed": 5000 + g, "you_slot": 0, "holograms": False, "steps": [],
         "session": os.path.join(out, f"{tag}.session.json"),
         "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
         "ais": [{"slot": 2, "level": level, "faction": sides[g % 3], "start": 1 - g % 2, "color": 1}]}
    with open(os.path.join(out, f"{tag}.drill.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return d


def launch(drill: dict, tag: str):
    dp = drill["session"].replace(".session.json", ".drill.json")
    return subprocess.Popen([os.path.join(ladder.TRAINER, "WarRoomTrainer.exe"), "-wrdrill", dp, "-nologo", "-win",
                             "-xres", "800", "-yres", "600", "-wrhidden", "-noaudio", "-wrfast", "-wrgym", tag],
                            cwd=ladder.TRAINER, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)


def _jsonl_sides(session_path: str) -> dict[str, dict]:
    """(E1) The 30-second sample lines the engine appends to <session>.samples.jsonl as it goes, by side name. They
    survive a game killed before its session was written (a resignation). A side is the same dict shape as in the
    session ("name", "samples" = [t, buildings, units, cash, spent]), plus per-sample extras under "samples_full"."""
    out: dict[str, dict] = {}
    try:
        with open(session_path + ".samples.jsonl", encoding="utf-8") as f:
            for ln in f:
                try:
                    s = json.loads(ln)
                except ValueError:
                    continue          # a torn last line
                side = out.setdefault(s.get("name", ""), {"name": s.get("name", ""), "side": s.get("side"),
                                                          "samples": [], "samples_full": []})
                side["samples"].append([s["t"], s["buildings"], s["units"], s["cash"], s["spent"]])
                side["samples_full"].append(s)
    except OSError:
        pass
    return out


def outcome(session_path: str, bot_name: str = "WarRoom Bot") -> tuple[float, dict]:
    """The game's result for the bot (+1 won, -1 lost, 0 no result) and both sides' 30-second samples."""
    r = ladder.result(session_path, keep_you=bot_name != "WarRoom Bot") or {}
    sides = r.get("sides", [])
    bot = next((i for i, s in enumerate(sides) if s.get("name") == bot_name), None)
    other = next((i for i, s in enumerate(sides) if i != bot), None)
    info = {"bot": sides[bot] if bot is not None else {}, "foe": sides[other] if other is not None else {}}
    # (E1) no session (resigned) or a side without samples: use the engine's .samples.jsonl lines
    if not info["bot"].get("samples") or not info["foe"].get("samples"):
        jl = _jsonl_sides(session_path)
        for key, name in (("bot", bot_name), ("foe", None)):
            if info[key].get("samples"):
                continue
            pick = jl.get(name) if name is not None else next((v for k, v in jl.items() if k != bot_name), None)
            if pick:
                info[key] = {**info[key], **pick}
    if r.get("winner") is None or bot is None:
        return 0.0, info
    return (1.0 if r["winner"] == bot else -1.0), info


def building_lead(info: dict, t: float) -> float:
    """Own buildings minus the opponent's at game time t (true counts, from the 30-second samples). The side
    ahead at 4+ minutes wins 77-82% of 327 decided computer-vs-computer games (validated 28 Oct)."""
    def at(side):
        last = None
        for s in side.get("samples", []):
            if s[0] <= t:
                last = s
        return last[1] if last else 0
    return float(at(info["bot"]) - at(info["foe"]))


def shape(traj: list[dict], info: dict, coef: float, gamma: float, ref_s=None):
    """Potential-based shaping, exactly as Ng, Harada & Russell (1999): the reward after decision t gains
    coef x (gamma * phi(t+1) - phi(t)), with phi = the building lead and phi = 0 after the last decision. Its
    discounted sum over a game is -coef x phi(first decision), a constant the policy can't change, so it moves
    credit earlier without changing which policy is best. (The first version left the final lead in the reward:
    a game that ran out the clock with more buildings paid; Argon caught it, round 7.)"""
    phi = [building_lead(info, s["f"] / 60.0) for s in traj] + [0.0]
    for t, s in enumerate(traj):
        # ref_s (--time-discount): the step to the next decision discounts by gamma^(dt/ref_s), as the advantages do
        g = gamma if ref_s is None or t + 1 >= len(traj) else gamma ** ((traj[t + 1]["f"] - s["f"]) / 60.0 / ref_s)
        s["reward"] += coef * (g * phi[t + 1] - phi[t])


class Game:
    """One environment: a trainer process and the bot's running state in it."""

    def __init__(self, out: str, tag: str, level: str, g: int, max_s: float):
        self.drill = game_drill(out, tag, level, g, max_s)
        self.proc = launch(self.drill, tag)
        self.env = B.Env(tag)
        self.hist, self.prev, self.last = History(), T, None
        self.traj = []
        self.done = False

    def poll(self):
        """The next observation if the trainer published one; 'over' when the game ended."""
        h = self.env.header()
        if h["obs_seq"] == self.env.seen:
            return "over" if self.proc.poll() is not None else None
        obs = self.env.observe(timeout_s=5)
        return "over" if obs is None else obs


def rollout(ac: ActorCritic, ref: Net, level: str, n_env: int, max_s: float, it: int, gen, dev: str,
            shaping: float = 0.0, timeout_reward: float = 0.0, gamma: float = 0.999) -> tuple[list, list]:
    """n_env full games in parallel; returns every decision (with its log-prob, value and reference log-prob) and
    each game's result with both sides' end-of-game numbers."""
    out = os.path.join(OUT, "games", f"it{it:04d}")
    os.makedirs(out, exist_ok=True)
    games = [Game(out, f"rl{it % 100}_{k}", level, it * n_env + k, max_s) for k in range(n_env)]
    for k, g in enumerate(games):
        g.k = k
    results = []
    while not all(g.done for g in games):
        ready = []
        for g in games:
            if g.done:
                continue
            o = g.poll()
            if o == "over":
                g.done = True
                g.proc.wait(timeout=120)
                r, info = outcome(g.drill["session"])
                if g.traj:
                    if shaping:
                        shape(g.traj, info, shaping, gamma)
                    # a game that runs out the clock is worth timeout_reward (0 = like a draw; -1 = like a loss)
                    g.traj[-1]["reward"] += r if r != 0 else timeout_reward
                    g.traj[-1]["last"] = True
                info["game"], info["session"] = g.k, g.drill["session"]   # results arrive in end order: keep who
                info["terminal"] = r if r != 0 else timeout_reward
                results.append((r, info))
            elif o is not None:
                ready.append((g, o))
        if not ready:
            time.sleep(0.002)
            continue
        items = []
        for g, obs in ready:
            f = obs.header["frame"]
            b = observation_batch(obs, g.prev, min(600, f - g.last) if g.last is not None else min(600, f), dev, g.hist)
            if b["valid"].shape[1] == 0:
                g.env.act([B.Order(delay_frames=30)])
                continue
            items.append((g, obs, f, b))
        if not items:
            continue
        # every waiting game answered in one pass (padding doesn't change a row's distribution: `check` scores
        # padded batches against single-game sampling)
        bb = collate([x[3] for x in items], dev)
        with torch.no_grad():
            a, lp, v = ac(bb, None, gen)
            _, lref, _ = act_dist(ref, bb, a)
        for i, (g, obs, f, b) in enumerate(items):
            n_i = b["valid"].shape[1]
            ai = {k: (x[i:i + 1, :n_i] if k == "units" else x[i:i + 1]) for k, x in a.items()}
            o, moved = to_order(ai, obs)
            g.traj.append({"b": {k: x.cpu() for k, x in b.items()}, "act": {k: x.cpu() for k, x in ai.items()},
                           "lp": float(lp[i]), "lref": float(lref[i]), "v": float(v[i]), "reward": 0.0, "last": False, "f": f, "game": g.k})
            g.hist.record(f, int(ai["type"][0]), moved)
            g.prev, g.last = int(ai["type"][0]), f
            g.env.act([o])
    return [s for g in games for s in g.traj], results


# ---------------------------------------------------------------- monitors (fail fast; human prior as the referee)

PHASES = [0, 2, 4, 6, 10, 15, 25, 60]     # game minutes: the order mix is compared within each window


def phase_of(frame: float) -> int:
    m = frame / 3600.0
    return max(0, min(len(PHASES) - 2, int(np.searchsorted(PHASES, m, side="right") - 1)))


def human_baseline(folder: str, faction: int, pool: int, seed: int = 0) -> dict:
    """What top players of this faction do, from their extracted games, per game-time window: the order-type mix,
    its natural spread (the time-matched KL of `pool`-game samples of real games against the whole mix: the 95th
    percentile is the alarm line), and orders per game minute."""
    import glob
    games, apm = [], []
    for f in glob.glob(os.path.join(folder, "*.npz")):
        d = np.load(f)
        if int(d["scalars"][0][S.SCALAR.index("faction")]) != faction or len(d["type"]) < 20:
            continue
        h = np.zeros((len(PHASES) - 1, T))
        np.add.at(h, ([phase_of(x) for x in d["frame"]], d["type"]), 1)
        games.append(h)
        apm.append(len(d["type"]) / max(1.0, d["frame"][-1] / 3600.0))
    H = np.array(games)
    tot = H.sum(0)
    p = (tot + 0.5) / (tot.sum(1, keepdims=True) + 0.5 * T)
    covered = tot.sum(1) >= 200                 # windows the top players' games actually reach
    rng = np.random.default_rng(seed)
    base = {"p": p, "covered": covered, "games": len(H), "apm": float(np.median(apm)), "apm95": float(np.percentile(apm, 95))}
    kls = [type_kl(H[rng.choice(len(H), pool, replace=False)].sum(0), base) for _ in range(500)]
    base["kl95"] = float(np.percentile(kls, 95))
    return base


def type_kl(h: np.ndarray, base: dict) -> float:
    """Time-matched divergence of an order-type mix (windows x types counts) from the top players': KL in each
    window they cover, weighted by how many of the sample's orders fall in it."""
    out, n = 0.0, 0.0
    for w in np.flatnonzero(base["covered"]):
        c = h[w]
        if c.sum() == 0:
            continue
        q = (c + 0.5) / (c.sum() + 0.5 * len(c))
        out += c.sum() * float((q * np.log(q / base["p"][w])).sum())
        n += c.sum()
    return out / max(1.0, n)


def monitor(traj: list[dict], results: list, base: dict) -> dict:
    """The behavioural checks logged every iteration (Constraint 1): outcomes, time-matched order-type mix vs top
    players, orders per minute, shaped return vs real wins, and the games to look at (highest shaped return, no win)."""
    h = np.zeros((len(PHASES) - 1, T))
    for s in traj:
        h[phase_of(s["f"]), int(s["act"]["type"][0])] += 1
    used = h.sum(0)
    p_all = base["p"].mean(0)
    freq = used / max(1.0, used.sum())
    over = [t for t in np.argsort(-(freq / p_all)) if used[t] > 0][:3]
    minutes, shaped = {}, {}
    for s in traj:
        minutes[s["game"]] = max(minutes.get(s["game"], 0.0), s["f"] / 3600.0)
        shaped[s["game"]] = shaped.get(s["game"], 0.0) + s["reward"]
    for r, inf in results:
        shaped[inf["game"]] = shaped.get(inf["game"], 0.0) - inf["terminal"]
    no_win = [(shaped.get(inf["game"], 0.0), inf["session"]) for r, inf in results if r <= 0]
    n = max(1, len(results))
    return {"timeout_rate": sum(1 for r, _ in results if r == 0) / n,
            "type_kl": type_kl(h, base), "type_kl95_human": base["kl95"],
            "overused": [f"{S.ORDERS[t]} x{freq[t] / p_all[t]:.1f}" for t in over],
            "apm": len(traj) / max(1e-6, sum(minutes.values())), "apm_human": base["apm"], "apm95_human": base["apm95"],
            "shaped_per_game": float(np.mean(list(shaped.values()))) if shaped else 0.0,
            "look_at": [os.path.basename(x[1]).replace(".session.json", ".rep") for x in sorted(no_win, reverse=True)[:2]]}


def token_batches(lens: np.ndarray, bs: int, tokens: int) -> list[np.ndarray]:
    """Shuffled minibatches whose padded size (decisions x longest entity list) stays under `tokens`: late-game
    decisions carry hundreds of objects, and a fixed-size batch padded to the longest overflowed the GPU's 8 GB.
    Similar lengths go together (sorted within shuffled windows), so little is padding."""
    perm = np.random.permutation(len(lens))
    out = []
    for w in range(0, len(perm), 16 * bs):
        win = perm[w:w + 16 * bs]
        win = win[np.argsort(lens[win], kind="stable")]
        cur = []
        for j in win:
            if cur and (len(cur) + 1 > bs or (len(cur) + 1) * max(lens[cur].max(), lens[j]) > tokens):
                out.append(np.array(cur))
                cur = []
            cur.append(j)
        if cur:
            out.append(np.array(cur))
    np.random.shuffle(out)
    return out


def train(args):
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False     # full precision: the ratio exp(lp - old) sums hundreds of terms
    torch.backends.cudnn.allow_tf32 = False
    net, cfg = load(args.model, dev)
    ref = copy.deepcopy(net).eval()                   # the anchor is always the imitation model
    for p in ref.parameters():
        p.requires_grad_(False)
    ac = ActorCritic(net).to(dev)
    if args.init:                                     # resume a practice run: its policy and value head
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        ac.net.load_state_dict(ck["state"])
        if "value" in ck:
            ac.value.load_state_dict(ck["value"])
        print(f"resumed from {args.init} (iteration {ck.get('iter')})", flush=True)
    opt = torch.optim.AdamW(ac.parameters(), lr=args.lr, weight_decay=0.0)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    run = os.path.join(OUT, time.strftime("run_%Y%m%d_%H%M%S") + f"_{args.level}")
    os.makedirs(run, exist_ok=True)
    log = open(os.path.join(run, "log.jsonl"), "a", encoding="utf-8")
    base = human_baseline(args.human, D2.USA, args.envs)
    print(f"human baseline: {base['games']} top-USA games; order-mix alarm KL {base['kl95']:.3f}; "
          f"orders/min median {base['apm']:.0f}, p95 {base['apm95']:.0f}", flush=True)
    alarms = {"timeouts": 0, "order_mix": 0}
    start_kl = None      # the starting policy's own distance from the top players (the imitation model is itself
                         # far from them in closed loop: 0.58 vs 0.048 natural spread, measured 28 Oct), so the alarm
                         # is practice moving it 50% further from human play than where it started
    for it in range(args.iters):
        t0 = time.time()
        ac.eval()
        traj, results = rollout(ac, ref, args.level, args.envs, args.minutes * 60, it, gen, dev, args.shaping,
                                args.timeout_reward, args.gamma)
        n = len(traj)
        # rewards: the result at each game's last decision, minus the KL penalty at every decision
        rew = np.array([s["reward"] - args.kl * (s["lp"] - s["lref"]) for s in traj], np.float32)
        val = np.array([s["v"] for s in traj], np.float32)
        last = np.array([s["last"] for s in traj])
        adv, gae = np.zeros(n, np.float32), 0.0
        for i in range(n - 1, -1, -1):
            nv = 0.0 if last[i] else val[i + 1] if i + 1 < n else 0.0
            delta = rew[i] + args.gamma * nv - val[i]
            gae = delta + (0.0 if last[i] else args.gamma * args.lam * gae)
            adv[i] = gae
        ret = adv + val
        advn = (adv - adv.mean()) / (adv.std() + 1e-8)
        ac.train()
        stats = {"pg": 0.0, "v": 0.0, "kl_old": 0.0, "clip": 0.0, "steps": 0}
        lens = np.array([s["b"]["valid"].shape[1] for s in traj])
        for _ in range(args.epochs):
            for idx in token_batches(lens, args.bs, args.tokens):
                bt = collate([traj[j]["b"] | {"units": traj[j]["act"]["units"]} for j in idx], dev)
                at = {k: torch.cat([traj[j]["act"][k] for j in idx]).to(dev)
                      for k in ("type", "tmpl", "target", "loc", "delay", "useq", "angle") if k in traj[idx[0]]["act"]}
                at["units"] = bt.pop("units")
                _, lp, v = ac(bt, at)
                old = torch.tensor([traj[j]["lp"] for j in idx], device=dev)
                A = torch.tensor(advn[idx], device=dev)
                R = torch.tensor(ret[idx], device=dev)
                ratio = torch.exp(lp.float() - old)
                pg = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                vl = F.mse_loss(v.float(), R)
                loss = pg + 0.5 * vl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()
                stats["pg"] += float(pg.detach()); stats["v"] += float(vl.detach()); stats["steps"] += 1
                stats["kl_old"] += float((old - lp.float()).mean()); stats["clip"] += float(((ratio - 1).abs() > args.clip).float().mean())
        k = max(1, stats.pop("steps"))
        # what to watch for gaming the shaping: buildings it builds vs what it destroys
        bot_side = [inf["bot"] for _, inf in results]
        mon = monitor(traj, results, base)
        alarms["timeouts"] = alarms["timeouts"] + 1 if mon["timeout_rate"] >= args.stop_timeouts else 0
        if start_kl is None:
            start_kl = max(mon["type_kl"], base["kl95"])
        mon["type_kl_alarm_line"] = 1.5 * start_kl
        alarms["order_mix"] = alarms["order_mix"] + 1 if mon["type_kl"] > 1.5 * start_kl else 0
        rec = {"iter": it, "games": len(results), "won": sum(r > 0 for r, _ in results), "lost": sum(r < 0 for r, _ in results),
               "buildings_built": float(np.mean([b_.get("buildings_built") or 0 for b_ in bot_side])),
               "buildings_destroyed": float(np.mean([b_.get("buildings_destroyed") or 0 for b_ in bot_side])),
               "units_lost": float(np.mean([b_.get("units_lost") or 0 for b_ in bot_side])),
               "units_destroyed": float(np.mean([b_.get("units_destroyed") or 0 for b_ in bot_side])),
               "decisions": n, "kl_to_imitation": float(np.mean([s["lp"] - s["lref"] for s in traj])),
               **{kk: round(vv / k, 4) for kk, vv in stats.items()}, "s": round(time.time() - t0), "monitor": mon}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        for name, cnt in alarms.items():
            if cnt >= args.stop_after:
                print(f"STOPPED at iteration {it}: {name} alarm {cnt} iterations in a row "
                      f"(timeouts {mon['timeout_rate']:.0%}; order-mix KL {mon['type_kl']:.3f}, alarm line "
                      f"{mon['type_kl_alarm_line']:.3f}; over-used {mon['overused']}). Look at: {mon['look_at']}", flush=True)
        ck = {"cfg": cfg, "state": ac.net.state_dict(), "value": ac.value.state_dict(), "iter": it}
        torch.save(ck, os.path.join(run, "last.pt"))
        if (it + 1) % 10 == 0:
            torch.save(ck, os.path.join(run, f"it{it + 1:03d}.pt"))
        if any(cnt >= args.stop_after for cnt in alarms.values()):
            torch.save(ck, os.path.join(run, f"stopped_it{it + 1:03d}.pt"))
            break


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.rl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True, help="the imitation model: the start, and always the KL anchor")
    t.add_argument("--init", default="", help="resume from a practice checkpoint")
    t.add_argument("--level", default="easy")
    t.add_argument("--envs", type=int, default=8)
    t.add_argument("--minutes", type=float, default=15)
    t.add_argument("--iters", type=int, default=50)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--bs", type=int, default=256)
    t.add_argument("--tokens", type=int, default=12000, help="padded entity rows per minibatch (GPU memory cap)")
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--kl", type=float, default=0.02)
    t.add_argument("--gamma", type=float, default=0.999)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--shaping", type=float, default=0.05, help="reward per building of lead change (0 = result only)")
    t.add_argument("--timeout-reward", type=float, default=0.0, help="what a game that runs out the clock is worth")
    t.add_argument("--human", default=r"D:\WarRoomEngine\bot\data\Vendetta_ZH_v1_3600s", help="top players' extracted games")
    t.add_argument("--stop-timeouts", type=float, default=0.7, help="alarm when this share of games runs out the clock")
    t.add_argument("--stop-after", type=int, default=3, help="stop after an alarm this many iterations in a row")
    t.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    return check(args) if args.cmd == "check" else train(args)


if __name__ == "__main__":
    sys.exit(main())
