"""Why the bot did what it did (28 Oct): a game, every decision explained.

    python -m bot.explain_game --model C:\\WarRoomBot\\models\\v2_full\\demo.pt      # plays a new game and explains it
    (bot/watch.py records the game you watch the same way, and builds the same page after it)

For each decision: what it saw, the orders it weighed with their probabilities, which building or unit, and the three
most similar moments from real top players' games (the same model's view of the situation, nearest by cosine): who,
which game, when, and what they did there. Then bot/explain_film.py films the real game at every decision (before and
about 1.5 s after), and build_page() writes the Decision Explorer.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, ladder, obs_spec as S  # noqa: E402
from bot.imitate import Data, Net, Policy  # noqa: E402

OUT = r"C:\WarRoomBot\explain"
PLACE_NEAR = 0.05           # 30 Oct: ~115 x 135 world units: "the same spot" for a placed order
PREC_K = 300                            # the most similar top-player moments each decision is compared with
DATA = r"C:\WarRoomBot\data\all_maps_v4"  # 29 Oct: the widest entity rows (48); a v2/v3 model's narrower `cont` list
                                         # still indexes fine into it. Pointing this at all_maps_v2 (40-wide) crashed
                                         # any v3+ model here (CUDA index-out-of-bounds in net.encode's ent[..., cont]).
INDEX = r"C:\WarRoomBot\wrdata\builds\index.json"
VENDETTA = "[RANK] Vendetta ZH v1"
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "explain_page.html")
E = S.ENTITY.index

# order types in a player's words
PLAIN = {"noop": "Wait", "move": "Move", "attack_object": "Attack", "attack_move": "Attack-move", "stop": "Stop",
         "guard_position": "Guard an area", "scatter": "Scatter", "force_attack_ground": "Force-fire at the ground",
         "waypoint": "Add a waypoint", "force_attack_object": "Force-fire at", "guard_object": "Guard",
         "queue_unit": "Train", "rally_point": "Set rally point", "construct": "Build", "queue_upgrade": "Research",
         "cancel_unit": "Cancel training", "sell": "Sell", "cancel_construct": "Cancel building", "repair": "Repair",
         "enter": "Get in", "evacuate": "Unload", "exit": "Get out", "dock": "Bring supplies to the dock",
         "power_at_object": "Use special power on a target:", "power_at_location": "Use special power on a spot:",
         "power": "Use special power:", "power_override_destination": "Steer special power", "weapon_at_location":
         "Fire weapon at a spot", "switch_weapon": "Switch weapon", "buy_science": "Buy general's power:",
         "mine_clearing": "Clear mines", "resume_construction": "Resume building", "get_repaired": "Go get repaired",
         "overcharge": "Overcharge power plant", "internet_hack": "Hack (cash)", "weapon_at_object": "Fire weapon at",
         "weapon": "Fire weapon", "cancel_upgrade": "Cancel research", "create_formation": "Form up",
         "combat_drop_object": "Combat drop on a target", "combat_drop_location": "Combat drop on a spot"}


def short(n: str) -> str:
    for p in ("AirF_", "SupW_", "Lazr_", "Tank_", "Infa_", "Nuke_", "Chem_", "Demo_", "Slth_", "Boss_", "America", "China", "GLA"):
        if n.startswith(p) and len(n) > len(p):
            n = n[len(p):]
    return n


def nice(n: str) -> str:
    """An engine name as a player reads it: SpecialPowerSpyDrone -> Spy Drone, VehicleHumvee -> Humvee."""
    for p in ("SpecialPower", "SpecialAbility", "Superweapon", "SCIENCE_", "Upgrade_", "Early_", "Vehicle", "Infantry", "Tank"):
        n = n.replace(p, "")
    n = short(n).strip("_")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", n).replace("_", " ").strip() or n


def order_text(typ: str, obj: str = "") -> str:
    return f"{PLAIN.get(typ, typ)} {obj}".strip()


class Recorder:
    """What the bot weighed at each decision, as the page shows it."""

    def __init__(self):
        self.names = [r[0] for r in B.templates()]
        vocab = os.path.join(ladder.TRAINER, "UserData", "WarRoom")
        self.upg = [r[0] for r in json.load(open(os.path.join(vocab, "upgrades.json"), encoding="utf-8"))]
        self.pnames = [r[0] for r in json.load(open(os.path.join(vocab, "powers.json"), encoding="utf-8"))]
        self.snames = [r[0] for r in json.load(open(os.path.join(vocab, "sciences.json"), encoding="utf-8"))]
        self.decisions, self.cores = [], []

    def obj(self, typ: int, tmpl: int, power: int) -> str:
        t = S.ORDERS[typ]
        if t in ("construct", "queue_unit", "cancel_unit") and 0 <= tmpl < len(self.names):
            return nice(self.names[tmpl])
        if t in ("queue_upgrade", "cancel_upgrade") and 0 <= tmpl < len(self.upg):
            return nice(self.upg[tmpl])
        if t in ("power", "power_at_object", "power_at_location") and 0 <= power < len(self.pnames):
            return nice(self.pnames[power])
        if t == "buy_science" and 0 <= power < len(self.snames):
            return nice(self.snames[power])
        return ""

    def record(self, obs, L: dict):
        ent, n = obs.entities, self.names
        rel = ent[:, E("relation")].astype(int)
        tm = ent[:, E("template")].astype(int)
        built = ent[:, E("built")]
        own, enemy = {}, {}
        for k in range(len(ent)):
            nm = nice(n[tm[k]]) if 0 <= tm[k] < len(n) else "?"
            if rel[k] == 0:
                key = nm + ("" if built[k] >= 1 else " (going up)")
                own[key] = own.get(key, 0) + 1
            elif rel[k] == 2:
                enemy[nm] = enemy.get(nm, 0) + 1
        typ = L.get("type", -1)
        tgt = L.get("target", -1)
        target = ""
        if 0 <= tgt < len(tm) and 0 <= tm[tgt] < len(n):
            target = nice(n[tm[tgt]]) + (" (enemy)" if rel[tgt] == 2 else " (yours)" if rel[tgt] == 0 else "")
        units = [nice(n[tm[u]]) if 0 <= tm[u] < len(n) else "?" for u in L.get("units", []) if u < len(tm)]
        # where the camera goes when filming: the clicked spot, else its units, else its base
        cam = L.get("x"), L.get("y")
        if L.get("cell", -1) < 0:
            rows = [u for u in L.get("units", []) if u < len(ent)] or [k for k in range(len(ent)) if rel[k] == 0 and ent[k, E("structure")] > 0]
            cam = (float(np.mean(ent[rows, E("x")])), float(np.mean(ent[rows, E("y")]))) if rows else (0.5, 0.5)
        self.cores.append(L.get("core"))
        self.decisions.append({
            "t": round(obs.header["frame"] / 60.0, 2), "frame": int(obs.header["frame"]), "money": int(obs.scalars[0]),
            "power": [int(obs.scalars[2]), int(obs.scalars[3])], "own": own, "enemy": enemy,
            "type": S.ORDERS[typ] if typ >= 0 else "noop",
            "did": order_text(S.ORDERS[typ] if typ >= 0 else "noop", self.obj(typ, L.get("tmpl", -1), L.get("power", -1))),
            "units": units, "target": target, "clicked": L.get("cell", -1) >= 0,
            "cam": [round(float(cam[0]), 4), round(float(cam[1]), 4)],
            "types": [(PLAIN.get(t, t).rstrip(":"), p) for t, p in L.get("type_top", [])],
            "tmpls": [(nice(n[i]) if 0 <= i < len(n) else str(i), p) for i, p in L.get("tmpl_top", [])],
            "delay_s": round(L.get("delay", 0) / 60.0, 2)})


def precedent_index(model: str, rec: Recorder, cache: str) -> dict:
    """Top players' Vendetta USA decisions, as the model sees each situation (its core vector), with what they did."""
    if os.path.isfile(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    games = json.load(open(INDEX, encoding="utf-8"))["games"]
    ck = torch.load(model, map_location="cuda", weights_only=False)
    net = Net(**ck["cfg"]).cuda().eval()
    net.load_state_dict(ck["state"])
    vecs, meta = [], []
    for f in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
        gid, slot = os.path.basename(f)[:-4].split("_")
        g = games.get(gid, {})
        side = next((p for p in g.get("players", []) if str(p.get("slot")) == slot), {})
        if g.get("map") != VENDETTA or "USA" not in str(side.get("side", "")) or not side.get("top"):
            continue
        d = Data(DATA, "cuda", files=[f], split="val")
        raw = np.load(f)
        idx = d.val_idx
        with torch.no_grad():
            for i in range(0, len(idx), 512):
                b = d.batch(idx[i:i + 512])
                with torch.autocast("cuda", torch.bfloat16):
                    c, _, _, _ = net.encode(b)
                vecs.append(torch.nn.functional.normalize(c.float(), dim=1).cpu().numpy().astype(np.float16))
                for r in idx[i:i + 512].cpu().numpy().tolist():
                    t = int(raw["type"][r])
                    meta.append((side.get("name") or "?", gid, int(raw["frame"][r]),
                                 order_text(S.ORDERS[t], rec.obj(t, int(raw["tmpl"][r]), int(raw["power"][r]))),
                                 int(bool(side.get("won"))), float(raw["x"][r]), float(raw["y"][r])))
    out = {"vec": np.concatenate(vecs), "who": np.array([m[0] for m in meta], dtype=object),
           "game": np.array([m[1] for m in meta]), "frame": np.array([m[2] for m in meta]),
           "what": np.array([m[3] for m in meta], dtype=object), "won": np.array([m[4] for m in meta]),
           "x": np.array([m[5] for m in meta], dtype=np.float32), "y": np.array([m[6] for m in meta], dtype=np.float32)}
    np.savez(cache, **out)
    return out


def finish(run: str, rec: Recorder, model: str, meta: dict):
    """Precedents for every decision, then explain.json."""
    prec = precedent_index(model, rec, os.path.join(OUT, "precedents_" + os.path.basename(os.path.dirname(model)) + "_"
                                                    + os.path.basename(model).replace(".pt", "") + "_xy.npz"))
    pv = torch.from_numpy(prec["vec"].astype(np.float32)).cuda()
    for d, core in zip(rec.decisions, rec.cores):
        d["prec"] = []
        if core is None:
            continue
        q = torch.nn.functional.normalize(torch.from_numpy(core).cuda().float()[None], dim=1)[0]
        # (30 Oct: "show me the pro that trained these Medics") the nearest moments alone answered a different
        # question: they were pros in a similar spot doing something else. Now: how many of the K most similar top-player
        # moments did this same order, and the cards are those who did (nearest first); only when none did, the nearest
        # moments, marked as doing something else
        top = torch.topk(pv @ q, PREC_K)
        cand = list(zip(top.values.tolist(), top.indices.tolist()))
        same = [(v, i) for v, i in cand if str(prec["what"][i]) == d["did"]]
        d["prec_k"], d["prec_same"] = len(cand), len(same)
        # (30 Oct: "I don't want any misleading things") the same order is not the same decision when it goes
        # somewhere else: of the pros who did it, how many also put it within NEAR of the bot's spot
        near = []
        if d.get("clicked") and same:
            cx, cy = d["cam"]
            near = [(v, i) for v, i in same if prec["x"][i] > -0.5 and abs(prec["x"][i] - cx) <= PLACE_NEAR and abs(prec["y"][i] - cy) <= PLACE_NEAR]
            d["prec_near"] = len(near)
        if near:
            same = near                                    # the cards: those who did it THERE
        seen = set()
        for v, i in (same or cand):
            g = str(prec["game"][i])
            if g in seen:
                continue
            seen.add(g)
            d["prec"].append({"who": str(prec["who"][i]), "game": g, "t": round(int(prec["frame"][i]) / 60.0, 1),
                              "did": str(prec["what"][i]), "won": int(prec["won"][i]), "sim": round(float(v), 3),
                              "same": bool(same), "frame": int(prec["frame"][i])})
            if len(d["prec"]) == 3:
                break
    out = {**meta, "model": model, "precedents": int(len(pv)), "decisions": rec.decisions}
    json.dump(out, open(os.path.join(run, "explain.json"), "w", encoding="utf-8"))


def build_page(run: str) -> str:
    D = json.load(open(os.path.join(run, "explain.json"), encoding="utf-8"))
    D["game_id"] = os.path.basename(run.rstrip("\\/"))      # flags are kept per game
    for d in D["decisions"]:                                  # the order type it drew, in the words of "what it weighed"
        d["chose"] = PLAIN.get(d["type"], d["type"]).rstrip(":")
    html = open(PAGE, encoding="utf-8").read().replace("/*DATA*/null", json.dumps(D, separators=(",", ":")))
    out = os.path.join(run, "WarRoomNet_Decision_Explorer.html")
    open(out, "w", encoding="utf-8").write(html)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.explain_game")
    ap.add_argument("--model", default=r"C:\WarRoomBot\models\v2_full\demo.pt")
    ap.add_argument("--seconds", type=float, default=270)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    run = os.path.join(OUT, time.strftime("explain_%Y%m%d_%H%M%S"))
    os.makedirs(run, exist_ok=True)
    drill = {"title": "explain", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "max_s": a.seconds, "seed": 1000 + a.seed, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(run, "game.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": 0, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": "FactionGLA", "start": 1, "color": 1}]}
    dp = os.path.join(run, "game.drill.json")
    json.dump(drill, open(dp, "w"), indent=1)
    pol = Policy(a.model, seed=a.seed, temperature=a.temperature, explain=True)
    rec = Recorder()
    proc = subprocess.Popen([os.path.join(ladder.TRAINER, "WarRoomTrainer.exe"), "-wrdrill", dp, "-nologo", "-win", "-xres", "1280",
                             "-yres", "720", "-wrhidden", "-noaudio", "-wrgym", "explain", "-wrfast"], cwd=ladder.TRAINER)
    env = B.Env("explain", wait_s=900)
    while True:
        obs = env.observe(timeout_s=600, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        orders = pol.act(obs)
        rec.record(obs, dict(pol.last))
        env.act(orders)
    proc.wait(timeout=120)
    rep = os.path.join(ladder.TRAINER, "UserData", "Replays", f"00000000_wr{proc.pid}.rep")
    if os.path.isfile(rep):
        shutil.copyfile(rep, os.path.join(run, "game.rep"))
    finish(run, rec, a.model, {"seconds": a.seconds, "temperature": a.temperature, "what": "a new game the bot played for this page"})
    from bot.explain_film import film
    film(run)
    print("page:", build_page(run), flush=True)


if __name__ == "__main__":
    sys.exit(main())
