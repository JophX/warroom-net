"""Edge trace (diagnostic, read-only): re-simulate one replay headless and record, for the seat(s) asked for, every own
Chinook/Humvee every STEP frames (observation of that seat) plus every order of that seat (with the units the game applied it to).
usage: python -m edge_trace REP_PATH OUT_JSON KIND   (KIND bot: the 'WarRoom Bot' slot; pro: every human non-observer slot)
env as for bot.extract (WARROOM_TRAINER, WARROOM_EXTRACT_EXE, PYTHONPATH=<tree>)."""
import gzip, json, os, shutil, struct, sys
import numpy as np
from bot import extract as X, ladder, obs_spec as S
from warroom.replay import read_replay
import sidecar_guard as SG

STEP = 60
E = S.ENTITY.index
OFF = S.offsets()
CHUNK = OFF["actions"]
KEEP = ("move", "attack_move", "attack_object", "force_attack_ground", "force_attack_object", "waypoint", "guard_position",
        "guard_object", "scatter", "stop", "enter", "evacuate", "exit", "dock", "rally_point", "repair")


def main(rep_path, out_json, kind):
    gid = os.path.basename(rep_path).split(".")[0]
    work = out_json + ".work"
    os.makedirs(work, exist_ok=True)
    name = f"et_{gid}.rep"
    dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
    with (gzip.open if rep_path.endswith(".gz") else open)(rep_path, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    SG.stage(rep_path, dst, SG.need_sidecar())      # (4 Nov) mandatory for every level but easy: SidecarMissing fails the trace loudly
    rep = read_replay(dst)
    decs = X.decisions(rep)
    occupied = [x.index for x in rep.slots if x.kind not in ("closed", "open")]
    player_of = {s: X.SLOT_PLAYER + i for i, s in enumerate(occupied)}
    if kind == "bot":
        seats = [x.index for x in rep.slots if x.name == "WarRoom Bot"]
    else:
        seats = [x.index for x in rep.slots if x.kind == "human" and x.template != -2]
    last = max([d["frame"] for d in decs] + [rep.frames or 0]) + 60
    wanted = [(f, s) for s in seats for f in range(STEP, last, STEP)]
    data, vocab, sim = X.run_extract(name, wanted, last / 60.0 + 5, work)
    why = SG.length_problem(sim, None)
    if why:
        raise SystemExit(f"edge_trace {gid}: {why}")
    groups = X.game_groups(os.path.join(work, "groups.txt"))
    X.use_game_groups(decs, groups)
    names = vocab["template_names"]
    res = {"gid": gid, "kind": kind, "sim": sim, "frames": rep.frames, "seats": {}}
    for s in seats:
        raw = data[s]
        chunks = [raw[i * CHUNK:(i + 1) * CHUNK] for i in range(len(raw) // CHUNK)]
        tracks, rallies, w_, h_ = {}, {}, None, None
        for ch in chunks:
            h = struct.unpack_from("<IIIIIIiIffIIIIII", ch, 0)
            fr, n, w, hh = h[4], h[7], h[8], h[9]
            w_, h_ = w, hh
            ids = np.frombuffer(ch, np.uint32, S.MAX_ENTITIES, OFF["ids"])[:n]
            ent = np.frombuffer(ch, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(S.MAX_ENTITIES, S.ENTITY_FLOATS)[:n]
            tm = ent[:, E("template")].astype(int)
            rel = ent[:, E("relation")]
            en = np.nonzero((rel == 2) & (ent[:, E("ghost")] < 0.5))[0]
            enxy = ent[en][:, [E("x"), E("y")]]
            for i in range(n):
                if rel[i] != 0 or not (0 <= tm[i] < len(names)):
                    continue
                nm = names[tm[i]]
                if "Chinook" in nm or "Humvee" in nm:
                    r = ent[i]
                    nd = -1.0
                    if len(en):
                        nd = float(np.min(np.hypot(enxy[:, 0] - r[E("x")], enxy[:, 1] - r[E("y")])))
                    tr = tracks.setdefault(int(ids[i]), {"t": nm, "s": []})
                    tr["s"].append([int(fr), round(float(r[E("x")]), 4), round(float(r[E("y")]), 4), round(float(r[E("goal_x")]), 4),
                                    round(float(r[E("goal_y")]), 4), int(r[E("inside")] > 0.5), int(r[E("idle")] > 0.5),
                                    int(r[E("attacking")] > 0.5), round(float(r[E("hp")]), 2), round(nd, 3),
                                    int(r[E("airborne")] > 0.5), int(r[E("contained")])])
                elif r_is_rally(ent[i]):
                    rallies[int(ids[i])] = [nm, int(fr), round(float(ent[i][E("rally_x")]), 4), round(float(ent[i][E("rally_y")]), 4),
                                            round(float(ent[i][E("x")]), 4), round(float(ent[i][E("y")]), 4)]
        pl = player_of[s]
        orders = []
        for d in decs:
            if d["player"] != pl or d["type"] not in KEEP:
                continue
            x = y = -1.0
            for tt, v in d["args"]:
                if tt == X.ARG_LOC:
                    x, y = v[0] / w_, v[1] / h_
                    break
            objs = [v for tt, v in d["args"] if tt == X.ARG_OBJ]
            orders.append([d["frame"], d["type"], d["units"][:64], round(x, 4), round(y, 4), objs[:3], d.get("applied", -1)])
        res["seats"][str(s)] = {"w": w_, "h": h_, "tracks": tracks, "orders": orders, "rallies": rallies, "n_chunks": len(chunks)}
    with open(out_json, "w") as f:
        json.dump(res, f)
    shutil.rmtree(work, ignore_errors=True)
    try:
        os.remove(dst)
    except OSError:
        pass
    print(gid, "ok", sim, {s: len(v["tracks"]) for s, v in res["seats"].items()})


def r_is_rally(r):
    return r[E("structure")] > 0.5 and r[E("rally")] > 0.5


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
