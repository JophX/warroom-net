"""Combat-behaviour measures from player-game npz (pro shards or re-simulated bot games); the same code reads both.

    python tools/pro_combat.py pro  --out pro_combat.jsonl [--workers 3]          # pros: CXN 3-oil USA v USA (tools/pro_gaps.py pro_files)
    python tools/pro_combat.py npz  --npz DIR [DIR ...] --out bot_combat.jsonl     # bot: <label>_<slot>.npz of tools/rs_extract_sidecar.py (run on the host)
    # the rows are summed per population by the caller (unit-seconds, orders, losses); the joins to won/units_lost use the gate facts.jsonl

Measures (one row per player-game; state is the one at the player's order rows, carried forward; dt = time to the next row, capped at DT_CAP):
  1. Empty Humvees.  A Humvee is ENGAGED when it is alive, finished, not inside something and (attacking a target or took damage in the last HURT_S s).
     It is EMPTY when its `contained` column is 0.  hum_eng_s / hum_eng_empty_s are unit-seconds; the same split for rows where the visible enemy
     is TANK-HEAVY (>= TANK_MIN visible enemy tanks and >= TANK_SHARE of the visible enemy combat units).
  2. Defences.  Attack-on-object orders (attack_object, force_attack_object, weapon_at_object) whose target is an enemy static defence
     (DEFENCE templates), attack-move / ground-attack orders whose destination lies within DEF_R of an enemy defence, and own combat units that
     VANISH between two rows (unit id gone, gap <= GAP_CAP s) with an enemy defence within DEF_R of the last position and no enemy mobile
     combat unit within DEF_R of it ("lost to defence fire"; the radius is a map fraction, sensitivity in `def_lost_r` for each of DEF_RS).
  All of it is read from the observation the player had (fog applies; remembered enemy structures count).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FPS = 60.0
TEMPL = os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")
NAMES = [r[0] for r in json.load(open(TEMPL, encoding="utf-8"))] if os.path.exists(TEMPL) else []
ORDERS = ["noop", "move", "attack_object", "attack_move", "stop", "guard_position", "scatter", "force_attack_ground", "waypoint", "force_attack_object",
          "guard_object", "queue_unit", "rally_point", "construct", "queue_upgrade", "cancel_unit", "sell", "cancel_construct", "repair", "enter", "evacuate",
          "exit", "dock", "power_at_object", "power_at_location", "power", "power_override_destination", "weapon_at_location", "switch_weapon", "buy_science",
          "mine_clearing", "resume_construction", "get_repaired", "overcharge", "internet_hack", "weapon_at_object", "weapon", "cancel_upgrade",
          "create_formation", "combat_drop_object", "combat_drop_location"]
OBJ_ATTACK = [ORDERS.index(n) for n in ("attack_object", "force_attack_object", "weapon_at_object")]
GROUND_ATTACK = [ORDERS.index(n) for n in ("attack_move", "force_attack_ground", "weapon_at_location")]
C = dict(rel=1, x=2, y=3, hp=7, built=8, ghost=10, contained=15, structure=19, infantry=20, vehicle=21, aircraft=22, worker=23, cost=26,
         attacking=44, inside=45, hurt_age=47)

DEFENCE = ("FireBase", "PatriotBattery", "StingerSite", "GattlingCannon", "SpectreGunship_")   # enemy static defences (the AI is USA: Fire Base, Patriot)
DT_CAP = 10.0
GAP_CAP = 30.0
HURT_S = 10.0
TANK_MIN, TANK_SHARE = 4, 0.5
DEF_R = 0.08
DEF_RS = (0.05, 0.08, 0.12)


def _kinds():
    n = len(NAMES)
    hum, tank, dfn = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    for i, s in enumerate(NAMES):
        hum[i] = s.endswith("VehicleHumvee") and not s.startswith("CINE")
        tank[i] = "America" in s and "Tank" in s and not s.startswith("CINE")
        dfn[i] = s.endswith(("AmericaFireBase", "AmericaPatriotBattery"))
    return hum, tank, dfn


HUM, TANK, DEFN = _kinds()


def analyze(path: str) -> dict | None:
    z = np.load(path)
    fr = z["frame"].astype(np.float64) / FPS
    R = len(fr)
    if R < 5:
        return None
    n = z["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
    ent = z["ent"].astype(np.float32); tm = np.clip(z["ent_tmpl"].astype(np.int64), 0, len(NAMES) - 1); ids = z["ids"].astype(np.int64)
    typ = z["type"]; tgt = z["target"]; ox, oy = z["x"].astype(np.float64), z["y"].astype(np.float64)
    dt = np.minimum(np.diff(fr, append=fr[-1]), DT_CAP)
    o = dict(dur=float(fr[-1]), rows=R, hum_s=0.0, hum_eng_s=0.0, hum_eng_empty_s=0.0, hum_tank_eng_s=0.0, hum_tank_eng_empty_s=0.0,
             tank_rows_s=0.0, hum_alive_s=0.0, hum_empty_alive_s=0.0, hum_first_empty_eng_t=None)
    o.update(obj_attacks=int(np.isin(typ, OBJ_ATTACK).sum()), obj_attacks_def=0, gnd_attacks=int(np.isin(typ, GROUND_ATTACK).sum()), gnd_attacks_def=0,
             lost_units=0, lost_value=0.0, lost_gap_skipped=0)
    for r_ in DEF_RS:
        o[f"def_lost_{r_}"] = 0; o[f"def_lost_value_{r_}"] = 0.0
    ENTER = ORDERS.index("enter"); U = z["units"]
    o.update(n_enter=int((typ == ENTER).sum()), n_enter_hum=0, goes_in=0, goes_in_by_enter=0, n_exit_evac=int(np.isin(typ, [ORDERS.index("exit"), ORDERS.index("evacuate")]).sum()))
    last_enter, was_in = {}, {}
    prev = None                                    # (ids, x, y, cost, rel0 mask) of the previous row's own combat units
    for r in range(R):
        e = ent[off[r]:off[r + 1]]; t = tm[off[r]:off[r + 1]]; i_ = ids[off[r]:off[r + 1]]
        if not len(e):
            prev = None
            continue
        ghost = e[:, C["ghost"]] > 0
        own = (e[:, C["rel"]] == 0) & (e[:, C["hp"]] > 0)
        en = (e[:, C["rel"]] == 2) & (e[:, C["hp"]] > 0)
        st = e[:, C["structure"]] > 0
        mob = (e[:, C["infantry"]] > 0) | (e[:, C["vehicle"]] > 0) | (e[:, C["aircraft"]] > 0)
        x, y = e[:, C["x"]], e[:, C["y"]]
        # -- 1. humvees
        hum = own & ~st & HUM[t] & (e[:, C["built"]] >= 1)
        outside = e[:, C["inside"]] == 0
        eng = hum & outside & ((e[:, C["attacking"]] > 0) | (e[:, C["hurt_age"]] < HURT_S))
        empty = e[:, C["contained"]] == 0
        d = dt[r]
        o["hum_alive_s"] += d * hum.sum(); o["hum_empty_alive_s"] += d * (hum & empty).sum()
        ne = int(eng.sum()); nee = int((eng & empty).sum())
        o["hum_eng_s"] += d * ne; o["hum_eng_empty_s"] += d * nee
        if nee and o["hum_first_empty_eng_t"] is None:
            o["hum_first_empty_eng_t"] = float(fr[r])
        vis = en & ~ghost & ~st & mob & (e[:, C["worker"]] == 0)
        nv = int(vis.sum()); nt = int((vis & TANK[t]).sum())
        heavy = nt >= TANK_MIN and nt >= TANK_SHARE * nv
        if heavy:
            o["tank_rows_s"] += d
            o["hum_tank_eng_s"] += d * ne; o["hum_tank_eng_empty_s"] += d * nee
        if typ[r] == ENTER:
            j = int(tgt[r])
            if 0 <= j < len(e) and HUM[t[j]]:
                o["n_enter_hum"] += 1
            for u in U[r]:
                if 0 <= u < len(e):
                    last_enter[int(i_[u])] = fr[r]
        now_in = {int(i_[k]): bool(e[k, C["inside"]] > 0) for k in np.nonzero(own & ~st)[0]}
        for a_, v_ in now_in.items():                # a unit that goes inside something: was it sent by an enter order within 60 s?
            if v_ and was_in.get(a_) is False:
                o["goes_in"] += 1
                o["goes_in_by_enter"] += int(a_ in last_enter and fr[r] - last_enter[a_] <= 60)
        was_in = now_in
        # -- 2. defences
        edef = en & st & DEFN[t]
        if typ[r] in OBJ_ATTACK:
            j = int(tgt[r])
            if 0 <= j < len(e) and en[j] and DEFN[t[j]]:
                o["obj_attacks_def"] += 1
        if typ[r] in GROUND_ATTACK and edef.any() and ox[r] >= 0:
            if np.hypot(x[edef] - ox[r], y[edef] - oy[r]).min() < DEF_R:
                o["gnd_attacks_def"] += 1
        comb = own & ~st & mob & (e[:, C["worker"]] == 0) & (e[:, C["built"]] >= 1)
        cur = {int(a): k for k, a in enumerate(i_)}
        if prev is not None:
            pid, px, py, pc, pdef_mob = prev
            gap = fr[r] - prev_t
            for a, k in prev_idx.items():
                if a in cur:
                    continue
                if gap > GAP_CAP:
                    o["lost_gap_skipped"] += 1
                    continue
                o["lost_units"] += 1; o["lost_value"] += float(pc[k]) * 1000
                for r_ in DEF_RS:
                    if pdef_mob(k, r_):
                        o[f"def_lost_{r_}"] += 1; o[f"def_lost_value_{r_}"] += float(pc[k]) * 1000
        # state of this row for the next
        k_idx = np.nonzero(comb)[0]
        prev_idx = {int(i_[k]): kk for kk, k in enumerate(k_idx)}
        cx, cy, cc = x[k_idx], y[k_idx], e[k_idx, C["cost"]]
        dx, dy = (x[edef], y[edef])
        mx, my = (x[en & ~st & mob & ~ghost], y[en & ~st & mob & ~ghost])

        def near(k, r_, cx=cx, cy=cy, dx=dx, dy=dy, mx=mx, my=my):
            if not len(dx) or np.hypot(dx - cx[k], dy - cy[k]).min() >= r_:
                return False
            return not (len(mx) and np.hypot(mx - cx[k], my - cy[k]).min() < r_)

        prev = (None, cx, cy, cc, near)
        prev_t = fr[r]
    o["gid_dur"] = float(fr[-1])
    return o


UPG = os.path.join(os.path.dirname(TEMPL), "upgrades.json")
MD = np.array([n.endswith("InfantryMissileDefender") for n in NAMES], bool)
CARRIER = np.array([n.endswith(("VehicleHumvee", "VehicleChinook")) for n in NAMES], bool)
FIGHT_R = 0.10          # a Missile Defender on foot counts when it is within this map fraction of the engaged Humvees' centre
FIGHT_GAP = 20.0        # an engagement ends after this many seconds with no engaged Humvee
TOW_NAME = "Upgrade_AmericaTOWMissile"


def analyze_fights(path: str) -> dict | None:
    """Engagements of Humvees (same 'engaged' rule as analyze) with the Missile Defenders involved: inside an engaged Humvee (nearest own carrier
    within 0.03 is an engaged Humvee) or on foot within FIGHT_R of the engaged Humvees' centre; unload orders (evacuate with a Humvee selected, exit) from
    FIGHT_GAP seconds before the engagement to its end.  Also the time the TOW upgrade completed (upgrades == 2)."""
    z = np.load(path)
    fr = z["frame"].astype(np.float64) / FPS
    R = len(fr)
    if R < 5:
        return None
    n = z["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
    ent = z["ent"].astype(np.float32); tm = np.clip(z["ent_tmpl"].astype(np.int64), 0, len(NAMES) - 1); typ = z["type"]; U = z["units"]
    ups = [r[0] for r in json.load(open(UPG, encoding="utf-8"))] if os.path.exists(UPG) else []
    tow_t = None
    if TOW_NAME in ups:
        col = z["upgrades"][:, ups.index(TOW_NAME)] == 2
        tow_t = float(fr[np.argmax(col)]) if col.any() else None
    EV, EX = ORDERS.index("evacuate"), ORDERS.index("exit")
    dt = np.minimum(np.diff(fr, append=fr[-1]), DT_CAP)
    eng, cur, last_eng = [], None, None
    unl = []                                        # (t, kind) unload orders
    for r in range(R):
        e = ent[off[r]:off[r + 1]]; t = tm[off[r]:off[r + 1]]
        if typ[r] == EV and len(e):
            if any(0 <= u < len(e) and HUM[t[u]] for u in U[r]):
                unl.append((fr[r], "evac"))
        elif typ[r] == EX:
            unl.append((fr[r], "exit"))
        if not len(e):
            continue
        own = (e[:, C["rel"]] == 0) & (e[:, C["hp"]] > 0)
        st = e[:, C["structure"]] > 0
        hum = own & ~st & HUM[t] & (e[:, C["built"]] >= 1) & (e[:, C["inside"]] == 0)
        engd = hum & ((e[:, C["attacking"]] > 0) | (e[:, C["hurt_age"]] < HURT_S))
        ne = int(engd.sum())
        if ne:
            last_eng = fr[r]
            if cur is None:
                cur = dict(start=float(fr[r]), s=0.0, nh=0.0, mdin=0.0, mdfoot=0.0, rows=0)
            x, y = e[:, C["x"]], e[:, C["y"]]
            cx, cy = x[engd].mean(), y[engd].mean()
            md = own & ~st & MD[t]
            ins = md & (e[:, C["inside"]] > 0)
            car = np.nonzero(own & ~st & CARRIER[t] & (e[:, C["inside"]] == 0))[0]
            din = 0
            for k in np.nonzero(ins)[0]:
                if len(car):
                    d = np.hypot(x[car] - x[k], y[car] - y[k]); j = car[int(np.argmin(d))]
                    if d.min() < 0.03 and engd[j]:
                        din += 1
            dfoot = int((md & ~ins & (np.hypot(x - cx, y - cy) < FIGHT_R)).sum())
            w = dt[r]
            cur["s"] += w; cur["nh"] += w * ne; cur["mdin"] += w * din; cur["mdfoot"] += w * dfoot; cur["rows"] += 1
        elif cur is not None and fr[r] - last_eng > FIGHT_GAP:
            cur["end"] = float(last_eng); eng.append(cur); cur = None
    if cur is not None:
        cur["end"] = float(last_eng); eng.append(cur)
    out = []
    for g in eng:
        if g["s"] <= 0:
            continue
        ev = [k for tt, k in unl if g["start"] - FIGHT_GAP <= tt <= g["end"]]
        out.append(dict(start=g["start"], s=g["s"], nh=g["nh"] / g["s"], mdin=g["mdin"] / g["s"], mdfoot=g["mdfoot"] / g["s"],
                        ratio=(g["mdin"] + g["mdfoot"]) / g["nh"], evac=ev.count("evac"), exit=ev.count("exit")))
    return dict(dur=float(fr[-1]), tow_t=tow_t, fights=out, unl_evac=sum(1 for _, k in unl if k == "evac"), unl_exit=sum(1 for _, k in unl if k == "exit"))


def _job(a):
    label, p = a
    try:
        r = analyze_fights(p) if os.environ.get("PRO_COMBAT_FIGHTS") else analyze(p)
    except Exception as ex:                                     # noqa: BLE001 (a broken npz is reported, not fatal)
        return dict(label=label, error=repr(ex)[:200])
    if r is None:
        return dict(label=label, error="too short")
    r["label"] = label
    return r


def cmd_pro(a):
    import pro_gaps as PG
    jobs = [(f"{gid}_{slot}", p) for p, gid, slot, dur, top, gen in PG.pro_files("3oils")]
    tops = {f"{gid}_{slot}": bool(top) for p, gid, slot, dur, top, gen in PG.pro_files("3oils")}
    return jobs, lambda r: r.update(top=tops.get(r["label"]), src="pro")


def cmd_npz(a):
    jobs = []
    for d in a.npz:
        for f in sorted(os.listdir(d)):
            if f.endswith("_1.npz"):                             # slot 1 = the bot
                jobs.append((f[:-4], os.path.join(d, f)))
    return jobs, lambda r: r.update(src="bot")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pro"); p1.add_argument("--out", required=True); p1.add_argument("--workers", type=int, default=3)
    for q_ in (p1,):
        q_.add_argument("--fights", action="store_true", help="engagement composition (Missile Defenders per Humvee, unloads, TOW time) instead of the basic measures")
    p2 = sub.add_parser("npz"); p2.add_argument("--fights", action="store_true"); p2.add_argument("--npz", nargs="+", required=True); p2.add_argument("--out", required=True); p2.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.fights:
        os.environ["PRO_COMBAT_FIGHTS"] = "1"
    jobs, tag = (cmd_pro if a.cmd == "pro" else cmd_npz)(a)
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        for i, r in enumerate(ex.map(_job, jobs, chunksize=2)):
            tag(r)
            f.write(json.dumps(r) + "\n")
            if i % 20 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    print(f"wrote {len(jobs)} rows to {a.out}")


if __name__ == "__main__":
    main()
