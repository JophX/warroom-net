"""Pro-length eval (4 Nov): upgrade / TOW rates in games as long as the pros' (docs/TOW_EDGE_4NOV.md item 3).

Against the game AI the bot wins in a median of ~35k frames, long before the pros' first TOW (median ~23k frames), so the late-game
choices are under-measured.  Here the bot takes over a CRC-verified pro game at ~10 min (bot/takeover_rl.py: the engine plays the real
replay to the moment, the bot takes the pro's seat with its history and plan restored, the other seat is a ghost that plays the real
opponent's orders) and plays on.  Rates are counted from the game replays, and conditioned on the game still running at time t.

    # play: take-over games, one res.jsonl row per game (refusal_count's row, plus "takeover" and "rep")
    python -m bot.pro_length_eval play --model M.pt --src <pro .rep.gz folder> --npz <npz folders> --games 20 --parallel 10 \\
        --map-name "!1v1 cxn 3 oils" --out res.jsonl --work <dir>
    # measure: survival-conditioned upgrade rates, bot v pros at the same t
    python -m bot.pro_length_eval measure --res res.jsonl --work <dir> --src <pro .rep.gz folder> [--ts 11,12,13,15,17]

Take-over cache (the engine's data per pro game) must exist: python -m bot.takeover_rl prepare --src <folder> --map-name <map>
(WARROOM_TAKEOVER_CACHE picks its folder).  Counting (measure):
 * strict  = a queue_upgrade order not cancelled afterwards (cancel_upgrade of the same upgrade cancels the latest open queue, LIFO)
 * lenient = every queue_upgrade order, cancelled or not
 * "by t" = ordered at or before game time t; "alive at t" = the game lasted at least t (pro: index duration; bot: the engine's
   length, or the last command when it reports none)
 * the bot's side: a take-over game is a replay playback and the engine writes no recording of it, so its upgrade orders are read from
   the game's own state at each decision (obs.upgrades: 1 in production, 2 done): a production run that ends in 0 was cancelled
   (lenient only).  If a recording exists (res row "rep") it is used instead.  Times are decision frames (about 1 s apart)
 * the bot's seat in a take-over game = the pro's orders before the hand-over (replay frames < F0 of the source game) + the bot's own;
   the two are merged by (frame, upgrade) so it does not matter whether the game's recording already holds the first part
 * "post-F" rows count only what the bot ordered at or after F, over the games alive at t where the upgrade was not yet owned at F
Limit: the ghost plays the real opponent's orders only up to the end of the source replay and idles after, so the games that outlast
the source game are against an idle opponent (the bot's win then comes soon after); read the table at t <= the source games' length.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FPS = 60
Q_UPGRADE, C_UPGRADE = 1045, 1046
TRACKED = ["Upgrade_AmericaTOWMissile", "Upgrade_AmericaSupplyLines", "Upgrade_AmericaCompositeArmor", "Upgrade_AmericaAdvancedTraining",
           "Upgrade_AmericaAdvancedControlRods", "Upgrade_AmericaCountermeasures", "Upgrade_AmericaRadar", "Upgrade_AmericaScoutDrone",
           "Upgrade_AmericaDroneArmor", "Upgrade_AmericaBattleDrone", "Upgrade_AmericaRangerFlashBangGrenade",
           "Upgrade_AmericaBunkerBusters", "Upgrade_AmericaLaserMissiles", "Upgrade_AmericaChemicalSuits", "Upgrade_InfantryCaptureBuilding"]
TOW = TRACKED[0]


# ------------------------------------------------------------------------------------------------------------------ play

def upgrades_path() -> str:
    from bot import ladder
    return os.environ.get("WARROOM_UPGRADES") or os.path.join(ladder.TRAINER, "UserData", "WarRoom", "upgrades.json")


def make_drill(a, rec: dict, session: str, unique: str) -> dict:
    """takeover_rl.make_drill (its files carry `unique`, so games side by side on one pro game do not share them)."""
    from types import SimpleNamespace
    from bot import takeover_rl as TK
    return TK.make_drill(SimpleNamespace(takeover_src=a.src, takeover_limit_min=a.limit_min), rec, session, unique)


def f_list(v) -> list:
    """--F: one hand-over moment or a comma list of them (game seconds)."""
    return [float(x) for x in str(v).split(",") if x.strip()]


def pick(a, g: int) -> dict:
    """Game g hands over at F = Fs[g % len(Fs)] and takes the next eligible seat for that F (round robin over a sorted list: the
    same on every machine) that lasts F + guard seconds: every F walks through all its seats."""
    Fs = f_list(a.F)
    F = Fs[g % len(Fs)]
    k = g // len(Fs)
    from bot import takeover_rl as TK
    tr = TK._trainer()

    def real_end(gid) -> float:      # the engine's own end of the recorded game (the index's duration can be longer: a replay that stops early)
        with gzip.open(tr._takeover_cache(f"pro_{gid}"), "rt", encoding="utf-8") as f:
            return (json.load(f).get("end") or 0) / FPS
    el = []
    for e in TK.eligible(a.src, a.map_name, a.npz):
        e = dict(e, dur=min(e["dur"], real_end(e["gid"])))
        if e["dur"] >= F + a.guard_s:
            el.append(e)
    if not el:
        raise RuntimeError(f"no eligible seat lasting {F + a.guard_s:.0f} s (python -m bot.takeover_rl prepare, --src, --npz)")
    e = dict(el[(k + a.seat_offset) % len(el)])
    e["F"] = int(round(F * FPS))
    e["F0"] = e["F"] - int(TK.BURN_S * FPS)
    return e


def game(job: tuple) -> dict:
    a, work, g = job
    from bot import bridge as B, takeover_rl as TK
    from bot.eval_games import one
    from bot.imitate import Policy, vocab_sizes
    from bot.online import game_env
    from bot.policy_flags import roll_flags
    from bot.refusal_count import score
    tk = pick(a, g)
    sr = TK.seat_record(tk, *vocab_sizes())
    pol = Policy(a.model, plan=sr["plan"] if a.plan else None, seed=g, temperature=a.temperature, map_name=a.map_name, **roll_flags(True))
    s = {"burn": 0, "restored": None, "first_f": None, "frames": 0, "decisions": 0}
    unames = [n for n, _ in json.load(open(upgrades_path(), encoding="utf-8"))]
    prev = {}          # upgrade index -> [state, event index]; the observation's state: 1 in production, 2 done
    ups = []           # [frame, name, kept]: one per production run; kept = not cancelled (the replay-side "strict")

    def watch(f, st):
        for i in range(min(len(unames), len(st))):
            v = int(st[i])
            old = prev.get(i, [0, None])
            if v > 0 and old[0] == 0:                      # a run starts (or was owned at the first look: stamped with that frame)
                ups.append([int(f), unames[i], True])
                old = [v, len(ups) - 1]
            elif v == 0 and old[0] == 1 and old[1] is not None:     # in production, then gone: cancelled
                ups[old[1]][2] = False
                old = [0, None]
            elif v > 0:
                old[0] = v
            prev[i] = old

    def act(obs):
        f = obs.header["frame"]
        s["frames"] = f
        s["decisions"] += 1
        watch(f, obs.upgrades)
        if s["restored"] is None:           # burn-in (online.py): the policy sees the game but sends nothing until F and BURN_N decisions
            if f < tk["F"] or s["burn"] < TK.BURN_N:
                o = pol.act(obs)[0]
                s["burn"] += 1
                return [B.Order(delay_frames=int(min(60, max(10, o.delay_frames))))]
            s["restored"] = TK.restore(pol, sr, tk["F0"])
            s["first_f"] = f
        return pol.act(obs)

    tag = f"pl{g}_{zlib.crc32(work.encode()):08x}"
    drill = make_drill(a, tk, os.path.join(work, f"{tag}.session.json"), unique=f"{os.getpid()}_{g}")
    try:
        r = one(drill, work, tag, act, bot_name=tk["name"], extra_env=game_env(a.model))
    finally:
        TK.cleanup(drill)
    ended = r["length_s"]
    # a game the engine ended before our limit with no side defeated = the ghost's replay ended (online.py): not a time-out
    r["end_kind"] = ("win" if r["won"] else "loss" if r["won"] is False else
                     "replay_end" if ended is not None and ended < drill["max_s"] - 5 else "limit" if ended else "no_game")
    reps = sorted(f for f in os.listdir(work) if f.startswith(tag) and f.endswith(".rep"))
    r.update(level="takeover", game=g, frames=s["frames"], decisions=s["decisions"], rep=reps[0] if reps else None,
             upg_events=ups, takeover={"gid": tk["gid"], "slot": tk["slot"], "name": tk["name"], "F": tk["F"], "F0": tk["F0"], "seat_won": tk["won"],
                       "dur_s": tk["dur"], "burn": s["burn"], "first_f": s["first_f"], "restored": s["restored"]})
    r["reward"] = score(r)
    return r


def play(a) -> int:
    os.makedirs(a.work, exist_ok=True)
    only = {int(x) for x in a.only.split(",")} if a.only else None
    jobs = [(a, a.work, g) for g in range(a.games) if only is None or g in only]
    failed = 0
    with ProcessPoolExecutor(a.parallel) as pool, open(a.out, "a", encoding="utf-8") as f:
        for i, fut in enumerate(as_completed([pool.submit(game, j) for j in jobs])):
            try:
                r = fut.result()
            except Exception as e:          # one game that never started must not end the run (a full disk too)
                failed += 1
                print(f"[{i + 1}/{len(jobs)}] failed: {e!r}", flush=True)
                if failed >= 8:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit(f"stopped: {failed} failed games")
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            t = r["takeover"]
            print(f"[{i + 1}/{len(jobs)}] game {r['game']} {t['gid']}/{t['slot']} from {t['F'] / FPS:.0f} s: {r['end_kind']} at "
                  f"{(r['length_s'] or 0) / 60:.1f} min, rep {r['rep']}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------- measure

def upgrade_names(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return {row[-1]: row[0] for row in json.load(f)}


def seat_events(rep_path: str, names: dict, seat_slot=None, seat_name=None) -> dict:
    """{'events': [(frame, upgrade name, kept)], 'end': last command frame, 'player': id} for one seat of a replay (.rep or .rep.gz).
    kept = not cancelled (cancel_upgrade of an upgrade cancels the latest open queue of it, as the extractor's drop_queue_cancel)."""
    from warroom.replay import ARG_INT, read_replay
    tmp = None
    if rep_path.endswith(".gz"):
        fd, tmp = tempfile.mkstemp(suffix=".rep")
        with os.fdopen(fd, "wb") as fo, gzip.open(rep_path, "rb") as fi:
            fo.write(fi.read())
    try:
        rep = read_replay(tmp or rep_path)
    finally:
        if tmp:
            os.remove(tmp)
    occ = [s for s in rep.slots if s.kind not in ("closed", "open")]
    pid = None
    for i, s in enumerate(occ):
        if (seat_name is not None and s.name == seat_name) or (seat_name is None and seat_slot is not None and s.index == seat_slot):
            pid = 2 + i
            break
    if pid is None and seat_slot is not None:
        pid = next((2 + i for i, s in enumerate(occ) if s.index == seat_slot), None)
    ev, open_q = [], {}
    for c in rep.commands:
        if c.player != pid or c.type not in (Q_UPGRADE, C_UPGRADE):
            continue
        ints = [v for t, v in c.args if t == ARG_INT]
        if not ints:
            continue
        if c.type == Q_UPGRADE:
            ev.append([int(c.frame), names.get(ints[0], f"?{ints[0]}"), True])
            open_q.setdefault(ints[0], []).append(len(ev) - 1)
        elif open_q.get(ints[0]):
            ev[open_q[ints[0]].pop()][2] = False
    return {"events": ev, "end": int(rep.commands[-1].frame) if rep.commands else 0, "player": pid}


def merge(*lists) -> list:
    """Events of several recordings of one seat, one per (frame, upgrade): kept if any copy is kept."""
    out = {}
    for lst in lists:
        for fr, n, k in lst:
            out[(fr, n)] = out.get((fr, n), False) or k
    return sorted([fr, n, k] for (fr, n), k in out.items())


def by_t(events: list, t_frames: int, strict: bool, after: int = 0) -> set:
    return {n for fr, n, k in events if after <= fr <= t_frames and (k or not strict)}


def pro_seats(a, names: dict, general: str = "USA") -> list:
    """Every pro seat of the folder on this map, USA v USA, general `general`: {'gid','dur','events','source'}."""
    from bot.imitate import game_index
    out = []
    for gid, g in game_index().items():
        ps = g.get("players") or []
        p = os.path.join(a.src, f"{gid}.rep.gz")
        if g.get("map") != a.map_name or len(ps) != 2 or any(q.get("side") != "USA" for q in ps) or not os.path.isfile(p):
            continue
        for q in ps:
            if q.get("general") != general:
                continue
            try:
                e = seat_events(p, names, seat_slot=q["slot"])
            except Exception as ex:
                print(f"skip {gid}: {ex!r}", file=sys.stderr)
                continue
            if e["player"] is None:
                continue
            out.append({"gid": str(gid), "slot": int(q["slot"]), "name": q["name"], "dur": float(g["dur"]), "events": e["events"]})
    return out


def bot_seats(a, names: dict, rows: list) -> list:
    out = []
    for r in rows:
        tk = r.get("takeover") or {}
        if not tk:
            continue
        rp = os.path.join(a.work, r["rep"]) if r.get("rep") else ""
        if os.path.isfile(rp):
            b = seat_events(rp, names, seat_name=tk["name"], seat_slot=tk["slot"])
        elif "upg_events" in r:     # a take-over game is a replay playback: the engine writes no recording; the observed upgrade state stands
            # the bot sends nothing before F: an upgrade seen as owned at the first look (F0, stamped with that frame) is the pro's own
            # (its orders before F0 are merged below) or one the game grants (Radar, veterancy), never an order of the bot
            b = {"events": [e for e in r["upg_events"] if e[0] >= tk["F"]], "end": 0}
        else:
            continue
        src = seat_events(os.path.join(a.src, f"{tk['gid']}.rep.gz"), names, seat_slot=tk["slot"])
        pre = [e for e in src["events"] if e[0] < tk["F0"]]      # the pro's orders before the hand-over
        ev = merge(b["events"], pre)
        end = (r.get("length_s") or 0.0)
        end = max(end, tk["F"] / FPS, b["end"] / FPS) if not r.get("length_s") else end
        out.append({"game": r["game"], "gid": tk["gid"], "F": tk["F"], "end_s": end, "events": ev, "end_kind": r.get("end_kind"),
                    "in_rep": len(b["events"]), "pre": len(pre), "won": r.get("won")})
    return out


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:4.0f}%" if n else "   - "


def fmt_row(label: str, alive: list, t: float, extra=None) -> list:
    """alive = [(events, F)]; rows for any-upgrade and each tracked upgrade, strict / lenient."""
    n, tf = len(alive), int(t * FPS)
    res = {"n": n}
    for strict in (True, False):
        key = "strict" if strict else "lenient"
        sets = [by_t(ev, tf, strict) for ev, _ in alive]
        res[key] = {"any": sum(bool(s) for s in sets), **{u: sum(u in s for s in sets) for u in TRACKED}}
    firsts = sorted(min(fr for fr, nme, k in ev if nme == TOW and k and fr <= tf) for ev, _ in alive
                    if any(nme == TOW and k and fr <= tf for fr, nme, k in ev))
    res["tow_first_median_frames"] = firsts[len(firsts) // 2] if firsts else None
    return res


def measure(a) -> int:
    names = upgrade_names(a.upgrades or upgrades_path())
    rows = [json.loads(x) for x in open(a.res, encoding="utf-8") if x.strip()]
    bots = bot_seats(a, names, rows)
    pros = pro_seats(a, names)
    src_gids = {(b["gid"]) for b in bots}
    pros_src = [p for p in pros if p["gid"] in src_gids]
    ts = [float(x) for x in a.ts.split(",")]
    post_ts = {float(x) for x in a.post_ts.split(",") if x.strip()}
    if a.F:
        keep = {int(round(x * FPS)) for x in f_list(a.F)}
        bots = [b for b in bots if b["F"] in keep]
    Fs = sorted({b["F"] for b in bots})
    print(f"bot take-over games measured: {len(bots)} of {len(rows)} rows (events from the recording: {sum(b['in_rep'] for b in bots)}, "
          f"pro pre-hand-over events merged: {sum(b['pre'] for b in bots)}); end kinds {sorted({(b['end_kind']) for b in bots})}; "
          f"hand-over F (s): " + ", ".join(f"{F / FPS:g}: {sum(b['F'] == F for b in bots)}" for F in Fs))
    print(f"pros: {len(pros)} seats (USA v USA, general USA) in {a.src}; {len(pros_src)} seats in the bot's source games")
    if bots:
        print("bot games: " + ", ".join(f"{b['gid']} F{b['F'] // FPS} {b['end_kind']}@{b['end_s'] / 60:.1f}" for b in bots))
    report = {"ts_min": ts, "n_bot_games": len(bots), "F_frames": Fs, "tables": {}}
    for t in ts:
        tf = int(t * 60 * FPS)
        pops = {
            "bot (handed over, alive at t)": [(b["events"], b["F"]) for b in bots if b["end_s"] >= t * 60 and b["F"] <= tf],
            "pros all (alive at t)": [(p["events"], 0) for p in pros if p["dur"] >= t * 60],
            "pros, bot's source seats (alive at t)": [(p["events"], 0) for p in pros_src if p["dur"] >= t * 60],
        }
        tab = {k: fmt_row(k, v, t * 60) for k, v in pops.items()}
        names_short = [u.replace("Upgrade_America", "").replace("Upgrade_", "") for u in TRACKED]
        print(f"\n== t = {t:g} min ({tf} frames): games still running; share that ordered the upgrade by t, strict / lenient ==")
        for k, v in tab.items():
            n = v["n"]
            med = v["tow_first_median_frames"]
            print(f"  {k:52s} n={n:3d}  any {pct(v['strict']['any'], n)}/{pct(v['lenient']['any'], n)}  TOW {pct(v['strict'][TOW], n)}/{pct(v['lenient'][TOW], n)}"
                  f"  first TOW median {med if med is None else f'{med} f'}")
        print("    " + " ".join(f"{nm[:8]:>8s}" for nm in names_short[1:]) + "   (strict, share of alive games)")
        for k, v in tab.items():
            print("    " + " ".join(f"{pct(v['strict'][u], v['n']):>8s}" for u in TRACKED[1:]) + f"   {k}")
        # after F: among the alive games that had not ordered the upgrade by F (bot: its F; pros: the same moment), the share that
        # orders it in (F, t]: what the bot adds from the hand-over, against what the pros add from the same moment
        report["tables"][f"{t:g}"] = {"by_t": tab, "after_F": {}}
        for F in Fs:
            if F >= tf:
                continue
            cond = {"bot": [(b["events"], F) for b in bots if b["end_s"] >= t * 60 and b["F"] == F],
                    "pros all": [(p["events"], F) for p in pros if p["dur"] >= t * 60],
                    "pros, source seats": [(p["events"], F) for p in pros_src if p["dur"] >= t * 60]}
            post = {}
            for pop, lst in cond.items():
                post[pop] = {}
                for u in TRACKED:
                    elig = [(ev, F0) for ev, F0 in lst if u not in by_t(ev, F0, False)]
                    post[pop][u] = {"n": len(elig),
                                    "strict": sum(any(n == u and k and F0 < fr <= tf for fr, n, k in ev) for ev, F0 in elig),
                                    "lenient": sum(any(n == u and F0 < fr <= tf for fr, n, k in ev) for ev, F0 in elig)}
            report["tables"][f"{t:g}"]["after_F"][f"{F // FPS}"] = post
            if t not in post_ts:
                continue
            print(f"  after F={F / FPS:g} s to t={t:g}, among alive games not having ordered it by F: strict% (n not owned), lenient% in [ ]")
            print("    " + " ".join(f"{nm[:8]:>12s}" for nm in names_short))
            for pop, d in post.items():
                print("    " + " ".join(f"{(pct(d[u]['strict'], d[u]['n']).strip() + '[' + pct(d[u]['lenient'], d[u]['n']).strip() + ']'):>7s}({d[u]['n']:>2d})" for u in TRACKED) + f"   {pop}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    return 0


def main(argv=None) -> int:
    from bot import takeover_rl as TK
    ap = argparse.ArgumentParser(prog="python -m bot.pro_length_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--model", required=True)
    p.add_argument("--src", required=True, help="folder of the pro replays <gid>.rep.gz (CRC-verified: the take-over cache exists)")
    p.add_argument("--npz", default=TK.DEFAULT_NPZ, help="comma-separated folders of the extracted <gid>_<slot>.npz")
    p.add_argument("--map-name", default="!1v1 cxn 3 oils")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--F", default="600", help="hand-over moment, game seconds; a comma list (300,420,600) = game g uses the (g mod n)-th, each F walking all its seats")
    p.add_argument("--guard-s", type=float, default=120.0, help="the source game must last this long past F (ghost = real opponent only that long)")
    p.add_argument("--limit-min", type=float, default=30.0, help="play at most this many game minutes past F")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--plan", action="store_true", default=True, help="the seat's own plan from the source game (default on, as the roll)")
    p.add_argument("--no-plan", dest="plan", action="store_false")
    p.add_argument("--seat-offset", type=int, default=0, help="a different walk through the seats")
    p.add_argument("--parallel", type=int, default=10)
    p.add_argument("--only", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--res", required=True)
    m.add_argument("--work", required=True, help="folder of the games' recordings (play --work)")
    m.add_argument("--src", required=True)
    m.add_argument("--map-name", default="!1v1 cxn 3 oils")
    m.add_argument("--ts", default="7,8,10,11,13,15,17,20", help="minutes; a game counts at t only once handed over (F <= t)")
    m.add_argument("--F", default="", help="only the games handed over at these moments, s (comma list); default all (each game's own F is in its row)")
    m.add_argument("--post-ts", default="11,15,20", help="minutes: the after-F tables (per hand-over moment) are printed at these")
    m.add_argument("--upgrades", default="")
    m.add_argument("--json", default="")
    a = ap.parse_args(argv)
    return play(a) if a.cmd == "play" else measure(a)


if __name__ == "__main__":
    sys.exit(main())
