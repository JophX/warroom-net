"""Teacher-forced probability of every kept bot decision, fed the inputs the bot played with.
usage: rs_score.py CKPT NPZDIR OUT.jsonl [RES.jsonl]
  env WARROOM_INDEX = the extraction's index.json (rs_extract.py); WARROOM_PLANS, WARROOM_PLANS_NET, WARROOM_PLANS_V7 = the
  libraries the games were played with (host_gate.sh exports the same files for play and for this step).

Each game's file (g<game>_<slot>.npz, rs_extract.py) is scored with the constant inputs its game had at play (refusal_count
on the gate's hosts), not the file's own. (4 Nov: the first gate scored every game with the plan off, won 0 and cash 10500;
the games played with won 1 and cash 10000, and from the plan-on gate with a plan.)
 * the plan: picked again with refusal_count's own call (pick_plan(MAP_NAME, "USA", "USA", rng=default_rng(game),
   general="USA", path=play_library(model))) and checked against the game's RES row "plan" ([gid, name]; None: the game
   played without one, z_on 0). Without RES every game is scored without a plan. A replay with no RES row is left out.
 * a Policy built with that plan (rule flags off: only its inputs are read) gives map, cash, z_bo, z_cum, z_on, pid, won
   (Policy.won) and type_w (unweight_type_logits as Policy._act_rows; None unless type_adjust). The start is the file's
   (file_spawn, training's; play reads it from its first observation with spawn_of), handed to Policy.set_spawn, which maps
   z_rep v2's entry places to it (d4_pick) as in play.
 * z_rep v2's done flags: plan_done over the file's MadeCount counts per decision (zv_mc, made_counts over the orders the
   engine recorded), the plan's things mapped to the file's columns by PlanFeeder._borrow's rule. Play's are done_from_counts
   over the orders the bot sent and the game took: the same rule over the same orders, except orders the engine applied to
   nobody, which play counts and the extraction drops.
 * a fixed-z model with plan_next reads z_done from PlanState over the bot's orders, which is not rebuilt here: such a model
   is refused when a game has a plan.
Approximation: the type mask is the file's omask (the extraction's engine mask), not play's live one (Policy._act_rows: the
wait rule, power locks, button rules, legal menu).
The rows are written only when every kept decision of every scored game has its row (check_rows), each file whole or not at all,
with their count next to them (count_path: OUT's name with .count.json; host_gate.sh's verdict, post_verdict.py, and the gate check
the rows against it). (4 Nov: host_gate.sh's post step wrote post-done whatever rs_score did.)"""
import gc, glob, hashlib, json, os, sys, time
import numpy as np, torch
from bot import obs_spec as S
from bot import imitate as I
from bot.imitate import OT, E, template_allowed, ENTITY_TARGET, TEMPLATE

MAP_NAME = "!1v1 cxn 3 oils"     # host_gate.sh play: --map-name
TP = 0.8                          # host_gate.sh play: --temperature
CONST = ("map", "cash", "z_bo", "z_cum", "z_on", "pid", "spawn") + tuple(I.ZV_DT)
# the arrays a row's record reads, taken from its game's npz once (4 Nov: np.load's z[key] decompresses the whole array on every
# access, and the record read ten per row: 13.5 ms a row for a 2459-row game on the PC; hosta's 119 v6_plan games took 76 min)
ROW_KEYS = ("ent_n", "ent_tmpl", "ent", "units", "target", "tmpl", "frame", "type", "scalars")


def row_arrays(z):
    a = {k: z[k] for k in ROW_KEYS}
    a["ent_off"] = np.concatenate([[0], np.cumsum(a["ent_n"])])     # row loc's entities start at ent_off[loc] (sum of ent_n[:loc])
    return a


def game_of(path):
    return int(os.path.basename(path)[1:].split("_")[0])


def read_res(path):
    """game -> its row's plan ([gid, name] or None)."""
    out = {}
    with open(path) as f:
        for ln in f:
            if ln.strip().startswith("{"):
                r = json.loads(ln)
                out[int(r["game"])] = r.get("plan")
    return out


def play_plan(cfg, game, played):
    """refusal_count's plan for this game; None when it played without one. Exits when the pick is not the game's."""
    if played is None:
        return None
    plan = I.pick_plan(MAP_NAME, "USA", "USA", rng=np.random.default_rng(game), general="USA", path=I.play_library(cfg))
    got = [plan["gid"], plan["name"]] if plan else None
    if got != list(played):
        raise SystemExit(f"game {game}: pick_plan gives {got}, the game played {played}: other libraries than the games' "
                         f"(WARROOM_PLANS={I.PLANS}, WARROOM_PLANS_V7={I.PLANS_V7})")
    return plan


def game_inputs(ck_path, cfg, files, plans, things, spawns):
    """file index -> ({key: (1, ...) tensor}, won); and the model's type_w. One Policy per distinct plan."""
    pols, ext, won, tw = {}, {}, {}, None
    for fi, f in enumerate(files):
        plan = plans[fi]
        key = None if plan is None else (plan["gid"], plan["slot"], plan["path"])
        if key not in pols:
            pols[key] = I.Policy(ck_path, device="cpu", plan=plan, seed=0, temperature=TP, map_name=MAP_NAME,
                                 upgrade_mask=False, power_lock=False, button_rules=False, legal_menu=False)
        pol = pols[key]
        pol.set_spawn(spawns[fi])          # new tensors each call: the ones taken below stay as they are
        e = {k: v.clone() for k, v in pol.extra.items() if k in CONST}
        if pol.zv_base is not None:
            cm = {(int(k), int(i)): j for j, (k, i) in enumerate(np.asarray(things[fi]).reshape(-1, 2))}
            op, idx = np.asarray(pol.zv_base["zv_op"], np.int64), np.asarray(pol.zv_base["zv_idx"], np.int64)
            col = np.array([cm.get((2 if o == 3 else 1, int(x)), -1) if o > 0 else -1 for o, x in zip(op, idx)], np.int16)
            e["zv_col"] = torch.as_tensor(col)[None]
        ext[fi], won[fi], tw = e, int(pol.won), pol.type_w
    n_pol = len(pols)
    del pols
    gc.collect()
    return ext, won, tw, n_pol


def overlay(b, ext, won):
    """The rows' constant inputs -> their games' (ext, per file index), checked against the batch's own shapes."""
    fi = [int(f) for f in b["fidx"].tolist()]
    for k in ext[fi[0]]:
        v = torch.cat([ext[f][k] for f in fi])
        if k in b and torch.is_tensor(b[k]):
            if tuple(v.shape) != tuple(b[k].shape):
                raise SystemExit(f"input {k}: the game's {tuple(v.shape)} against the batch's {tuple(b[k].shape)}")
            v = v.to(b[k].dtype)
        b[k] = v
    b["won"] = torch.tensor([won[f] for f in fi], dtype=b["won"].dtype)
    if "zv_op" in b:
        b["zv_done"] = I.plan_done(b["zv_rank"], b["zv_col"], b["zv_mc"], b["zv_op"] > 0)
    return b


def count_path(out_path):
    """rs/scored.jsonl -> rs/scored.count.json (post_verdict.COUNT, v7_gate.COUNT)."""
    return os.path.splitext(out_path)[0] + ".count.json"


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def expected_rows(files, file_rows):
    """file name -> its kept decisions: Data.file_rows, which Streams walks whole, every row once with weight 1."""
    return {os.path.basename(f): int(len(r)) for f, r in zip(files, file_rows)}


def check_rows(rows, expect):
    """SystemExit (rc 1) unless the rows of each file are its kept decisions, one each."""
    got = {}
    for r in rows:
        got[r["file"]] = got.get(r["file"], 0) + 1
    bad = [(f, got.get(f, 0), n) for f, n in sorted(expect.items()) if got.get(f, 0) != n]
    bad += [(f, n, None) for f, n in sorted(got.items()) if f not in expect]
    if bad:
        raise SystemExit(f"rs_score: {len(bad)} of {len(expect)} files have other rows than their kept decisions (file, rows, kept): "
                         f"{bad[:6]}; nothing written")


def write_scored(out_path, rows, expect, info):
    """check_rows, then the rows and their count, each file whole or not at all (written to a temporary name and renamed). The old
    count goes first, so a count on disk is always that of the rows next to it."""
    check_rows(rows, expect)
    cp = count_path(out_path)
    if os.path.exists(cp):
        os.remove(cp)
    for path, text in ((out_path, "".join(json.dumps(r) + "\n" for r in rows)),
                       (cp, json.dumps(dict(info, rows=len(rows), files=expect), indent=1) + "\n")):
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)


def units_logp(net, ctx_units, ents, umask, units, order):
    """(5 Nov) log P of each row's units under the pointer's row rule (imitate.UNIT_ORDERS) at T 1, NaN on rows without units.
    The replay records a set, not the order the bot drew it in: the rows are scored in ascending order, which under "any" is
    one of the orders the draw could take (a lower bound on the set's probability); under "asc" it is the only one."""
    B, L = umask.shape
    sq = I.unit_sequence(units, umask)
    m = (sq >= 0).sum(1)
    out = torch.full((B,), float("nan"))
    has = m > 0
    if not has.any() or not net.pointer:
        return out
    K = int(m.max())
    sq = sq[:, :K]
    lg, mk = net.unit_teacher(ctx_units, ents, umask, sq, order=order)
    lg = torch.log_softmax(lg.float().masked_fill(~mk, -1e9), -1)
    steps = torch.arange(K + 1)[None]
    tg = torch.cat([sq, torch.full_like(sq[:, :1], -1)], 1)
    tg = torch.where(steps < m[:, None], tg, torch.where(steps == m[:, None], L, -1))
    ok = tg >= 0
    lp = (lg.gather(2, tg.clamp(min=0)[..., None]).squeeze(-1) * ok).sum(1)
    out[has] = lp[has]
    return out


def main(ck_path, npz_dir, out_path, res_path=None, units_order=None):
    """units_order (5 Nov, optional 5th argument "asc" or "any"): also write each row's units log-probability "lu1" under that
    pointer rule (units_logp); without it the rows are as before."""
    t0 = time.time()
    torch.set_num_threads(2)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    net = I.Net(**cfg).eval()
    net.load_state_dict(ck["state"])
    maps = list(cfg["maps"])
    I.set_data_flags(cfg)
    I.COLLAPSE_REPEATS = False      # the bot sees every order, so every enter order is scored
    files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    res = read_res(res_path) if res_path else None
    left_out = []
    if res is not None:
        left_out = [os.path.basename(f) for f in files if game_of(f) not in res]
        files = [f for f in files if game_of(f) in res]
    else:
        print("no RES.jsonl: every game scored without a plan", flush=True)
    plans = [play_plan(cfg, game_of(f), res[game_of(f)]) if res is not None else None for f in files]
    if getattr(net, "plan_next", False) and any(p is not None for p in plans):
        raise SystemExit("a plan_next model reads z_done from PlanState over the bot's orders: not rebuilt here")
    names = [r[0] for r in json.load(open(os.path.join(I.TRAINER_DATA, "templates.json")))]
    data = I.Data(npz_dir, "cpu", files=files, split="val", maps=maps, players=[], style_book=None)
    Z = [np.load(f) for f in files]
    spawns = [I.file_spawn(z) for z in Z]
    things = list(getattr(data, "things", []) or [None] * len(files))
    ext, won, tw, n_pol = game_inputs(ck_path, cfg, files, plans, things, spawns)
    print(f"{len(files)} games, {sum(p is not None for p in plans)} with a plan ({n_pol} plans), {len(left_out)} replays "
          f"without a RES row left out {left_out[:5]}; won {sorted(set(won.values()))}, type_w {'on' if tw is not None else 'off'}",
          flush=True)
    nrows = [int(z["type"].shape[0]) for z in Z]
    base = np.concatenate([[0], np.cumsum(nrows)])
    expect = expected_rows(files, data.file_rows)
    st = I.Streams(data.file_rows, 8, 16, np.random.default_rng(0), z_drop=0.0)
    state = None
    rowsout = []
    arr = {}                        # file index -> row_arrays of its npz, read at its first row
    with torch.no_grad():
        while True:
            idx, w, reset, zon, done = st.next()
            if done:
                break
            b = overlay(data.batch(idx.flatten()), ext, won)
            state = I.reset_state(state, reset)
            c, ents, m, xy = net.encode(b)
            c, state = net.remember(c, 8, 16, state)
            k = torch.nonzero(w.flatten()).squeeze(1)
            if not len(k):
                continue
            bk = {key: (v[k] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == w.numel() else v) for key, v in b.items()}
            c, ents, m, xy = c[k], ents[k], m[k], xy[k]
            typ = bk["type"]
            B, L = bk["valid"].shape
            u = bk["units"]
            hot = torch.zeros(B, L + 1)
            hot.scatter_(1, torch.where((u >= 0) & (u < L), u, L), 1.0)
            hot = hot[:, :L] * bk["umask"]
            out = net.heads(c, ents, m, xy, bk["valid"], typ, bk["tmpl"], hot, bk.get("arg"))
            tl = I.unweight_type_logits(net.type_head(c).float(), tw).masked_fill(~bk["omask"], -1e4)
            pt1 = torch.softmax(tl, 1).gather(1, typ[:, None])[:, 0]
            pmv1 = torch.softmax(tl, 1)[:, OT["move"]]      # (5 Nov) P(move) at T 1 in the bot's own state: the move-drift proxy
            pt8 = torch.softmax(tl / TP, 1).gather(1, typ[:, None])[:, 0]
            pm1 = torch.full((B,), float("nan")); pm8 = pm1.clone()
            is_t = torch.isin(typ, torch.tensor(sorted(TEMPLATE | {OT["cancel_unit"]}))) & (bk["tmpl"] >= 0)
            if is_t.any():
                allowed = template_allowed(net, bk, typ)
                allowed[torch.arange(B), bk["tmpl"].clamp(min=0)] = True
                lg = out["tmpl"].float().masked_fill(~allowed, -1e4)
                pm1[is_t] = torch.softmax(lg, 1).gather(1, bk["tmpl"].clamp(min=0)[:, None])[:, 0][is_t]
                pm8[is_t] = torch.softmax(lg / TP, 1).gather(1, bk["tmpl"].clamp(min=0)[:, None])[:, 0][is_t]
            pg1 = torch.full((B,), float("nan")); pg8 = pg1.clone()
            is_g = torch.isin(typ, torch.tensor(sorted(ENTITY_TARGET))) & (bk["target"] >= 0) & (bk["target"] < L)
            if is_g.any():
                lg = out["target"].float().masked_fill(~bk["valid"], -1e4)
                pg1[is_g] = torch.softmax(lg, 1).gather(1, bk["target"].clamp(0, L - 1)[:, None])[:, 0][is_g]
                pg8[is_g] = torch.softmax(lg / TP, 1).gather(1, bk["target"].clamp(0, L - 1)[:, None])[:, 0][is_g]
            lu1 = units_logp(net, out["ctx_units"], ents, bk["umask"], u, units_order) if units_order else None
            gi = idx.flatten()[k].numpy()
            fi = data.t["fidx"][gi].numpy()
            for j in range(B):
                f = int(fi[j]); loc = int(gi[j] - base[f])
                if f not in arr:
                    arr[f] = row_arrays(Z[f])
                z = arr[f]
                off = int(z["ent_off"][loc]); n = int(z["ent_n"][loc])
                et = z["ent_tmpl"][off:off + n].astype(int)
                ent = z["ent"][off:off + n]
                own = np.rint(ent[:, E("relation")].astype(np.float32)) == 0
                struct = ent[:, E("structure")].astype(np.float32) > 0.5
                cnt = lambda key: int(sum(1 for t, o in zip(et, own) if o and 0 <= t < len(names) and key in names[t]))
                uu = [int(x) for x in z["units"][loc] if 0 <= x < n]
                tg = int(z["target"][loc])
                tm = int(z["tmpl"][loc])
                rowsout.append({
                    "file": os.path.basename(files[f]), "frame": int(z["frame"][loc]), "type": S.ORDERS[int(z["type"][loc])],
                    "tmpl": names[tm] if 0 <= tm < len(names) else None,
                    "units": sorted({names[et[x]] for x in uu if 0 <= et[x] < len(names)})[:4],
                    "target": names[et[tg]] if 0 <= tg < n and 0 <= et[tg] < len(names) else None,
                    "target_own": bool(own[tg]) if 0 <= tg < n else None,
                    "own_barracks": cnt("Barracks"), "own_firebase": cnt("FireBase"),
                    "money": float(z["scalars"][loc][0]),
                    "plan": plans[f]["gid"] if plans[f] is not None else None,
                    "pt1": float(pt1[j]), "pt8": float(pt8[j]), "pmove1": float(pmv1[j]), "pm1": float(pm1[j]), "pm8": float(pm8[j]),
                    "pg1": float(pg1[j]), "pg8": float(pg8[j]),
                    **({"lu1": float(lu1[j]), "units_order": units_order} if lu1 is not None else {})})
    write_scored(out_path, rowsout, expect, {"model_md5": md5(ck_path), "rs_score_md5": md5(__file__), "left_out": left_out,
                                             "seconds": round(time.time() - t0, 1)})
    print("rows", len(rowsout))


if __name__ == "__main__":
    if len(sys.argv) > 5 and sys.argv[5] not in ("asc", "any"):
        raise SystemExit(f"units order {sys.argv[5]!r}: asc or any")
    main(*sys.argv[1:6])
