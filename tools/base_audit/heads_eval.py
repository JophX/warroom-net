"""Base-model audit (5 Nov): every head's teacher-forced distribution, per decision, on pro states or on the bot's own states.
Inference only (no training). One row per kept decision, written to OUT.npz:
  fid, frame, type (the label: the pro's or the bot's own order), prev, gap, p (rows x types: masked softmax at T 1, raw logits,
  no move bias: apply bias/temperature post hoc), omask;
  units: u_lab (label count), u_any_s (set decode 'any', sampled T 0.8), u_any_g (greedy), u_asc_s (ascending decode, sampled);
  target: pg (P of the label target), tg_lab / tg_arg (template ids of the label target / the argmax), tg_own;
  template head (queue_unit, construct): tm_lab, pm (P label), tm_arg;  upgrade head (queue_upgrade): up_lab, pu (P label),
  pu_cap (P(Capture Building)), up_arg;  delay: d_lab, d_exp (expected frames), d_arg;
  state features (entity counts are of the rows in view, not global; workers/units/structures/income are global scalars): n_inf, n_inf_idle, n_carrier, n_inside (own units inside own carriers), n_dozer, n_sc, n_barracks, money,
  cap_owned (Capture Building owned), cap_queued, n_orderable, inf_lt_enter (own infantry whose last order was enter),
  inf_since_min.
usage:
  python heads_eval.py MODEL OUT.npz --set pro [--max-files N] [--ablate prev,ptype,gap,since,counts,plan]
  python heads_eval.py MODEL OUT.npz --set bot --bot DIR --res RES.jsonl --plans PLANSDIR [--ablate ...]
     DIR holds the extraction's npz files and index.json (tools/rs_extract_sidecar.py); RES the gate tag's res rows (all hosts);
     PLANSDIR the gate tag's plans/ (plans.npz, plans_net.npz, plans_v7.npz): the constant inputs are rebuilt as rs_score does.
env WARROOM_TREE: the repo with bot/ (default C:\\Users\\you\\WarRoom_v7_retrain)."""
import os, sys, json, time, argparse, glob
os.environ.setdefault("WARROOM_LOAD_PROCS", "0")
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--set", default="pro", choices=("pro", "bot"))
ap.add_argument("--bot"); ap.add_argument("--res"); ap.add_argument("--plans")
ap.add_argument("--max-files", type=int, default=0)
ap.add_argument("--chunk", type=int, default=12)
ap.add_argument("--ablate", default="")
ap.add_argument("--cpu", action="store_true", help="CPU inference without the PC learner lock (for when a learner holds the GPU)")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--types-only", action="store_true", help="only the type head (fast, CPU)")
ap.add_argument("--shard", default="", help="(5 Nov) I/N: this process takes files I, I+N, ... of the set (bot or pro); fid counts "
                                             "within the shard, 'names' lists its files (merge_shards.py rebuilds the whole set)")
ap.add_argument("--prefix", type=int, default=0, help="(5 Nov) only each game's first N kept decisions (exact: the memory only looks back)")
ap.add_argument("--streams", type=int, default=32, help="(5 Nov) streams per batch; 0 = one per file of the chunk (at most 32): the same rows and values (each stream walks its files in order, its memory reset per file), less padding on CPU")
ap.add_argument("--tt", type=int, default=16, help="(5 Nov) decisions per stream per batch (the memory carries over between batches): the same rows and values; larger = fewer batches (CPU)")
ap.add_argument("--dump-h", action="store_true", help="(5 Nov, Wen TCA probe) also save h, the memory core's output each head reads "
                                                       "(float16), and each row's previous kept order's type and item")
a = ap.parse_args()
TREE = os.environ.get("WARROOM_TREE", r"C:\Users\you\WarRoom_v7_retrain")
if a.set == "bot":
    os.environ["WARROOM_INDEX"] = os.path.join(a.bot, "index.json")
    for env, f in (("WARROOM_PLANS", "plans.npz"), ("WARROOM_PLANS_NET", "plans_net.npz"), ("WARROOM_PLANS_V7", "plans_v7.npz")):
        os.environ[env] = os.path.join(a.plans, f)
sys.path.insert(0, TREE); sys.path.insert(0, os.path.join(TREE, "tools", "gate"))
import numpy as np
import torch
from bot import imitate as I
from bot import obs_spec as S
from bot.imitate import OT, E, template_allowed, ENTITY_TARGET, TEMPLATE

if not a.cpu:
    from bot import learner_lock
    _LK = learner_lock.acquire("base_audit.heads_eval (inference)", out=a.out, wait_s=1800)
else:
    torch.set_num_threads(a.threads)
ABL = set(x for x in a.ablate.split(",") if x)
dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
ck = torch.load(a.model, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
I.set_data_flags(cfg)
net = I.Net(**cfg).to(dev).eval()
net.load_state_dict(ck["state"])
names = [r[0] for r in json.load(open(os.path.join(I.TRAINER_DATA, "templates.json")))]
def tids(*suffix):
    # every general's variant (America*, AirF_/Lazr_/SupW_America*): pros play all three USA generals, the bot vanilla USA
    return torch.tensor([i for i, n in enumerate(names) if any(n.endswith("America" + x) for x in suffix)], device=dev)
T_INF = tids("InfantryRanger", "InfantryMissileDefender", "InfantryPathfinder", "InfantryColonelBurton")
T_CAR = tids("VehicleHumvee", "VehicleChinook")
T_DOZ = tids("VehicleDozer"); T_SC = tids("SupplyCenter"); T_BAR = tids("Barracks")
CAPTURE = 80
SEL = ["VehicleDozer", "InfantryRanger", "InfantryMissileDefender", "InfantryPathfinder", "VehicleHumvee", "VehicleChinook",
       "TankCrusader", "TankPaladin", "VehicleTomahawk", "VehicleComanche", "TankAvenger", "VehicleMedic", "VehicleSentryDrone", "VehicleSpyDrone",
       "SupplyCenter", "Barracks", "PowerPlant", "WarFactory", "FireBase", "PatriotBattery", "StrategyCenter", "Airfield",
       "SupplyDropZone", "ParticleCannonUplink"]
SEL = [x for x in SEL if "America" + x in names]
SEL_ID = [names.index("America" + x) for x in SEL]
SEL_M = torch.zeros(len(names), len(SEL), device=dev)           # template -> its SEL column, all generals' variants summed
for j, x in enumerate(SEL):
    for i, n in enumerate(names):
        if n.endswith("America" + x):
            SEL_M[i, j] = 1.0
TM_COL = SEL_M.argmax(1).masked_fill(SEL_M.sum(1) == 0, -1)     # label template -> SEL column (-1 none)
DFR = torch.tensor([I.delay_frames(net, k) for k in range((I.DELAY_MAX + 1) if getattr(net, "delay_fine", False) else len(I.DELAY_BINS))],
                   device=dev, dtype=torch.float32)

ext = won = None
if a.set == "pro":
    E1X = os.environ.get("WARROOM_E1X", r"C:\WarRoomBot\data\x_stage1_e1x\out")
    man = json.load(open(os.path.join(E1X, "DATA_MANIFEST.json")))["files"]
    held = ("val_game", "val_player")
    nm = sorted(k for k, v in man.items() if v["split"] in held and (2 in v["stages"] or 3 in v["stages"]))
    nm = [n for n in nm if str(np.load(os.path.join(E1X, n))["side"]) == "USA"]
    if a.max_files:
        nm = nm[:a.max_files]
    if a.shard:
        si, sn = (int(x) for x in a.shard.split("/"))
        nm = nm[si::sn]
    files = [os.path.join(E1X, n) for n in nm]
    chunks = [files[i:i + a.chunk] for i in range(0, len(files), a.chunk)]
else:
    import rs_score as R
    I.COLLAPSE_REPEATS = False          # the bot sees every order it sent (rs_score)
    gid = lambda f: int(os.path.basename(f).split("_hard_")[1].split("_")[0])
    res = R.read_res(a.res)
    files = sorted(f for f in glob.glob(os.path.join(a.bot, "*.npz")) if gid(f) in res)
    if a.max_files:
        files = files[:a.max_files]
    if a.shard:
        si, sn = (int(x) for x in a.shard.split("/"))
        files = files[si::sn]
    nm = [os.path.basename(f) for f in files]
    chunks = [files[i:i + a.chunk] for i in range(0, len(files), a.chunk)] if a.prefix else [files]
if a.dump_h:
    from bot import wen_tca as WT
    ITEM = WT.item_spec(net)


def feats(b):
    ent, valid, et = b["ent"], b["valid"], b["etmpl"]
    own = (ent[..., E("relation")].round() == 0) & valid
    isin = lambda T_: torch.isin(et, T_) & own
    inf, car = isin(T_INF), isin(T_CAR)
    idle = ent[..., E("idle")] > 0.5
    lt_enter = b["ltype"] == OT["enter"]
    big = torch.full_like(b["since"], 1e9)
    up = b["upgrades"]
    capq = (b["q_kind"] == 2) & (b["q_idx"] == CAPTURE) if b["q_kind"].dim() == 2 else torch.zeros_like(up[:, :1], dtype=torch.bool)
    return dict(n_inf=inf.sum(1), n_inf_idle=(inf & idle).sum(1), n_carrier=car.sum(1),
                n_inside=(ent[..., E("contained")] * car).sum(1), n_dozer=isin(T_DOZ).sum(1), n_sc=isin(T_SC).sum(1),
                n_barracks=isin(T_BAR).sum(1), money=b["scalars"][:, 0], income=b["scalars"][:, S.SCALAR.index("income")],
                workers=b["scalars"][:, S.SCALAR.index("workers")], units=b["scalars"][:, S.SCALAR.index("units")],
                structures=b["scalars"][:, S.SCALAR.index("structures")],
                low_power=b["scalars"][:, S.SCALAR.index("power_used")] > b["scalars"][:, S.SCALAR.index("power_made")], cap_owned=up[:, CAPTURE] > 0, cap_queued=capq.any(1),
                cap_btn=b["btn"][:, net.n_tmpl + CAPTURE].long() if "btn" in b else torch.full_like(b["type"], -1),
                n_orderable=b["umask"].sum(1), inf_lt_enter=(inf & lt_enter).sum(1),
                inf_since_min=torch.where(inf, b["since"], big).min(1).values)


def ablate(bb):
    if "prev" in ABL or "ptype" in ABL:
        bb["prev"] = torch.full_like(bb["prev"], I.T)
    if "prev" in ABL or "gap" in ABL:
        bb["gap"] = torch.full_like(bb["gap"], 600.0)
    if "counts" in ABL:
        bb["counts"] = torch.zeros_like(bb["counts"])
    if "since" in ABL:
        bb["since"] = torch.full_like(bb["since"], 600.0)
        bb["ltype"] = torch.full_like(bb["ltype"], I.T)
    if "plan" in ABL:
        bb["z_on"] = torch.zeros_like(bb["z_on"])
    return bb


def overlay(b, ext, won):
    fi = [int(f) for f in b["fidx"].tolist()]
    for k in ext[fi[0]]:
        v = torch.cat([ext[f][k] for f in fi]).to(dev)
        if k in b and torch.is_tensor(b[k]):
            if tuple(v.shape) != tuple(b[k].shape):
                raise SystemExit(f"input {k}: game's {tuple(v.shape)} v batch's {tuple(b[k].shape)}")
            v = v.to(b[k].dtype)
        b[k] = v
    b["won"] = torch.tensor([won[f] for f in fi], dtype=b["won"].dtype, device=dev)
    if "zv_op" in b:
        b["zv_done"] = I.plan_done(b["zv_rank"], b["zv_col"], b["zv_mc"], b["zv_op"] > 0)
    return b


rec = {}
def put(k, v):
    rec.setdefault(k, []).append(v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))

g = torch.Generator(device=dev); g.manual_seed(0)
t0 = time.time(); base_f = 0
ST, TT = 32, a.tt
with torch.inference_mode():
    for ch in chunks:
        if a.set == "pro":
            data = I.Data(E1X, dev, files=ch, split="val", maps=cfg.get("maps"), players=cfg.get("players"))
        else:
            plans = [R.play_plan(cfg, gid(f), res[gid(f)]) for f in ch]
            data = I.Data(a.bot, dev, files=ch, split="val", maps=list(cfg["maps"]), players=[], style_book=None)
            Z = [np.load(f) for f in ch]
            spawns = [I.file_spawn(z) for z in Z]
            things = list(getattr(data, "things", []) or [None] * len(ch))
            ext, won, tw, n_pol = R.game_inputs(a.model, cfg, ch, plans, things, spawns)
            if tw is not None:
                raise SystemExit("type_w model: unweight not implemented here")
            print(f"{len(ch)} bot games, {sum(p is not None for p in plans)} with a plan", flush=True)
        I.check_data_for(net, data)
        FR = torch.from_numpy(np.concatenate([np.load(f)["frame"] for f in ch]).astype(np.int64))
        if FR.shape[0] != data.t["type"].shape[0]:
            raise SystemExit(f"frames {FR.shape[0]} v rows {data.t['type'].shape[0]}")
        rows = [r[:a.prefix] for r in data.file_rows] if a.prefix else data.file_rows
        ST = a.streams if a.streams > 0 else max(1, min(32, sum(1 for r in rows if len(r))))
        st, state = I.Streams(rows, ST, TT, np.random.default_rng(0), z_drop=0.0), None
        while True:
            idx, w, reset, zon, done = st.next()
            if done:
                break
            b = data.batch(idx.flatten().to(dev))
            if a.set == "pro":
                b["z_on"] = zon.repeat_interleave(TT).to(dev)
            else:
                b = overlay(b, ext, won)
            b = ablate(b)
            state = I.reset_state(state, reset)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                c, ents, m, xy = net.encode(b)
                c, state = net.remember(c, ST, TT, state)
            k = torch.nonzero(w.flatten().to(dev)).squeeze(1)
            if not len(k):
                continue
            n_ = w.numel()
            b = {key: (v[k] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n_ else v) for key, v in b.items()}
            c, ents, m, xy = c[k], ents[k], m[k], xy[k]
            if a.dump_h:                # (Wen TCA probe) h, the label order's item and the previous kept order's type and item
                if "prev_item" not in b:
                    raise SystemExit("--dump-h: this WARROOM_TREE's Data has no prev_item (needs the tree with bot/wen_tca.py)")
                rec.setdefault("h", []).append(c.detach().to(torch.float16).cpu().numpy())
                put("item", WT.items_of(ITEM, b)); put("prev_type_true", b["prev_type_true"]); put("prev_item", b["prev_item"])
            if a.types_only:            # (repeat audit) the type head only: no unit decodes, no argument heads
                tl = net.type_head(c).float().masked_fill(~b["omask"], -1e4)
                put("p", torch.softmax(tl, -1)); put("omask", b["omask"]); put("type", b["type"]); put("prev", b["prev"])
                put("gap", b["gap"]); put("frame", FR[idx.flatten()[k.cpu()]]); put("fid", b["fidx"] + base_f)
                continue
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                typ = b["type"]
                B, L = b["valid"].shape
                u = b["units"]
                hot = torch.zeros(B, L + 1, device=dev)
                hot.scatter_(1, torch.where((u >= 0) & (u < L), u, L), 1.0)
                hot = hot[:, :L] * b["umask"]
                out = net.heads(c, ents, m, xy, b["valid"], typ, b["tmpl"], hot, b.get("arg"), need_loc=False)
                tl = net.type_head(c).float().masked_fill(~b["omask"], -1e4)
                has = hot.sum(1) > 0
                ua = torch.full((B,), -1, device=dev); ug = ua.clone(); us = ua.clone()
                if has.any() and net.pointer:
                    sa, _ = net.unit_decode(out["ctx_units"], ents, b["umask"], gen=g, temp=0.8, order="any")
                    sg, _ = net.unit_decode(out["ctx_units"], ents, b["umask"], greedy=True, order="any")
                    ss, _ = net.unit_decode(out["ctx_units"], ents, b["umask"], gen=g, temp=0.8, order="asc")
                    ua = torch.where(has, (sa >= 0).sum(1), ua); ug = torch.where(has, (sg >= 0).sum(1), ug)
                    us = torch.where(has, (ss >= 0).sum(1), us)
                # target head
                is_g = torch.isin(typ, torch.tensor(sorted(ENTITY_TARGET), device=dev)) & (b["target"] >= 0) & (b["target"] < L)
                lg = out["target"].float().masked_fill(~b["valid"], -1e4)
                pgt = torch.softmax(lg, 1)
                tgc = b["target"].clamp(0, L - 1)
                pg = torch.where(is_g, pgt.gather(1, tgc[:, None])[:, 0], torch.full_like(pgt[:, 0], float("nan")))
                tg_lab = torch.where(is_g, b["etmpl"].gather(1, tgc[:, None])[:, 0], -1)
                tg_arg = torch.where(is_g, b["etmpl"].gather(1, lg.argmax(1)[:, None])[:, 0], -1)
                own = (b["ent"][..., E("relation")].round() == 0)
                tg_own = torch.where(is_g, own.gather(1, tgc[:, None])[:, 0].long(), -1)
                # template head
                is_t = torch.isin(typ, torch.tensor(sorted(TEMPLATE), device=dev)) & (b["tmpl"] >= 0)
                allowed = template_allowed(net, b, typ)
                allowed[torch.arange(B, device=dev), b["tmpl"].clamp(min=0)] = True
                lt = out["tmpl"].float().masked_fill(~allowed, -1e4)
                ptm = torch.softmax(lt, 1)
                pm = torch.where(is_t, ptm.gather(1, b["tmpl"].clamp(min=0)[:, None])[:, 0], torch.full_like(ptm[:, 0], float("nan")))
                tm_lab = torch.where(is_t, b["tmpl"], -1); tm_arg = torch.where(is_t, lt.argmax(1), -1)
                # upgrade head (unmasked, as trained)
                is_u = (typ == OT["queue_upgrade"]) & (b["tmpl"] >= 0)
                pup = torch.softmax(out["upg"].float(), 1)
                # play's mask (Policy: up_ok): the upgrades whose button is 'available' (buttons.STATES index 1)
                if "btn" in b:
                    av = b["btn"][:, net.n_tmpl:net.n_tmpl + pup.shape[1]] == 1
                    pua = torch.softmax(out["upg"].float().masked_fill(~av, -1e4), 1)[:, CAPTURE] * av.any(1)
                else:
                    pua = torch.full_like(pup[:, 0], float("nan"))
                pu = torch.where(is_u, pup.gather(1, b["tmpl"].clamp(0, pup.shape[1] - 1)[:, None])[:, 0], torch.full_like(pup[:, 0], float("nan")))
                # (5 Nov) the heads as play draws them after the type: the upgrade head with type queue_upgrade and the template
                # head with type queue_unit on EVERY row (the label-type heads above are conditioned on the row's own label type)
                f_up = torch.full_like(typ, OT["queue_upgrade"]); f_qu = torch.full_like(typ, OT["queue_unit"])
                no_t = torch.full_like(b["tmpl"], -1)
                out_up = net.heads(c, ents, m, xy, b["valid"], f_up, no_t, hot, b.get("arg"), need_loc=False)
                out_qu = net.heads(c, ents, m, xy, b["valid"], f_qu, no_t, hot, b.get("arg"), need_loc=False)
                if "btn" in b:
                    pua_f = torch.softmax(out_up["upg"].float().masked_fill(~av, -1e4), 1)[:, CAPTURE] * av.any(1)
                else:
                    pua_f = torch.full_like(pup[:, 0], float("nan"))
                al_q = template_allowed(net, b, f_qu)
                ptm_q = torch.softmax(out_qu["tmpl"].float().masked_fill(~al_q, -1e4), 1) * al_q.any(1, keepdim=True)
                # delay
                pd = torch.softmax(out["delay"].float(), 1)
            put("p", torch.softmax(tl, -1)); put("omask", b["omask"])
            put("type", typ); put("prev", b["prev"]); put("gap", b["gap"]); put("frame", FR[idx.flatten()[k.cpu()]])
            put("fid", b["fidx"] + base_f)
            put("u_lab", torch.where(has, hot.sum(1).long(), -1)); put("u_any_s", ua); put("u_any_g", ug); put("u_asc_s", us)
            put("pg", pg); put("tg_lab", tg_lab); put("tg_arg", tg_arg); put("tg_own", tg_own)
            put("pm", pm); put("tm_lab", tm_lab); put("tm_arg", tm_arg)
            put("ptm_sel", ptm @ SEL_M[:ptm.shape[1]]); put("ptm_q_sel", ptm_q @ SEL_M[:ptm_q.shape[1]]); put("pu_cap_f", pua_f); put("tm_col", torch.where(is_t, TM_COL[b["tmpl"].clamp(0, len(names) - 1)], -1)); put("pu", pu); put("pu_cap", pup[:, CAPTURE]); put("pu_cap_av", pua); put("up_lab", torch.where(is_u, b["tmpl"], -1)); put("up_arg", pup.argmax(1))
            put("d_lab", b["delay"]); put("d_exp", (pd * DFR).sum(1)); put("d_arg", DFR[pd.argmax(1)])
            for kk, vv in feats(b).items():
                put(kk, vv)
        base_f += len(ch)
        del data
        torch.cuda.empty_cache()
        print(f"files {base_f}/{len(files)} {time.time() - t0:.0f}s", flush=True)
DT = {"type": np.int16, "prev": np.int16, "fid": np.int32, "omask": bool, "cap_owned": bool, "cap_queued": bool,
      "h": np.float16, "item": np.int32, "prev_type_true": np.int16, "prev_item": np.int32}
outd = {k: np.concatenate(v).astype(DT.get(k, np.float32)) for k, v in rec.items()}
np.savez_compressed(a.out, names=np.array(nm), sel=np.array(SEL), sel_id=np.array(SEL_ID), order_types=np.array(list(S.ORDERS)), model=a.model, ablate=a.ablate, set=a.set,
                    shard=a.shard, prefix=a.prefix, **outd)
print("wrote", a.out, len(outd["type"]), "rows", f"{time.time() - t0:.0f}s")
