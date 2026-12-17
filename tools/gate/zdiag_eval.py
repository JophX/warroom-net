"""Q2/Q3: does v6_s3w use z? Teacher-forced over whole held-out games through the LSTM, 8 z conditions per game
(same rows, one stream per condition). Writes per-row arrays to zdiag_<set>.npz. Read-only on model/data/library."""
import os, sys, json, time, argparse
os.environ.setdefault("WARROOM_LOAD_PROCS", "0")       # no worker pool: nothing left behind
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.environ.get("GATE_TREE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))   # gate: the repo this file is in
from bot import imitate as I

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="held")       # held | s3train
ap.add_argument("--chunk", type=int, default=6)
ap.add_argument("--t", type=int, default=16)
ap.add_argument("--max-files", type=int, default=0)
a = ap.parse_args()
OUTD = os.environ.get("GATE_OUT", os.path.dirname(os.path.abspath(__file__)))
E1X = r"C:\WarRoomBot\data\x_stage1_e1x\out"
MODEL = os.environ["GATE_MODEL"]        # gate: the model under test
dev = "cuda"
ck = torch.load(MODEL, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
I.set_data_flags(cfg)
net = I.Net(**cfg).to(dev).eval()
net.load_state_dict(ck["state"])
nt, nu = net.n_tmpl, net.n_upg
NB = net.n_bo
man = json.load(open(os.path.join(E1X, "DATA_MANIFEST.json")))["files"]
gi = I.game_index()
if a.set == "held":
    names = sorted(k for k, v in man.items() if v["split"] in ("val_game", "val_player") and (2 in v["stages"] or 3 in v["stages"]))
else:
    names = sorted(k for k, v in man.items() if v["split"] == "train" and 3 in v["stages"])
if a.max_files:
    names = names[:a.max_files]
files = [os.path.join(E1X, n) for n in names]
OT = I.OT
CONS, QU, QG = OT["construct"], OT["queue_unit"], OT["queue_upgrade"]

# per file: own plan (the training z), per-row plan index j, in-plan flag
meta = []
for f in files:
    d = np.load(f)
    typ, tm = d["type"].astype(np.int64), d["tmpl"].astype(np.int64)
    bo, cum, undone = I.plan_z(d, "net", nt, nu)
    keep, _ = I.keep_rows(d, typ, upgrades=True)
    made_all = keep & np.isin(typ, list(I.MADE_TYPES)) & (tm >= 0)
    in_plan = made_all & ~undone
    j = np.concatenate([[0], np.cumsum(in_plan)[:-1]]).astype(np.int64)        # plan items made before this row
    g = os.path.basename(f).split("_")[0]
    meta.append({"f": f, "bo": bo, "cum": cum, "j": j, "in_plan": in_plan, "made_all": made_all, "frame": d["frame"].astype(np.int64),
                 "map": gi.get(g, {}).get("map", ""), "side": str(d["side"]), "won": int(d["won"]), "n": len(typ)})
    # sanity: a made in-plan row's label is its plan entry
    r = np.nonzero(in_plan & (j < NB))[0]
    kd = np.where(typ[r] == QG, 2, 1)
    assert (bo[j[r], 0] == kd).all() and (bo[j[r], 1] == tm[r]).all(), f

# shuffled partner: another file, same map and side when there is one (a derangement by rotation inside each group)
rng = np.random.default_rng(0)
partner = np.zeros(len(meta), np.int64)
groups = {}
for i, m in enumerate(meta):
    groups.setdefault((m["map"], m["side"]), []).append(i)
for key, ids in groups.items():
    ids = list(rng.permutation(ids))
    if len(ids) == 1:
        others = [k for k in range(len(meta)) if k != ids[0] and meta[k]["side"] == key[1]] or [k for k in range(len(meta)) if k != ids[0]]
        partner[ids[0]] = int(rng.choice(others))
    else:
        for p, q in zip(ids, ids[1:] + ids[:1]):
            partner[p] = q

COND = ["own", "shuffled", "off", "perm_order", "bo_only", "cum_only", "future_only", "past_only"]
C = len(COND)


def prefix_counts(bo):
    """(NB+1, nt) and (NB+1, nu): counts of each template / upgrade in bo[:j]."""
    pt = np.zeros((NB + 1, nt), np.int16); pu = np.zeros((NB + 1, nu), np.int16)
    for k in range(NB):
        pt[k + 1], pu[k + 1] = pt[k], pu[k]
        if bo[k, 0] == 1 and bo[k, 1] < nt:
            pt[k + 1, bo[k, 1]] += 1
        elif bo[k, 0] == 2 and bo[k, 1] < nu:
            pu[k + 1, bo[k, 1]] += 1
    return pt, pu


rec = {k: [] for k in ("fid", "row", "frame", "j", "type", "tmpl", "in_plan", "made", "lt", "lp", "hit", "m_over", "m_notplan", "m_remain", "m_ahead", "p_cons")}
t0 = time.time()
done_rows = 0
with torch.inference_mode():
    for c0 in range(0, len(files), a.chunk):
        idxs = list(range(c0, min(len(files), c0 + a.chunk)))
        data = I.Data(E1X, dev, files=[files[i] for i in idxs], split="val", maps=cfg.get("maps"), players=cfg.get("players"))
        I.check_data_for(net, data)
        base = 0
        for li, fi in enumerate(idxs):
            m = meta[fi]
            assert np.array_equal(data.z_bo[li].cpu().numpy(), m["bo"]), "training z != plan_z"
            rows = data.file_rows[li]
            local = (rows - base).numpy()
            base += m["n"]
            nr = len(rows)
            j_r = torch.as_tensor(np.minimum(m["j"][local], NB), device=dev)
            own_bo = torch.as_tensor(m["bo"], device=dev)
            own_cum = torch.as_tensor(m["cum"], device=dev)
            sh_bo = torch.as_tensor(meta[partner[fi]]["bo"], device=dev)
            sh_cum = torch.as_tensor(meta[partner[fi]]["cum"], device=dev)
            nz = int((m["bo"][:, 0] > 0).sum())
            perm = np.arange(NB); perm[:nz] = rng.permutation(nz)
            pm_bo = own_bo[torch.as_tensor(perm, device=dev)]
            pt, pu = prefix_counts(m["bo"])
            pt, pu = torch.as_tensor(pt, device=dev), torch.as_tensor(pu, device=dev)
            tot_t, tot_u = pt[NB], pu[NB]
            ar = torch.arange(NB, device=dev)
            state = None
            for p0 in range(0, nr, a.t):
                idx = rows[p0:p0 + a.t]
                t = len(idx)
                b = data.batch(idx.repeat(C).to(dev))
                jj = j_r[p0:p0 + t]
                zb = own_bo[None, None].expand(C, t, NB, 2).clone()
                zb[1] = sh_bo
                zb[3] = pm_bo
                zb[6] = zb[6] * (ar[None, :, None] >= jj[:, None, None])       # future only: entries before j blanked
                zb[7] = zb[7] * (ar[None, :, None] < jj[:, None, None])        # past only
                zc = own_cum[None, None].expand(C, t, -1).clone()
                zc[1] = sh_cum
                on = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1], device=dev, dtype=torch.float32)
                oc = torch.tensor([1, 1, 0, 1, 0, 1, 1, 1], device=dev, dtype=torch.float32)
                b["z_bo"], b["z_cum"] = zb.reshape(C * t, NB, 2), zc.reshape(C * t, -1)
                b["z_on"], b["z_on_cum"] = on.repeat_interleave(t), oc.repeat_interleave(t)
                with torch.autocast("cuda", torch.bfloat16):
                    c, ents, mm, xy = net.encode(b)
                    c, state = net.remember(c, C, t, state)
                    typ = b["type"]
                    B, L = b["valid"].shape
                    u = b["units"]
                    hot = torch.zeros(B, L + 1, device=dev)
                    hot.scatter_(1, torch.where((u >= 0) & (u < L), u, L), 1.0)
                    hot = hot[:, :L] * b["umask"]
                    out = net.heads(c, ents, mm, xy, b["valid"], typ, b["tmpl"], hot, b.get("arg"), need_loc=False)
                    tl = net.type_head(c).float().masked_fill(~b["omask"], -1e4)
                lt = F.cross_entropy(tl, typ, reduction="none")
                p_cons = torch.softmax(tl, -1)[:, CONS]
                tm = b["tmpl"]
                is_t = ((typ == CONS) | (typ == QU)) & (tm >= 0)
                is_u = (typ == QG) & (tm >= 0)
                allowed = I.template_allowed(net, b, typ)
                allowed[torch.arange(B, device=dev), tm.clamp(min=0)] = True
                lgt = torch.log_softmax(out["tmpl"].float().masked_fill(~allowed, -1e4), -1)
                lgu = torch.log_softmax(out["upg"].float(), -1)
                jr = jj.repeat(C)
                lp = torch.full((B,), float("nan"), device=dev)
                hit = torch.zeros(B, dtype=torch.bool, device=dev)
                mo, mn, mr, ma = (torch.full((B,), float("nan"), device=dev) for _ in range(4))
                for sel, lg, P, tot, nv in ((is_t, lgt, pt, tot_t, nt), (is_u, lgu, pu, tot_u, nu)):
                    if not sel.any():
                        continue
                    s = torch.nonzero(sel).squeeze(1)
                    lab = tm[s].clamp(max=nv - 1)
                    lp[s] = lg[s, lab]
                    hit[s] = lg[s].argmax(1) == lab
                    pr = lg[s].exp()
                    done_c = P[jr[s]]                                   # counts made before j (own plan)
                    over = (tot[None] > 0) & (done_c >= tot[None])
                    notp = (tot[None] == 0).expand_as(over)
                    rem = (tot[None] > done_c)
                    mo[s] = (pr * over).sum(1); mn[s] = (pr * notp).sum(1); mr[s] = (pr * rem).sum(1)
                    # ahead: the next 5 plan entries' things, the very next one (j) excluded
                    kind = 1 if nv == nt else 2
                    win = jr[s][:, None] + torch.arange(1, 6, device=dev)[None]
                    okw = win < NB
                    wb = own_bo[win.clamp(max=NB - 1)]
                    nxt = own_bo[jr[s].clamp(max=NB - 1)]
                    aw = torch.zeros_like(pr, dtype=torch.bool)
                    good = okw & (wb[..., 0] == kind) & (wb[..., 1] != nxt[:, None, 1])
                    aw.scatter_(1, wb[..., 1].clamp(0, nv - 1), good)
                    ma[s] = (pr * aw).sum(1)
                fr = torch.as_tensor(m["frame"][local[p0:p0 + t]], device=dev).repeat(C)
                lr_ = torch.as_tensor(local[p0:p0 + t], device=dev).repeat(C)
                inp = torch.as_tensor(m["in_plan"][local[p0:p0 + t]], device=dev).repeat(C)
                mad = torch.as_tensor(m["made_all"][local[p0:p0 + t]], device=dev).repeat(C)
                for k, v in (("fid", torch.full((B,), fi, device=dev)), ("row", lr_), ("frame", fr), ("j", jr), ("type", typ), ("tmpl", tm),
                             ("in_plan", inp), ("made", mad), ("lt", lt), ("lp", lp), ("hit", hit), ("m_over", mo), ("m_notplan", mn),
                             ("m_remain", mr), ("m_ahead", ma), ("p_cons", p_cons)):
                    rec[k].append(v.reshape(C, t).T.cpu().numpy())      # (t, C)
                done_rows += t
            print(f"file {fi + 1}/{len(files)} rows {nr} total {done_rows} {time.time() - t0:.0f}s", flush=True)
        del data
        torch.cuda.empty_cache()
outp = os.path.join(OUTD, f"zdiag_{a.set}.npz")
np.savez_compressed(outp, cond=np.array(COND), files=np.array(names), partner=partner,
                    maps=np.array([m["map"] for m in meta]), sides=np.array([m["side"] for m in meta]),
                    plan_len=np.array([int((m["bo"][:, 0] > 0).sum()) for m in meta]),
                    **{k: np.concatenate(v) for k, v in rec.items()})
print("wrote", outp, done_rows, "rows", f"{time.time() - t0:.0f}s")

