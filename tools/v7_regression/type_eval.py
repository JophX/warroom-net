"""V7 regression: per-type behaviour of a model on held-out pro decisions (teacher-forced, whole games through the memory).
Read-only (inference only, no training). Writes per-row arrays to OUT.npz:
  type, prev (labels), p (rows x types, masked softmax T=1), u_lab / u_greedy / u_samp (units per order: label, greedy decode,
  sampled at T 0.8, for rows whose label names units), d_lab / d_pred (delay frames: label, argmax), file id.
usage: python type_eval.py MODEL OUT.npz [--set cxn|s1] [--max-files N] [--no-plan]
env WARROOM_TREE: the repo with bot/ (default C:\\Users\\you\\WarRoom_v7)."""
import os, sys, json, time, argparse
os.environ.setdefault("WARROOM_LOAD_PROCS", "0")
import numpy as np
import torch
sys.path.insert(0, os.environ.get("WARROOM_TREE", r"C:\Users\you\WarRoom_v7"))
from bot import imitate as I

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--set", default="cxn")
ap.add_argument("--max-files", type=int, default=0)
ap.add_argument("--chunk", type=int, default=12)
ap.add_argument("--no-plan", action="store_true")
ap.add_argument("--ablate", default="", help="comma list of prev, counts, since: history inputs set to their 'none' value")
a = ap.parse_args()
E1X = os.environ.get("WARROOM_E1X", r"C:\WarRoomBot\data\x_stage1_e1x\out")
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.model, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
I.set_data_flags(cfg)
net = I.Net(**cfg).to(dev).eval()
net.load_state_dict(ck["state"])
man = json.load(open(os.path.join(E1X, "DATA_MANIFEST.json")))["files"]
held = ("val_game", "val_player")
if a.set == "cxn":
    names = sorted(k for k, v in man.items() if v["split"] in held and (2 in v["stages"] or 3 in v["stages"]))
else:
    names = sorted(k for k, v in man.items() if v["split"] in held and v["stages"] == [1])
names = [n for n in names if str(np.load(os.path.join(E1X, n))["side"]) == "USA"]
if a.max_files:
    names = names[:a.max_files]
files = [os.path.join(E1X, n) for n in names]
def set_decode(net, ctx, ents, um, greedy=True, gen=None, temp=1.0, max_units=32):
    """unit_decode with the ascending-row rule replaced by 'any row not chosen yet' (the query reads the mean of the chosen
    rows, so it depends on the set only, not on the order). Same logits and END rule otherwise."""
    B, L, d = ents.shape
    dev_ = ents.device
    seq = torch.full((B, max_units), -1, dtype=torch.long, device=dev_)
    psum = torch.zeros(B, 1, d, device=dev_, dtype=ents.dtype)
    cnt = torch.zeros(B, 1, dtype=torch.long, device=dev_)
    chosen = torch.zeros(B, L, dtype=torch.bool, device=dev_)
    done = ~um.any(1)
    for k in range(max_units):
        logits, mask = net.unit_step_logits(ctx, ents, um, psum, cnt, torch.full((B, 1), -1, dtype=torch.long, device=dev_))
        mask = mask.clone()
        mask[:, 0, :L] &= ~chosen
        lg = logits[:, 0].float().masked_fill(~mask[:, 0], -1e9)
        ch = lg.argmax(-1) if greedy else torch.multinomial(torch.softmax(lg / temp, -1), 1, generator=gen).squeeze(-1)
        stop = done | (ch == L)
        pick = ~stop
        seq[:, k] = torch.where(pick, ch, seq[:, k])
        e = ents.gather(1, ch.clamp(max=L - 1).view(B, 1, 1).expand(B, 1, d))
        psum = psum + e * pick.view(B, 1, 1).to(e.dtype)
        cnt = cnt + pick.view(B, 1).long()
        chosen[torch.arange(B, device=dev_)[pick], ch[pick]] = True
        done = stop
        if bool(done.all()):
            break
    return seq


rec = {k: [] for k in ("type", "prev", "p", "u_lab", "u_greedy", "u_samp", "d_lab", "d_pred", "fid")}
g = torch.Generator(device=dev); g.manual_seed(0)
t0 = time.time()
with torch.inference_mode():
    for c0 in range(0, len(files), a.chunk):
        data = I.Data(E1X, dev, files=files[c0:c0 + a.chunk], split="val", maps=cfg.get("maps"), players=cfg.get("players"))
        I.check_data_for(net, data)
        if a.ablate:
            orig = data.batch

            def batch(idx, _o=orig):
                bb = _o(idx)
                bb["_prev0"] = bb["prev"].clone()
                if "prev" in a.ablate:          # the previous kept order's type and the time since it: "none" / 600 frames
                    bb["prev"] = torch.full_like(bb["prev"], I.T)
                    bb["gap"] = torch.full_like(bb["gap"], 600.0)
                if "counts" in a.ablate:        # the game's per-type order counts so far
                    bb["counts"] = torch.zeros_like(bb["counts"])
                if "since" in a.ablate:         # per-unit: time since its last order and that order's type
                    bb["since"] = torch.full_like(bb["since"], 600.0)
                    bb["ltype"] = torch.full_like(bb["ltype"], I.T)
                return bb
            data.batch = batch
        for b, enc in I.eval_batches(net, data, streams=32, t=16, z_drop=1.0 if a.no_plan else 0.0):
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                c, ents, m, xy = enc
                typ = b["type"]
                B, L = b["valid"].shape
                u = b["units"]
                hot = torch.zeros(B, L + 1, device=u.device)
                hot.scatter_(1, torch.where((u >= 0) & (u < L), u, L), 1.0)
                hot = hot[:, :L] * b["umask"]
                out = net.heads(c, ents, m, xy, b["valid"], typ, b["tmpl"], hot, b.get("arg"), need_loc=False)
                tl = net.type_head(c).float().masked_fill(~b["omask"], -1e4)
                has = hot.sum(1) > 0
                ug = torch.full((B,), -1, device=dev); us = torch.full((B,), -1, device=dev)
                for k_ in ("first_in", "first_low", "u_set", "u_set_s", "f1_set", "f1_asc"):
                    rec.setdefault(k_, []).append(np.full(B, -1.0))
                if has.any() and net.pointer:
                    sg, _ = net.unit_decode(out["ctx_units"], ents, b["umask"], greedy=True)
                    ss, _ = net.unit_decode(out["ctx_units"], ents, b["umask"], gen=g, temp=0.8)
                    ug = torch.where(has, (sg >= 0).sum(1), ug); us = torch.where(has, (ss >= 0).sum(1), us)
                    # the greedy first pick against the label's set: in it, and the label's lowest row (the ascending-order
                    # pointer can only add rows after its last pick, so a first pick above the set's lowest row truncates it)
                    f0 = sg[:, 0].clamp(min=0)
                    lab_rows = I.unit_sequence(b["units"], b["umask"])
                    in_set = hot.gather(1, f0[:, None]).squeeze(1) > 0
                    is_low = f0 == lab_rows[:, 0]
                    sd = set_decode(net, out["ctx_units"], ents, b["umask"], greedy=True)
                    sds = set_decode(net, out["ctx_units"], ents, b["umask"], greedy=False, gen=g, temp=0.8)
                    pu = torch.zeros(B, L + 1, dtype=torch.bool, device=dev); pu.scatter_(1, torch.where(sd >= 0, sd, L), True)
                    pa = torch.zeros(B, L + 1, dtype=torch.bool, device=dev); pa.scatter_(1, torch.where(sg >= 0, sg, L), True)
                    lab = hot > 0
                    f1 = lambda q: (2 * (q[:, :L] & lab).sum(1) / (q[:, :L].sum(1) + lab.sum(1)).clamp(min=1)).float()
                    rec["u_set"][-1] = torch.where(has, (sd >= 0).sum(1), -1).cpu().numpy()
                    rec["u_set_s"][-1] = torch.where(has, (sds >= 0).sum(1), -1).cpu().numpy()
                    rec["f1_set"][-1] = torch.where(has, f1(pu), -1.0).cpu().numpy()
                    rec["f1_asc"][-1] = torch.where(has, f1(pa), -1.0).cpu().numpy()
                    rec["first_in"][-1] = torch.where(has, in_set.long(), -1).cpu().numpy()
                    rec["first_low"][-1] = torch.where(has, is_low.long(), -1).cpu().numpy()
            rec["type"].append(typ.cpu().numpy()); rec["prev"].append(b.get("_prev0", b["prev"]).cpu().numpy())
            rec["p"].append(torch.softmax(tl, -1).cpu().numpy().astype(np.float16))
            rec["u_lab"].append(torch.where(has, hot.sum(1).long(), torch.full_like(typ, -1)).cpu().numpy())
            rec["u_greedy"].append(ug.long().cpu().numpy()); rec["u_samp"].append(us.long().cpu().numpy())
            rec["d_lab"].append(b["delay"].cpu().numpy())
            rec["d_pred"].append(np.array([I.delay_frames(net, int(k)) for k in out["delay"].float().argmax(1).tolist()]))
            rec["fid"].append(b["game"].cpu().numpy() if "game" in b else np.full(B, c0))
        del data
        torch.cuda.empty_cache()
        print(f"files {min(len(files), c0 + a.chunk)}/{len(files)} {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(a.out, names=np.array(names), order_types=np.array(list(I.S.ORDERS)), **{k: np.concatenate(v) for k, v in rec.items()})
print("wrote", a.out, sum(len(x) for x in rec["type"]), "rows")
