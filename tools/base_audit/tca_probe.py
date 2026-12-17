"""The copycat leak in a model's memory, measured as Wen et al. 2020 measure it (Sec. 6.3 Q3, Table 3; 5 Nov).

A fresh MLP is trained to predict the previous kept order (its type, and its item) from [h_t, a_t] (h_t: the memory core's
output every head reads; a_t: the label order's type and item), and another from a_t alone. The excess = CE(a_t alone) -
CE(h_t, a_t), in nats on held-out games: the information about a_{t-1} that h_t holds beyond what a_t explains. Wen et al.:
BC-OH's h_t holds much of it; TCA alone leaves a_{t-1} "no easier to predict than from a_t alone". D's own training
accuracy is no measure of it (tests/test_wen_tca.py: D sits at the base rate while a fresh probe still reads the leak).

Input: heads_eval.py --dump-h outputs (h, type, item, prev_type_true, prev_item, fid). Games are split by fid: 2/3 train
(with every 5th train game held for early stopping), 1/3 test. Same split, model, steps and seed for every input file.
usage: python tca_probe.py OUT.json A.npz [B.npz ...]   (each file: one model on one set; the report names them)"""
import sys, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "4")))
TYPES = ("move", "attack_move", "attack_object", "guard_position", "rally_point", "queue_unit", "buy_science", "enter",
         "power_at_object", "stop", "construct", "queue_upgrade")


class Probe(nn.Module):
    """D's form (bot.wen_tca.TCAdversary: Linear, GELU, Linear on [h, a_t]), with embeddings for a_t's type and item."""

    def __init__(self, d, n_types, n_items, n_out_t, n_out_i, use_h, width=256):
        super().__init__()
        self.use_h = use_h
        self.te, self.ie = nn.Embedding(n_types, 32), nn.Embedding(n_items, 32)
        self.mlp = nn.Sequential(nn.Linear((d if use_h else 0) + 64, width), nn.GELU(), nn.Linear(width, n_out_t + n_out_i))
        self.n_t = n_out_t

    def forward(self, h, t, i):
        x = torch.cat(([h] if self.use_h else []) + [self.te(t), self.ie(i)], 1)
        o = self.mlp(x)
        return o[:, :self.n_t], o[:, self.n_t:]


def fit(Xs, use_h, n_types, n_items, n_pt, n_pi, seed=0, max_steps=4000, bs=512, lr=1e-3, wd=1e-4, patience=5, every=250):
    tr, va = Xs
    torch.manual_seed(seed)
    m = Probe(tr["h"].shape[1], n_types, n_items, n_pt, n_pi, use_h)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    best, best_sd, bad, step = float("inf"), None, 0, 0
    n = len(tr["t"])
    while step < max_steps:
        j = torch.randint(0, n, (bs,), generator=g)
        lt, li = m(tr["h"][j], tr["t"][j], tr["i"][j])
        loss = F.cross_entropy(lt, tr["pt"][j]) + F.cross_entropy(li, tr["pi"][j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % every == 0:
            ev = evaluate(m, va)
            ce = ev["ce_t"] + ev["ce_i"]
            if ce < best - 1e-4:
                best, best_sd, bad = ce, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_sd is not None:
        m.load_state_dict(best_sd)
    return m, step


@torch.no_grad()
def evaluate(m, X, mask=None):
    lt, li = m(X["h"], X["t"], X["i"])
    ce_t = F.cross_entropy(lt, X["pt"], reduction="none")
    ce_i = F.cross_entropy(li, X["pi"], reduction="none")
    acc_t = (lt.argmax(1) == X["pt"]).float()
    if mask is not None:
        ce_t, ce_i, acc_t = ce_t[mask], ce_i[mask], acc_t[mask]
    return dict(ce_t=float(ce_t.mean()), ce_i=float(ce_i.mean()), acc_t=float(acc_t.mean()), n=int(len(ce_t)))


def load(path):
    z = np.load(path, allow_pickle=True)
    for k in ("h", "type", "item", "prev_type_true", "prev_item", "fid"):
        if k not in z.files:
            raise SystemExit(f"{path}: no {k!r} (heads_eval.py --dump-h)")
    return z


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    if not paths:
        raise SystemExit(__doc__)
    res = {"source": "Wen et al. 2020 Sec. 6.3 Q3 / Table 3 probe (tools/base_audit/tca_probe.py)", "files": {}}
    for p in paths:
        t0 = time.time()
        z = load(p)
        O = [str(x) for x in z["order_types"]]
        T = len(O)
        fid = z["fid"].astype(np.int64)
        games = np.unique(fid)
        rng = np.random.default_rng(0)
        perm = rng.permutation(games)
        test_g = set(perm[: len(perm) // 3].tolist())
        val_g = set(perm[len(perm) // 3:][::5].tolist())
        part = np.array([2 if f in test_g else (1 if f in val_g else 0) for f in fid])
        # items: only those that occur (current or previous), renumbered 0..K-1 with "none" (0) kept at 0: the same classes,
        # a far smaller output layer (CPU)
        it, pit = z["item"].astype(np.int64), z["prev_item"].astype(np.int64)
        vals = np.unique(np.concatenate([[0], it, pit]))
        remap = {int(v): i for i, v in enumerate(vals)}
        X = {"h": torch.from_numpy(z["h"].astype(np.float32)), "t": torch.from_numpy(z["type"].astype(np.int64)),
             "i": torch.from_numpy(np.vectorize(remap.get)(it)), "pt": torch.from_numpy(z["prev_type_true"].astype(np.int64)),
             "pi": torch.from_numpy(np.vectorize(remap.get)(pit))}
        n_items = len(vals)
        split = [{k: v[torch.from_numpy(part == s)] for k, v in X.items()} for s in (0, 1, 2)]
        r = {"rows": {s: int((part == i).sum()) for i, s in enumerate(("train", "val", "test"))}, "games": int(len(games))}
        for name, use_h in (("a_t", False), ("h+a_t", True)):
            t1 = time.time()
            m, steps = fit(split[:2], use_h, T, n_items, T + 1, n_items)
            print(f"  {p}: probe {name} fitted in {steps} steps, {time.time() - t1:.0f}s ({n_items} item classes)", flush=True)
            r[name] = {"all": evaluate(m, split[2]), "steps": steps, "by_prev_type": {}}
            for ty in TYPES:
                if ty in O:
                    mk = split[2]["pt"] == O.index(ty)
                    if int(mk.sum()) >= 30:
                        r[name]["by_prev_type"][ty] = evaluate(m, split[2], mk)
        a, b = r["a_t"]["all"], r["h+a_t"]["all"]
        r["excess_t_nats"] = a["ce_t"] - b["ce_t"]
        r["excess_i_nats"] = a["ce_i"] - b["ce_i"]
        r["excess_by_prev_type"] = {ty: r["a_t"]["by_prev_type"][ty]["ce_t"] - r["h+a_t"]["by_prev_type"][ty]["ce_t"]
                                    for ty in r["a_t"]["by_prev_type"] if ty in r["h+a_t"]["by_prev_type"]}
        r["s"] = round(time.time() - t0, 1)
        res["files"][p] = r
        print(f"{p}: rows {r['rows']}; prev type CE a_t {a['ce_t']:.3f} (acc {a['acc_t']:.3f}) v h+a_t {b['ce_t']:.3f} "
              f"(acc {b['acc_t']:.3f}): excess {r['excess_t_nats']:.3f} nats; prev item excess {r['excess_i_nats']:.3f}; "
              + "; ".join(f"{k} {v:+.3f}" for k, v in r["excess_by_prev_type"].items()) + f"  {r['s']}s", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
