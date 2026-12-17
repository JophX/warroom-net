"""it10 input-group study summary: per (model, set, ablation) the Barracks cells, P(t|prev t) on own states and the type NLL on pro states."""
import sys, os, io, contextlib, re, glob, numpy as np
sys.path.insert(0, r"C:\Users\you\WarRoom\tools\base_audit")
from own_vs_pro import barracks_next
import own_vs_pro as OVP; rload = OVP.load
BA = "C:/WarRoomBot/base_audit"
REF = {"own": BA + "/own/v7ab139_c__v7_none.npz", "pro": BA + "/pro/v7_none.npz"}
TY = ["guard_position", "rally_point", "queue_unit", "move", "buy_science"]
def load(f, st):
    d = dict(rload(f)); d["prev_real"] = np.load(REF[st], allow_pickle=True)["prev"]; return d
def cells(d):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        barracks_next([d], ["x"])
    out = {}
    for l in buf.getvalue().splitlines():
        for key in ("| all", "| 0, 3+", "| 0, 0", "| 3+, 3+"):
            if l.startswith(key):
                parts = [x.strip() for x in l.strip("|").split("|")]
                out[key[2:]] = (int(parts[1]), parts[2], parts[3])
    return out
def ptp(d, t):
    O = list(d["order_types"]); k = O.index(t); m = d["prev_real"] == k
    return float(d["p"][m, k].mean()) if m.sum() else float("nan")
def rows(st, files):
    res = []
    for model, tag, f in files:
        d = load(f, st)
        if "ptm_q_sel" not in d:
            continue
        c = cells(d)
        pr = {t: ptp(d, t) for t in TY}
        t = d["type"]; nll = float(-np.log(np.clip(d["p"][np.arange(len(t)), t], 1e-9, 1)).mean())
        res.append((model, tag, c, pr, nll, float((d["p"].argmax(1) == t).mean())))
    return res
def table(st):
    files = []
    pat = BA + ("/own/v7ab139_c__*.npz" if st == "own" else "/pro/*.npz")
    for f in sorted(glob.glob(pat)):
        b = os.path.basename(f)[:-4]
        b = b.split("__", 1)[1] if "__" in b else b
        m, tag = b.split("_", 1)
        if m in ("v7", "it10a", "it10b"):
            files.append((m, tag, f))
    print(f"### {st} states")
    print("| model | ablation | (0,3+) R/MD/Cap | all R/MD/Cap | P(guard\|guard) | rally | queue_unit | move | buy_sci | pro-state NLL | acc |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for model, tag, c, pr, nll, acc in rows(st, files):
        a, z = c.get("0, 3+", (0, "-", "-")), c.get("all", (0, "-", "-"))
        print(f"| {model} | {tag} | {a[2]} (n {a[0]}) | {z[2]} | " + " | ".join(f"{pr[t]:.3f}" for t in TY) + (f" | {nll:.3f} | {acc:.3f} |" if st == "pro" else " | - | - |"))
if __name__ == "__main__":
    for st in sys.argv[1:] or ["own", "pro"]:
        table(st)
