"""Per-head cost of each input ablation vs v7_none, whole-distribution TV/KL, and same-type repeat probs. usage: head_cost.py own|pro [--adj move=1.39]"""
import sys, glob, os, numpy as np
BA="C:/WarRoomBot/base_audit"; st=sys.argv[1]
REF=BA+("/own/v7ab139_c__v7_none.npz" if st=="own" else "/pro/v7_none.npz")
R=dict(np.load(REF,allow_pickle=True)); O=list(R["order_types"]); prev=R["prev"]
def nll(x): return float(-np.nanmean(np.log(np.clip(x,1e-9,1))))
def adj(p,k=O.index("move"),a=1.39):
    l=np.log(np.clip(p,1e-12,1)); l[:,k]+=a; l-=np.log(np.exp(l).sum(1,keepdims=True)); return np.exp(l)
TYS=["move","attack_move","attack_object","queue_unit","guard_position"]
def rep(p):
    return [float(p[prev==O.index(t),O.index(t)].mean()) if (prev==O.index(t)).any() else float("nan") for t in TYS]
pr=R["p"]
def row(name,D):
    p=D["p"]; t=D["type"]; n=len(t)
    tv=float(0.5*np.abs(p-pr).sum(1).mean()); kl=float((pr*(np.log(np.clip(pr,1e-9,1))-np.log(np.clip(p,1e-9,1)))).sum(1).mean())
    f=lambda a,m:float(np.nanmean(a[m])) if m.any() else float("nan")
    g=np.isfinite(D["pg"]); tm=np.isfinite(D["pm"])&(D["tm_lab"]>=0); up=np.isfinite(D["pu"])&(D["up_lab"]>=0); has=D["u_lab"]>0
    ux=float((D["u_any_g"][has]==D["u_lab"][has]).mean()) if has.any() else float("nan")
    dl=np.abs(np.log1p(D["d_exp"])-np.log1p(D["d_lab"]))
    out=[name,f"{nll(p[np.arange(n),t]):.3f}",f"{nll(adj(p)[np.arange(n),t]):.3f}",f"{tv:.3f}",f"{kl:.3f}",
      f"{nll(D['pg'][g]):.3f}" if g.any() else "-",f"{nll(D['pm'][tm]):.3f}" if tm.any() else "-",f"{nll(D['pu'][up]):.3f}" if up.any() else "-",
      f"{ux:.3f}",f"{float(np.median(D['d_exp'])):.0f}",f"{float(np.nanmean(dl)):.3f}"]+[f"{x:.3f}" for x in rep(p)]
    print("| "+" | ".join(out)+" |")
print(f"### {st} states: per-head cost")
print("| model_ablation | type NLL raw | type NLL adj | TV vs v7 | KL(v7||x) | target NLL | template NLL | upgrade NLL | units count match | delay median | delay |log err| | P(move|move) | P(am|am) | P(ao|ao) | P(qu|qu) | P(gp|gp) |")
print("|"+"---|"*16)
pat=BA+("/own/v7ab139_c__*.npz" if st=="own" else "/pro/*.npz")
for f in sorted(glob.glob(pat)):
    b=os.path.basename(f)[:-4]; b=b.split("__",1)[1] if "__" in b else b
    if b.split("_",1)[0] not in ("v7","it10a","it10b"): continue
    D=dict(np.load(f,allow_pickle=True))
    if "ptm_q_sel" not in D or len(D["p"])!=len(pr): continue
    row(b,D)
