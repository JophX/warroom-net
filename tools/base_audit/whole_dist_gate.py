"""Whole-distribution offline gate (own + pro states): per-type expected share and rate vs v7, TV/KL, repeat probs, delay median.
usage: whole_dist_gate.py NAME   (reads own/v7ab139_c__NAME.npz and pro/NAME.npz; reference = v7_none). Exit 1 on FAIL."""
import sys,numpy as np
BA="C:/WarRoomBot/base_audit";name=sys.argv[1]
TYS=["move","attack_object","guard_position","stop","attack_move","enter","queue_unit","force_attack_ground"]
SPLIT="--split" in sys.argv
LIM_TV=0.01 if SPLIT else 0.06; LIM_SHARE=0.02 if SPLIT else 0.20; LIM_REP=0.01 if SPLIT else 0.06; LIM_DELAY=0.02 if SPLIT else 0.10   # relative share change, abs repeat change
fails=[]
ADJ="--adj" in sys.argv
def L(st,n): return dict(np.load(BA+(f"/own/v7ab139_c__{n}.npz" if st=="own" else f"/pro/{n}.npz"),allow_pickle=True))
for st in ("own","pro"):
    R=L(st,"v7_none");X=L(st,name);O=list(R["order_types"]);prev=R["prev"];t=R["type"]
    if ADJ:   # trained with logit adjustment: play adds move=+1.39 back
        k_=O.index("move");l_=np.log(np.clip(X["p"],1e-12,1));l_[:,k_]+=1.39;l_-=np.log(np.exp(l_).sum(1,keepdims=True));X["p"]=np.exp(l_).astype("float32")
    if SPLIT:   # TV over the non-production types only: the production allocation is the one thing allowed to move
        npd=[i for i,n_ in enumerate(O) if n_ not in ("queue_unit","queue_upgrade","buy_science")]
        tv=float(0.5*np.abs(X["p"][:,npd]-R["p"][:,npd]).sum(1).mean())
    else:
        tv=float(0.5*np.abs(X["p"]-R["p"]).sum(1).mean())
    if tv>LIM_TV: fails.append(f"{st} TV {tv:.3f}>{LIM_TV}")
    print(f"## {st}: TV vs v7 {tv:.3f}; delay median v7 {np.median(R['d_exp']):.0f} x {np.median(X['d_exp']):.0f}")
    dm=abs(np.median(X["d_exp"])/np.median(R["d_exp"])-1)
    if dm>LIM_DELAY: fails.append(f"{st} delay median {dm:+.2f}")
    print("| type | label share | v7 share | x share | v7 rate/min | x rate/min | v7 P(t|t) | x P(t|t) |");print("|---|---|---|---|---|---|---|---|")
    for ty in TYS:
        if ty not in O: continue
        k=O.index(ty);ls=float((t==k).mean());a=float(R["p"][:,k].mean());b=float(X["p"][:,k].mean())
        ra=float((R["p"][:,k]/np.maximum(R["d_exp"],1)).mean()*1800);rb=float((X["p"][:,k]/np.maximum(X["d_exp"],1)).mean()*1800)
        m=prev==k;pa=float(R["p"][m,k].mean()) if m.any() else float("nan");pb=float(X["p"][m,k].mean()) if m.any() else float("nan")
        print(f"| {ty} | {ls:.3f} | {a:.3f} | {b:.3f} | {ra:.2f} | {rb:.2f} | {pa:.3f} | {pb:.3f} |")
        if ty in ("move","attack_object","guard_position","stop","attack_move","enter","force_attack_ground") and (SPLIT or ty in ("move","attack_object","guard_position","stop")) and a>0.01 and abs(b/a-1)>LIM_SHARE: fails.append(f"{st} {ty} share {b/a-1:+.2f}")
        if ty in ("move","attack_object","attack_move") and m.sum()>50 and abs(pb-pa)>LIM_REP: fails.append(f"{st} P({ty}|{ty}) {pb-pa:+.3f}")
print("GATE:","PASS" if not fails else "FAIL");[print(" -",f) for f in fails]
sys.exit(1 if fails else 0)
