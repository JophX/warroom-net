"""Gate for the hist_split variant (operator's list, 5 Nov). usage: gate_split.py NAME  (own/v7ab139_c__NAME.npz, pro/NAME.npz).
Runs whole_dist_gate --split (non-production TV<=0.01, move share/P(move|move)/delay = v7), then the production cells on own states
(0,3+), (1,2), (2+,0+) vs v7 and the pros, Capture >=0.10 at (0,3+), overall capture >= labels, and pro template/upgrade NLL <= v7+0.05."""
import sys,subprocess,io,contextlib,numpy as np
sys.path.insert(0,r"C:\Users\you\WarRoom\tools\base_audit")
import own_vs_pro as O_
BA="C:/WarRoomBot/base_audit";name=sys.argv[1];fails=[]
r=subprocess.run([sys.executable,BA+"/whole_dist_gate.py",name,"--split"],capture_output=True,text=True)
print("\n".join(l for l in r.stdout.splitlines() if "Warn" not in l))
if r.returncode: fails.append("whole_dist_gate --split FAIL")
def cells(st,names):
    f0=BA+(f"/own/v7ab139_c__v7_none.npz" if st=="own" else "/pro/v7_none.npz");ref=dict(O_.load(f0))
    Ot=list(ref["order_types"]);qu,qn=Ot.index("queue_upgrade"),Ot.index("queue_unit");sel=list(ref["sel"])
    R,M,PF=sel.index("InfantryRanger"),sel.index("InfantryMissileDefender"),sel.index("InfantryPathfinder")
    f,fr,t,col=ref["fid"],ref["frame"],ref["type"],ref["tm_col"]
    isR=(t==qn)&np.isin(col,[R,PF]);isM=(t==qn)&(col==M);cap=(t==qu)&(ref["up_lab"]==80)
    nR=np.zeros(len(t),int);nM=np.zeros(len(t),int);order=np.lexsort((fr,f))
    for g in np.unique(f):
        i=order[f[order]==g];nR[i]=np.cumsum(isR[i])-isR[i];nM[i]=np.cumsum(isM[i])-isM[i]
    dec=(isR|isM|cap)&~ref["cap_owned"]&~ref["cap_queued"]
    C={"(0,3+)":dec&(nR==0)&(nM>=3),"(1,2)":dec&(nR==1)&(nM==2),"(2+,any)":dec&(nR>=2),"all":dec}
    res={}
    for n in names:
        d=O_.load(BA+(f"/own/v7ab139_c__{n}.npz" if st=="own" else f"/pro/{n}.npz"))
        for k,m in C.items():
            if m.sum()<5: continue
            pr=d["p"][m,qn]*(d["ptm_q_sel"][m,R]+d["ptm_q_sel"][m,PF]);pm=d["p"][m,qn]*d["ptm_q_sel"][m,M];pc=d["p"][m,qu]*d["pu_cap_f"][m];z=pr+pm+pc+1e-12
            res[(n,k)]=[float(np.mean(pr/z)),float(np.mean(pm/z)),float(np.mean(pc/z))]
            res[("label",k)]=[float(isR[m].mean()),float(isM[m].mean()),float(cap[m].mean())];res[("n",k)]=int(m.sum())
    return res
f3=lambda v:" / ".join(f"{a:.2f}" for a in v)
own=cells("own",["v7_none",name]);pro=cells("pro",["v7_none",name])
print("## production cells, R / MD / Capture");print("| cell | n own | own labels | own v7 | own split | n pro | pro labels | pro v7 | pro split |");print("|---|---|---|---|---|---|---|---|---|")
for k in ("(0,3+)","(1,2)","(2+,any)","all"):
    if ("label",k) in own:
        print(f"| {k} | {own[('n',k)]} | {f3(own[('label',k)])} | {f3(own[('v7_none',k)])} | {f3(own[(name,k)])} | {pro.get(('n',k),'-')} | {f3(pro[('label',k)]) if ('label',k) in pro else '-'} | {f3(pro[('v7_none',k)]) if ('v7_none',k) in pro else '-'} | {f3(pro[(name,k)]) if (name,k) in pro else '-'} |")
if own[(name,"(0,3+)")][2]<0.10: fails.append(f"Capture at (0,3+) {own[(name,'(0,3+)')][2]:.2f} < 0.10")
if own[(name,"all")][2]<own[("label","all")][2]-0.02: fails.append(f"overall capture {own[(name,'all')][2]:.2f} < labels {own[('label','all')][2]:.2f}")
for k in ("(0,3+)","(1,2)","(2+,any)"):   # toward the pros: not farther from the pro labels than v7 is, on R/MD
    if (name,k) in own and ("label",k) in pro:
        dv=sum(abs(a-b) for a,b in zip(own[("v7_none",k)],pro[("label",k)])); ds=sum(abs(a-b) for a,b in zip(own[(name,k)],pro[("label",k)]))
        print(f"  {k}: L1 distance to pro labels v7 {dv:.2f} split {ds:.2f}")
        if ds>dv+0.02: fails.append(f"cell {k} moved away from the pros ({dv:.2f} -> {ds:.2f})")
R=np.load(BA+"/pro/v7_none.npz",allow_pickle=True);X=np.load(BA+f"/pro/{name}.npz",allow_pickle=True);O=list(R["order_types"]);t=R["type"]
nl=lambda a,m:float(-np.log(np.clip(a[m&np.isfinite(a)],1e-9,1)).mean())
for key,ty,col in (("pm","queue_unit","template"),("pu","queue_upgrade","upgrade")):
    m=t==O.index(ty);a,b=nl(R[key],m),nl(X[key],m)
    print(f"pro {col} NLL (label {ty}): v7 {a:.3f} split {b:.3f}")
    if b>a+0.05: fails.append(f"pro {col} NLL {b:.3f} > v7 {a:.3f} + 0.05")
print("SPLIT GATE:","PASS" if not fails else "FAIL");[print(" -",f) for f in fails]
