"""Which head carries the Barracks-cell shift: P(qu)/(P(qu)+P(qupg)) type split, template share Ranger vs MD, P(capture|upgrade)."""
import sys,glob,os,numpy as np
sys.path.insert(0,r"C:\Users\you\WarRoom\tools\base_audit")
import own_vs_pro as O_
st=sys.argv[1]; BA="C:/WarRoomBot/base_audit"
pat=BA+("/own/v7ab139_c__*.npz" if st=="own" else "/pro/*.npz")
ref=dict(O_.load(BA+("/own/v7ab139_c__v7_none.npz" if st=="own" else "/pro/v7_none.npz")))
Ot=list(ref["order_types"]);qu,qn=Ot.index("queue_upgrade"),Ot.index("queue_unit");sel=list(ref["sel"])
R,M,PF=sel.index("InfantryRanger"),sel.index("InfantryMissileDefender"),sel.index("InfantryPathfinder")
f,fr,t,col=ref["fid"],ref["frame"],ref["type"],ref["tm_col"]
isR=(t==qn)&np.isin(col,[R,PF]);isM=(t==qn)&(col==M);cap=(t==qu)&(ref["up_lab"]==80)
nR=np.zeros(len(t),int);nM=np.zeros(len(t),int);order=np.lexsort((fr,f))
for g in np.unique(f):
    i=order[f[order]==g];nR[i]=np.cumsum(isR[i])-isR[i];nM[i]=np.cumsum(isM[i])-isM[i]
dec=(isR|isM|cap)&~ref["cap_owned"]&~ref["cap_queued"]
cells={"0,3+":dec&(nR==0)&(nM>=3),"all":dec,"1,2":dec&(nR==1)&(nM==2),"2+,0+":dec&(nR>=2)}
print(f"### {st}: Barracks decomposition  [P(unit|{{unit,upg}}) | P(Ranger|unit) | P(capture|upg) | R/MD/Cap]")
print("| model_ablation | "+" | ".join(cells)+" |");print("|---|"+"---|"*len(cells))
for fn in sorted(glob.glob(pat)):
    b=os.path.basename(fn)[:-4];b=b.split("__",1)[1] if "__" in b else b
    if b.split("_",1)[0] not in("v7","it10a","it10b"):continue
    d=O_.load(fn)
    if "ptm_q_sel" not in d or len(d["p"])!=len(t):continue
    out=[]
    for k,m in cells.items():
        if m.sum()<5: out.append("-");continue
        pu_=d["p"][m,qn];pg_=d["p"][m,qu];tr=d["ptm_q_sel"][m,R]+d["ptm_q_sel"][m,PF];tm=d["ptm_q_sel"][m,M]
        pr=pu_*tr;pm=pu_*tm;pc=pg_*d["pu_cap_f"][m];z=pr+pm+pc+1e-12
        out.append(f"{np.mean(pu_/(pu_+pg_+1e-12)):.2f} | {np.mean(tr/(tr+tm+1e-12)):.2f} | {np.mean(d['pu_cap_f'][m]):.2f} | {np.mean(pr/z):.2f}/{np.mean(pm/z):.2f}/{np.mean(pc/z):.2f} (n{m.sum()})")
    print(f"| {b} | "+" | ".join(out)+" |")
