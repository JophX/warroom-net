"""(3) first Barracks decision per game: own vs pro states, labels, v7 cell under each input-group ablation. usage: first_choice.py"""
import numpy as np,glob,os
BA="C:/WarRoomBot/base_audit"
def ld(f): return dict(np.load(f,allow_pickle=True))
def first(ref):
    O=list(ref["order_types"]);qu,qn=O.index("queue_upgrade"),O.index("queue_unit");sel=list(ref["sel"])
    R,M,PF=sel.index("InfantryRanger"),sel.index("InfantryMissileDefender"),sel.index("InfantryPathfinder")
    t=ref["type"];col=ref["tm_col"];isR=(t==qn)&np.isin(col,[R,PF]);isM=(t==qn)&(col==M);cap=(t==qu)&(ref["up_lab"]==80)
    dec=(isR|isM|cap);f=ref["fid"];fr=ref["frame"];m=np.zeros(len(t),bool)
    for g in np.unique(f):
        i=np.where((f==g)&dec)[0]
        if len(i): m[i[np.argmin(fr[i])]]=True
    return m,(R,M,PF,qn,qu),isR,isM,cap
def cell(d,m,ix):
    R,M,PF,qn,qu=ix;pr=d["p"][m,qn]*(d["ptm_q_sel"][m,R]+d["ptm_q_sel"][m,PF]);pm=d["p"][m,qn]*d["ptm_q_sel"][m,M];pc=d["p"][m,qu]*d["pu_cap_f"][m];z=pr+pm+pc+1e-12
    return np.mean(pr/z),np.mean(pm/z),np.mean(pc/z)
S={}
for st,f0,pat in (("own",BA+"/own/v7ab139_c__v7_none.npz",BA+"/own/v7ab139_c__v7_%s.npz"),("pro",BA+"/pro/v7_none.npz",BA+"/pro/v7_%s.npz")):
    ref=ld(f0);m,ix,isR,isM,cap=first(ref);S[st]=(ref,m,ix,pat)
    print(f"## {st}: n first decisions {m.sum()}; labels R/MD/Cap {isR[m].mean():.2f}/{isM[m].mean():.2f}/{cap[m].mean():.2f}")
    for k in ("frame","money","income","workers","units","structures","low_power","n_barracks","n_inf","cap_owned"):
        print(f"  {k}: mean {np.mean(ref[k][m].astype(float)):.2f} median {np.median(ref[k][m].astype(float)):.2f}")
print("\n| ablation | own first-choice R/MD/Cap | pro first-choice R/MD/Cap |\n|---|---|---|")
names=sorted({os.path.basename(f).split("_",1)[1][:-4] if st=="pro" else os.path.basename(f).split("__v7_",1)[1][:-4] for st in S for f in glob.glob(S[st][3].replace("%s","*"))})
for n in names:
    row=[]
    for st in ("own","pro"):
        ref,m,ix,pat=S[st];f=pat%n
        
        try: row.append("%.2f / %.2f / %.2f"%cell(ld(f),m,ix))
        except Exception: row.append("-")
    print(f"| {n} | {row[0]} | {row[1]} |")
