"""(3) enlarged: first Barracks decision on the 217 re-simulated rb_v7ab139_hard_a6 games (rep217/, first 40 decisions per game, exact),
v7 first-choice R/MD/Cap under each input ablation, MD share with a bootstrap 95% CI over games, and the paired change vs none."""
import numpy as np,glob,os,sys
sys.path.insert(0,r"C:\WarRoomBot\base_audit")
exec(open(r"C:\WarRoomBot\base_audit\first_choice.py").read().split("S={}")[0])
BA="C:/WarRoomBot/base_audit";rng=np.random.default_rng(0)
ref=ld(BA+"/rep217/v7_none.npz");m,ix,isR,isM,cap=first(ref)
R,M,PF,qn,qu=ix
def pcell(d):
    pr=d["p"][:,qn]*(d["ptm_q_sel"][:,R]+d["ptm_q_sel"][:,PF]);pm=d["p"][:,qn]*d["ptm_q_sel"][:,M];pc=d["p"][:,qu]*d["pu_cap_f"];z=pr+pm+pc+1e-12
    return np.stack([pr/z,pm/z,pc/z],1)
print(f"n first decisions {m.sum()} of {len(np.unique(ref['fid']))} games; labels R/MD/Cap {isR[m].mean():.2f}/{isM[m].mean():.2f}/{cap[m].mean():.2f}")
for k in ("frame","money","workers","units","structures","n_barracks"):
    print(f"  {k}: mean {np.mean(ref[k][m].astype(float)):.2f} median {np.median(ref[k][m].astype(float)):.2f}")
base=pcell(ref)[m]
def ci(x):
    b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(2000)];return np.percentile(b,[2.5,97.5])
print("\n| ablation | own R/MD/Cap | MD 95% CI | MD change vs none (paired, 95% CI) |\n|---|---|---|---|")
pro_ref=ld(BA+"/pro/v7_none.npz");pm_,pix,*_=first(pro_ref)
for f in sorted(glob.glob(BA+"/rep217/v7_*.npz")):
    n=os.path.basename(f)[3:-4];d=ld(f)
    if len(d["fid"])!=len(ref["fid"]): continue
    c=pcell(d)[m];md=c[:,1];dm=md-base[:,1];lo,hi=ci(md);dl,dh=ci(dm)
    print(f"| {n} | {c[:,0].mean():.2f} / {md.mean():.2f} / {c[:,2].mean():.2f} | {lo:.2f}-{hi:.2f} | {dm.mean():+.3f} ({dl:+.3f} to {dh:+.3f}) |")
print(f"\npro first-choice (n {pm_.sum()}) v7 none: MD {cell(pro_ref,pm_,pix)[1]:.2f}; labels MD {(pro_ref['type']==pro_ref['type'])[pm_].mean()*0+first(pro_ref)[3][pm_].mean():.2f}")
