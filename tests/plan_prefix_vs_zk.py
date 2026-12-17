import sys, glob, numpy as np
sys.path.insert(0, r"C:\Users\you\WarRoom_fix1port")
from bot.imitate import PlanState, keep_rows, plan_of, vocab_sizes, OT, N_BO
n_tmpl, n_upg = vocab_sizes()
files = sorted(glob.glob(r"C:\WarRoomBot\data\x_uvu\*.npz"))[::int(sys.argv[1])]
SYNC = sys.argv[2] if len(sys.argv) > 2 else "all"; SYNC = "none" if SYNC == "nosync" else SYNC; closed = 0   # all | player | none
a = []; over = 0; games_over = 0; reop = 0; stuck = []
for f in files:
    d = np.load(f); typ = d["type"].astype(np.int64); tm = d["tmpl"].astype(np.int64)
    keep, _ = keep_rows(d, typ); bo, _ = plan_of(typ, tm, keep, n_tmpl, n_upg)
    made = keep & np.isin(typ, [OT["construct"], OT["queue_unit"], OT["queue_upgrade"]]) & (tm >= 0)
    zk = np.minimum(np.concatenate([[0], np.cumsum(made)[:-1]]), N_BO)
    ps = PlanState(bo, reopen=False, sync=SYNC)    # only make rows are fed, so reopen never runs
    for r in np.nonzero(keep)[0]:
        k = int(ps.screen(int(d["frame"][r]), d["upgrades"][r], d["buildable"][r][:int(d["n_buildable"][r])]).sum())
        a.append(k - int(zk[r]))
        if made[r]: ps.order(int(typ[r]), int(tm[r]))
    over += ps.count["stuck_over_p99"]; games_over += ps.count["stuck_over_p99"] > 0; reop += ps.count["reopened"]; stuck.append(ps.count["longest_stuck_s"]); closed += ps.count["closed_by_state"]
a = np.array(a)
print(f"files {len(files)} rows {len(a)} exact {np.mean(a==0):.4f} state<train {np.mean(a<0):.4f} state>train {np.mean(a>0):.4f} mean {a.mean():.3f}")
print(f"sync {SYNC}: entries closed by state {closed}")
print(f"stuck_over_p99 {over} in {games_over} games; reopened {reop}; longest stuck p50 {np.median(stuck):.0f}s p99 {np.percentile(stuck,99):.0f}s max {max(stuck):.0f}s")
