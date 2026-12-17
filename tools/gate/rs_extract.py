"""Re-simulate bot replays headless (bot.extract.one_game) -> one npz per game. usage: rs_extract.py OUTDIR PAR LABEL=repfile ..."""
import gzip, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sidecar_guard as SG
from concurrent.futures import ThreadPoolExecutor
R = "/scratch/user/statcheck/rs"
out, par = sys.argv[1], int(sys.argv[2])
items = [a.split("=", 1) for a in sys.argv[3:]]
inbox = os.path.join(out, "inbox"); os.makedirs(inbox, exist_ok=True)
from warroom.replay import read_replay
games = {}
for lab, rep in items:
    r = read_replay(rep)
    slot = next(s.index for s in r.slots if s.kind == "human" and "WarRoom" in (s.name or ""))
    with open(rep, "rb") as fi, gzip.open(os.path.join(inbox, lab + ".rep.gz"), "wb") as fo:
        shutil.copyfileobj(fi, fo)
    # (4 Nov) the sidecar travels with the replay; without it nocheat+oil games drift at ~frame 4200 (NEED_SIDECAR=1 by the gate for every level but easy)
    try:
        SG.stage(rep, os.path.join(inbox, lab + ".rep"), SG.need_sidecar())
    except SG.SidecarMissing as e:
        sys.exit(f"rs_extract: {lab}: {e}")
    games[lab] = {"map": "!1v1 cxn 3 oils", "cash": 10500, "version": "x", "players": [{"slot": slot, "id": None, "side": "USA", "top": False, "won": False}]}
idx = os.path.join(out, "index.json"); json.dump({"games": games}, open(idx, "w"))
os.environ["WARROOM_INDEX"] = idx; os.environ["WARROOM_REPLAYS"] = inbox
from bot import extract as X
X.INDEX, X.PRO_REPLAYS = idx, inbox
_run = X.run_extract
def _run_sc(rep_name, wanted, until_s, work):       # rep_name x_<lab>.rep: its sidecar is inbox/<lab>.rep.wr.json
    SG.stage(os.path.join(inbox, rep_name[2:]), os.path.join(X.ladder.TRAINER, "UserData", "Replays", "warroom", rep_name), SG.need_sidecar())
    return _run(rep_name, wanted, until_s, work)
X.run_extract = _run_sc
npz = os.path.join(out, "npz"); os.makedirs(npz, exist_ok=True)
t0 = time.time()
with ThreadPoolExecutor(par) as ex:
    for m in ex.map(lambda l: X.one_game(l, games[l], 2500, npz), list(games)):
        print(f"[{time.time()-t0:.0f}s] {m}"[:300], flush=True)

# the re-simulated length must be the recorded one (+-2 s, bot/replay_guard.py): RES_JSONL = the games' res.jsonl (label g<N> = row "game" N)
lens = {}
if os.environ.get("RES_JSONL") and os.path.isfile(os.environ["RES_JSONL"]):
    for ln in open(os.environ["RES_JSONL"]):
        if ln.strip().startswith("{"):
            r = json.loads(ln)
            lens[f"g{r.get('game')}"] = r.get("length_s")
bad = []
for lab in games:
    vf = os.path.join(npz, lab + ".verdict.json")
    if not os.path.isfile(vf):
        bad.append(f"{lab}: no verdict")
        continue
    why = SG.length_problem(json.load(open(vf)).get("sim"), lens.get(lab))
    if why:
        bad.append(f"{lab}: {why}")
if bad:
    for b in bad:
        print("LENGTH-CHECK FAILED " + b, flush=True)
    sys.exit(1)
