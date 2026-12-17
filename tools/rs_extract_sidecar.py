"""rs_extract.py (the gate's re-simulation of bot replays, bot.extract.one_game -> one npz per game) that also copies the replay's
.wr.json sidecar (env SIDECAR=file) next to the replay the engine plays. Without it a nocheat+oil gate game drifts at ~frame 4200
(the AI's no-cheat/oil settings are not reproduced) and the extraction keeps only ~60 s (4 Nov, tools/bot_replay_audit.py).
usage: SIDECAR=x.wr.json rs_extract_sidecar.py OUTDIR PAR LABEL=repfile ..."""
import gzip, json, os, shutil, sys, time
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
    games[lab] = {"map": "!1v1 cxn 3 oils", "cash": 10500, "version": "x", "players": [{"slot": slot, "id": None, "side": "USA", "top": False, "won": False}]}
idx = os.path.join(out, "index.json"); json.dump({"games": games}, open(idx, "w"))
os.environ["WARROOM_INDEX"] = idx; os.environ["WARROOM_REPLAYS"] = inbox
from bot import extract as X
X.INDEX, X.PRO_REPLAYS = idx, inbox
_run = X.run_extract
def _run_sc(rep_name, wanted, until_s, work):
    if os.environ.get("SIDECAR"):
        shutil.copyfile(os.environ["SIDECAR"], os.path.join(X.ladder.TRAINER, "UserData", "Replays", "warroom", rep_name) + ".wr.json")
    return _run(rep_name, wanted, until_s, work)
X.run_extract = _run_sc
npz = os.path.join(out, "npz"); os.makedirs(npz, exist_ok=True)
t0 = time.time()
with ThreadPoolExecutor(par) as ex:
    for m in ex.map(lambda l: X.one_game(l, games[l], 2500, npz), list(games)):
        print(f"[{time.time()-t0:.0f}s] {m}"[:300], flush=True)
