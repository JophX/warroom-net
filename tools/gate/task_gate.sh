#!/bin/bash
# ON a host, driven by bot/gate_dispatch.py (bot/dispatch.py) over ssh: ONE task of the gate per call.  The pieces of host_gate.sh (play, post)
# cut into the units the central dispatcher hands out; same environment, same tools, same engine folder per tag.
#   task_gate.sh prep    TAG LEVEL MODEL                       the post step's pre-flight on this host (files, imports, the tag's engine); X servers
#   task_gate.sh game    TAG LEVEL MODEL N G AD [extra...]     ONE game (refusal_count --only G --parallel 1); row -> AD/merge/res.jsonl
#   task_gate.sh trace   TAG LEVEL REP AD                      edge trace of one replay -> AD/out/trace/bot_<replay>.json
#   task_gate.sh extract TAG LEVEL G REP AD                    engine re-simulation of one game -> AD/out/rs/npz/g<G>_*.npz (+ index fragment)
#   task_gate.sh score   TAG LEVEL MODEL AD BASE G...          re-score of games G (npz, fragments under BASE/rs) -> AD/merge/rs/scored.jsonl
#   task_gate.sh finish  TAG LEVEL                             crash dumps, counts, the engine removed; writes post.done ONLY when all counts match
# AD = the attempt's folder $D/stage/<attempt> (out/ is copied into $D, merge/ is appended / merged into $D by the dispatcher after the check).
# Nothing here writes a "done" marker except `finish`, and it checks the counts first.  nice 19, /scratch only, HOME=/scratch/user.
CMD=$1; TAG=$2; LEVEL=$3; shift 3
G=/scratch/user/gate; R=/scratch/user/angplay; D=$G/$TAG/${LEVEL//+/_}
[ "${LEVEL%%[_+]*}" = easy ] && export NEED_SIDECAR=0 || export NEED_SIDECAR=1   # (4 Nov) the .rep.wr.json sidecar is mandatory for re-simulation but easy
HERE=$(cd "$(dirname "$0")" && pwd)
T=${GATE_TREE:-$R/tree}
PLD=$G/$TAG/plans
EX=/scratch/user/ex3nov; XT=/scratch/user/angplay2/tree; TS=${GATE_TREE:-$XT}; EN=$D/engine
export WARROOM_PLANS=$PLD/plans.npz WARROOM_PLANS_NET=$PLD/plans_net.npz WARROOM_PLANS_V7=$PLD/plans_v7.npz
export HOME=/scratch/user WINEDLLOVERRIDES="ucrtbase=n,b" WINEDEBUG=-all OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/scratch/user/venv/bin/python3
ulimit -n 32768
mkdir -p $D/work $D/trace $D/rs/npz $D/rs/frag $D/stage

xvfb() {   # xvfb DISPLAYNUM
  if [ ! -e /tmp/.X11-unix/X$1 ]; then
    setsid nohup nice -n 19 Xvfb :$1 -nolisten tcp -maxclients 1024 -screen 0 1024x768x24 > $G/xvfb$1.log 2>&1 < /dev/null &
    sleep 3
  fi
}

if [ $CMD = prep ]; then
  MODEL=$1
  WINEPREFIX=/scratch/user/.wine_gate; [ -d $WINEPREFIX ] || cp -a /scratch/user/.wine90 $WINEPREFIX
  xvfb 74; xvfb 73
  for f in $HERE/mk_engine.sh $HERE/edge_trace.py $HERE/rs_env.sh $HERE/rs_extract.py $HERE/sidecar_guard.py $HERE/rs_score.py $MODEL \
           $EX/code/bot/extract.py $EX/code/warroom/replay.py $EX/index.json $EX/reps $XT/bot/extract.py $XT/warroom/replay.py $TS/bot/imitate.py \
           /scratch/user/.wine_ex /scratch/user/.wine90 $PY; do
    [ -e $f ] || { echo "prep: $f is missing on $(hostname -s)"; exit 1; }
  done
  $PY -I -c "import sys; sys.path[:0] = ['$HERE', '$EX/code']; import edge_trace" || { echo "prep: edge_trace does not import on $(hostname -s)"; exit 1; }
  ( cd $XT && PYTHONPATH=$XT $PY -c "import bot.extract, warroom.replay" ) || { echo "prep: bot.extract does not import"; exit 1; }
  [ -f $EN/.complete ] || { rm -rf $EN; bash $HERE/mk_engine.sh $R/lean $EN || { echo "prep: mk_engine failed"; exit 1; }; }
  [ -f $EN/.complete ] || exit 1
  echo "prep ok $(hostname -s)"

elif [ $CMD = game ]; then
  MODEL=$1; N=$2; GM=$3; AD=$4; shift 4
  export WINEPREFIX=/scratch/user/.wine_gate DISPLAY=:74
  export WARROOM_TRAINER=$R/lean PYTHONPATH=$T WARROOM_TRAINER_EXE=${WARROOM_PLAY_EXE:-WarRoomTrainer_e1x.exe} WARROOM_LEGAL=1 WARROOM_BUTTON_STATE=1
  export WARROOM_JOBS=$G/jobs; mkdir -p $G/jobs $AD/merge $AD/out/rs/frag
  xvfb 74
  cd $T
  rm -f $D/work/rc*[a-z]${GM}_*       # a failed earlier attempt of this game on this host
  nice -n 19 $PY -m bot.refusal_count --model $MODEL --games $N --levels "$LEVEL" \
    --opponent FactionAmerica --map 'UserData\Maps\!1v1 cxn 3 oils test\!1v1 cxn 3 oils test.map' --map-name '!1v1 cxn 3 oils' \
    --minutes 40 --temperature 0.8 --seed-offset 2700 --parallel 1 --only $GM "$@" \
    --out $AD/merge/res.jsonl --work $D/work < /dev/null
  RC=$?
  cp $AD/merge/res.jsonl $AD/out/rs/frag/g$GM.res.jsonl 2>/dev/null
  exit $RC

elif [ $CMD = checkgame ]; then      # checkgame TAG LEVEL G AD : the game's row and its replay
  GM=$1; AD=$2
  $PY -I - $AD/merge/res.jsonl $GM $D/work <<'PYEND' || exit 1
import json, os, re, sys
path, g, work = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rows = [json.loads(x) for x in open(path) if x.strip().startswith("{")]
rows = [r for r in rows if r.get("game") == g]
assert len(rows) == 1, f"{len(rows)} rows for game {g}"
r = rows[0]
assert not r.get("failed"), f"game failed to play: {r.get('failed_why')}"
assert r.get("frames", 0) > 0, "no frames"
assert r.get("won") is not None or r.get("length_s"), "neither a result nor a length"
reps = [f for f in os.listdir(work) if re.fullmatch(rf"rc[a-z]+{g}_[0-9a-f]+\.rep", f) and os.path.getsize(os.path.join(work, f)) > 0]
assert len(reps) == 1, f"replays {reps}"
if os.environ.get("NEED_SIDECAR") == "1":
    assert os.path.getsize(os.path.join(work, reps[0] + ".wr.json")) > 0, f"no .wr.json sidecar next to {reps[0]}"
PYEND

elif [ $CMD = trace ]; then
  REP=$1; AD=$2
  WINEPREFIX=/scratch/user/.wine_ex; export WINEPREFIX DISPLAY=:73
  export WARROOM_TRAINER=$EN WARROOM_REPLAYS=$EX/reps WARROOM_INDEX=$EX/index.json WARROOM_EXTRACT_EXE=WarRoomTrainer_e1x.exe PYTHONPATH=$HERE:$EX/code
  mkdir -p $AD/out/trace; B=$(basename $REP); B=${B%%.*}
  cd $HERE
  timeout 3000 nice -n 19 $PY -I -c "import sys;sys.path[:0]=['$HERE','$EX/code'];import edge_trace;edge_trace.main('$REP','$AD/out/trace/bot_$B.json','bot')"

elif [ $CMD = checktrace ]; then
  REP=$1; AD=$2; B=$(basename $REP); B=${B%%.*}
  $PY -I -c "import json,sys; d=json.load(open('$AD/out/trace/bot_$B.json')); assert d, 'empty trace'"

elif [ $CMD = extract ]; then
  GM=$1; REP=$2; AD=$3
  . $HERE/rs_env.sh
  export WARROOM_TRAINER=$EN WARROOM_EXTRACT_EXE=WarRoomTrainer_e1x.exe WARROOM_TRAINER_EXE=WarRoomTrainer_e1x.exe WARROOM_ROOT=$EN WARROOM_LOAD_PROCS=0
  export WINEPREFIX=/scratch/user/.wine90 DISPLAY=:73
  mkdir -p $AD/rs
  ( cd $XT; RES_JSONL=$AD/merge/res.jsonl nice -n 19 $PY $HERE/rs_extract.py $AD/rs 1 g$GM=$REP ) || exit 1
  mkdir -p $AD/out/rs/npz $AD/out/rs/frag $AD/merge/rs
  cp $AD/rs/npz/g${GM}_* $AD/rs/npz/g${GM}.done $AD/out/rs/npz/ || exit 1
  cp $AD/rs/index.json $AD/out/rs/frag/g$GM.index.json
  cp $AD/rs/index.json $AD/merge/rs/index.json
  rm -rf $AD/rs

elif [ $CMD = checkextract ]; then
  GM=$1; AD=$2
  $PY -I -c "
import glob, numpy as np
fs = glob.glob('$AD/out/rs/npz/g${GM}_*.npz'); assert len(fs) == 1, fs
z = np.load(fs[0]); assert z['type'].shape[0] > 0, 'no rows'
import os; assert os.path.getsize('$AD/out/rs/npz/g${GM}.done') >= 0
import json; assert 'g$GM' in json.load(open('$AD/merge/rs/index.json'))['games']"

elif [ $CMD = score ]; then
  MODEL=$1; AD=$2; BASE=$3; shift 3
  . $HERE/rs_env.sh
  export WARROOM_TRAINER=$EN WARROOM_EXTRACT_EXE=WarRoomTrainer_e1x.exe WARROOM_TRAINER_EXE=WarRoomTrainer_e1x.exe WARROOM_ROOT=$EN WARROOM_LOAD_PROCS=0
  rm -rf $AD/in; mkdir -p $AD/in/npz $AD/merge/rs
  for GM in "$@"; do ln -s $BASE/rs/npz/g${GM}_*.npz $AD/in/npz/; cat $BASE/rs/frag/g$GM.res.jsonl >> $AD/in/res.jsonl; done
  $PY -I - $AD/in/index.json $BASE/rs/frag "$@" <<'PYEND' || exit 1
import json, sys
out, frag, games = sys.argv[1], sys.argv[2], sys.argv[3:]
idx = {"games": {}}
for g in games:
    idx["games"].update(json.load(open(f"{frag}/g{g}.index.json"))["games"])
json.dump(idx, open(out, "w"))
PYEND
  export WARROOM_INDEX=$AD/in/index.json
  ( cd $TS; PYTHONPATH=$TS nice -n 19 $PY $HERE/rs_score.py $MODEL $AD/in/npz $AD/merge/rs/scored.jsonl $AD/in/res.jsonl > $AD/score.log 2>&1 < /dev/null )
  RC=$?
  echo "rs_score rc=$RC" >> $AD/score.log
  [ $RC -eq 0 ] || { tail -n 5 $AD/score.log; exit $RC; }
  rm -rf $AD/in

elif [ $CMD = checkscore ]; then
  AD=$1; shift
  $PY -I - $AD/merge/rs/scored.jsonl $AD/score.log "$@" <<'PYEND' || { tail -n 3 $AD/score.log; exit 1; }
import json, sys
path, log, games = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = [json.loads(x) for x in open(path) if x.strip().startswith("{")]
txt = open(log).read()
assert "rs_score rc=0" in txt, "rs_score did not end with rc=0"
n = int(txt.split("\nrows ")[-1].split()[0]) if "\nrows " in txt else -1
assert n == len(rows), f"log says {n} rows, file has {len(rows)}"
have = {r["file"].split("_")[0] for r in rows}
miss = [g for g in games if f"g{g}" not in have]
assert not miss, f"no rows for games {miss}"
assert all(r["file"].split("_")[0] in {f"g{g}" for g in games} for r in rows), "rows of other games"
PYEND

elif [ $CMD = finish ]; then
  PF=$D/post.done; PL=$D/post.log
  NR=$(ls $D/work/*.rep 2>/dev/null | wc -l)
  NT=$(ls $D/trace/bot_*.json 2>/dev/null | wc -l); NN=$(ls $D/rs/npz/g*.npz 2>/dev/null | wc -l)
  NG=$(for r in $D/work/*.rep; do basename $r .rep | sed 's/^rc[a-z]*\([0-9]*\)_.*/\1/'; done | sort -u | wc -l)
  NS=$($PY -I -c "
import json
print(len({json.loads(x)['file'].split('_')[0] for x in open('$D/rs/scored.jsonl') if x.strip().startswith('{')}))" 2>/dev/null || echo 0)
  NC=$(ls $EN/UserData/CrashDumps 2>/dev/null | wc -l)
  if [ $NC -gt 0 ] || [ -e $EN/UserData/ReleaseCrashInfo.txt ]; then
    mkdir -p $D/crash; cp -a $EN/UserData/CrashDumps/. $D/crash/ 2>/dev/null; cp $EN/UserData/ReleaseCrashInfo.txt $D/crash/ 2>/dev/null
  fi
  echo "$(date '+%F %T') dispatcher post on $(hostname -s): $NR replays of $NG games: $NT traces, $NN npz, $NS games re-scored; $NC crash dumps" >> $PL
  rm -rf $EN $D/stage_in $D/stage
  if [ $NR -gt 0 ] && [ $NT -eq $NR ] && [ $NN -eq $NG ] && [ $NS -eq $NG ]; then echo post-done > $PF
  else echo "post-failed: $(hostname -s): $NR replays of $NG games, $NT traces, $NN npz, $NS re-scored" > $PF; exit 1; fi
fi
