#!/bin/bash
# ON a host (hostc / hostd), driven by bot/v7_gate.py over ssh.  nice 19, /scratch only, HOME=/scratch/user, own display and wine prefix.
#   host_gate.sh play   TAG LEVEL MODEL GAMES PAR ONLY [extra refusal_count args]   games vs the game AI (refusal_count harness, with a plan:
#                                                                                   its default; "--no-plan" as an extra arg plays without one)
#   host_gate.sh post   TAG LEVEL MODEL PAR                                         edge trace + engine re-simulation + re-score of the games
#   host_gate.sh pl     TAG - MODEL GAMES PAR F                                     the pro-length take-over eval
#   host_gate.sh verify TAG LEVEL GAME...                                           CRC check of the games' replays (headless, full length, 0 mismatches)
# Outputs: /scratch/user/gate/TAG/LEVEL/{res.jsonl,work/,trace/,rs/,verify/}.   Max 88 games per Wine server: PAR is kept <= 40.
# GATE_TREE (v7_gate --tree: a git archive of one commit in $G/trees/<sha>) is the code of play, rs_score and pl; unset, the
# hosts' trees as before (play $R/tree, rs_score angplay2/tree, pl pld/tree). rs_extract keeps angplay2/tree's extraction.
# The scripts this one runs (rs_env.sh, rs_extract.py, rs_score.py, pro_length_run.sh) are the ones next to it: $G/tools, or a --tree's tools/gate.
# The plan libraries are the tag's copies in $G/TAG/plans (v7_gate pushes them, md5-checked), the same files for play, the re-score and pl.
CMD=$1; TAG=$2; LEVEL=$3
G=/scratch/user/gate; R=/scratch/user/angplay; D=$G/$TAG/${LEVEL//+/_}
[ "${LEVEL%%[_+]*}" = easy ] && export NEED_SIDECAR=0 || export NEED_SIDECAR=1   # (4 Nov) the .rep.wr.json sidecar is mandatory for re-simulation but easy
HERE=$(cd "$(dirname "$0")" && pwd)
T=${GATE_TREE:-$R/tree}
PLD=$G/$TAG/plans
export WARROOM_PLANS=$PLD/plans.npz WARROOM_PLANS_NET=$PLD/plans_net.npz WARROOM_PLANS_V7=$PLD/plans_v7.npz
export HOME=/scratch/user WINEPREFIX=/scratch/user/.wine_gate DISPLAY=:74 WINEDLLOVERRIDES="ucrtbase=n,b" WINEDEBUG=-all
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/scratch/user/venv/bin/python3
ulimit -n 32768
mkdir -p $D/work $D/verify $G/tools
if [ ! -d $WINEPREFIX ]; then cp -a /scratch/user/.wine90 $WINEPREFIX; fi
if [ ! -e /tmp/.X11-unix/X74 ]; then
  setsid nohup nice -n 19 Xvfb :74 -nolisten tcp -maxclients 1024 -screen 0 1024x768x24 > $G/xvfb74.log 2>&1 < /dev/null &
  sleep 3
fi

if [ $CMD = play ]; then
  MODEL=$4; GAMES=$5; PAR=$6; ONLY=$7; shift 7
  export WARROOM_TRAINER=$R/lean PYTHONPATH=$T WARROOM_TRAINER_EXE=${WARROOM_PLAY_EXE:-WarRoomTrainer_e1x.exe} WARROOM_LEGAL=1 WARROOM_BUTTON_STATE=1
  export WARROOM_JOBS=$G/jobs; mkdir -p $G/jobs
  cd $T
  date +%s >> $D/t0.txt
  echo "$(date '+%F %T') tree $T tools $HERE plans $(md5sum $WARROOM_PLANS $WARROOM_PLANS_NET $WARROOM_PLANS_V7 2>&1 | cut -c1-8 | tr '\n' ' ')" >> $D/run.log
  nice -n 19 $PY -m bot.refusal_count --model $MODEL --games $GAMES --levels "$LEVEL" \
    --opponent FactionAmerica --map 'UserData\Maps\!1v1 cxn 3 oils test\!1v1 cxn 3 oils test.map' --map-name '!1v1 cxn 3 oils' \
    --minutes 40 --temperature 0.8 --seed-offset 2700 --parallel $PAR ${ONLY:+--only $ONLY} "$@" \
    --out $D/res.jsonl --work $D/work >> $D/run.log 2>&1 < /dev/null
  echo "rc=$?" >> $D/run.log
  date +%s >> $D/t1.txt
elif [ $CMD = post ]; then
  # (4 Nov) The post step sets up what it needs on whichever host it runs, or writes "post-failed: <why>" to post.done and stops
  # (v7_gate stops with that line). Before, it read folders made by hand on hostc and hostd only (statcheck/rs/lean, ex3nov/code):
  # hosta's and hostb's games were never traced or re-simulated, post.done said post-done all the same, and the gate scored
  # the other hosts' games without a word. Each tag works in its own engine folder $D/engine (mk_engine.sh from the play engine
  # $R/lean: the exe 13eb1446, game files and configuration of statcheck/rs/lean and ex3nov/lean), so two tags on one host never
  # share UserData/Replays/warroom (the re-simulation writes x_g<N>.rep there, the trace et_<replay>.rep); removed at the end.
  MODEL=$4; PAR=$5
  PF=$D/post.done; PL=$D/post.log; EN=$D/engine
  EX=/scratch/user/ex3nov             # the edge trace's code (code/: the bot.extract and warroom it was measured with) and inputs
  XT=/scratch/user/angplay2/tree      # rs_extract's code (bot.extract)
  TS=${GATE_TREE:-$XT}                  # rs_score's code: the tag's tree (the model's)
  rm -f $PF
  fail() { echo "$(date '+%F %T') post-failed: $*" >> $PL; echo "post-failed: $(hostname -s): $*" > $PF; rm -rf $EN; exit 1; }
  NR=$(ls $D/work/*.rep 2>/dev/null | wc -l)
  echo "$(date '+%F %T') post on $(hostname -s): $NR replays, tools $HERE, rs_score tree $TS" >> $PL
  [ $NR -gt 0 ] || fail "no replays in $D/work"
  for f in $HERE/mk_engine.sh $HERE/edgetr_run.sh $HERE/edge_trace.py $HERE/rs_env.sh $HERE/rs_extract.py $HERE/sidecar_guard.py $HERE/rs_score.py $HERE/post_verdict.py $MODEL \
           $EX/code/bot/extract.py $EX/code/warroom/replay.py $EX/index.json $EX/reps $XT/bot/extract.py $XT/warroom/replay.py $TS/bot/imitate.py \
           /scratch/user/.wine_ex /scratch/user/.wine90 /scratch/user/venv/bin/python; do     # the prefixes: the trace's, the re-simulation's
    [ -e $f ] || fail "$f is missing"
  done
  $PY -I -c "import sys; sys.path[:0] = ['$HERE', '$EX/code']; import edge_trace" >> $PL 2>&1 || fail "edge_trace.py does not import with $EX/code ($PL)"
  ( cd $XT && PYTHONPATH=$XT $PY -c "import bot.extract, warroom.replay" ) >> $PL 2>&1 || fail "bot.extract of $XT does not import ($PL)"
  rm -rf $EN                            # a run stopped half-way leaves its engine folder: built again, with empty Replays
  bash $HERE/mk_engine.sh $R/lean $EN >> $PL 2>&1 || fail "mk_engine.sh $R/lean $EN: $(tail -n 1 $PL)"
  mkdir -p $D/trace $D/rs
  # 1. edge trace (edge_trace.py next to this script, in the tag's engine; prefix .wine_ex; headless, as the re-simulation)
  ls $D/work/*.rep | sed 's/^/bot /' > $D/trace.list
  EDGETR_ENGINE=$EN EDGETR_CODE=$HERE EDGETR_DISPLAY=:73 nice -n 19 bash $HERE/edgetr_run.sh $D/trace.list $PAR $D/trace > /dev/null 2>&1 < /dev/null
  # 2. engine re-simulation of the bot replays -> npz in the pros' format, then the teacher-forced probability of every decision,
  #    fed each game's own plan, won and cash as it played them (rs_score.py reads the games' res.jsonl)
  . $HERE/rs_env.sh
  # the tag's engine and its exe (rs_env.sh names statcheck/rs's: WarRoomTrainer.exe, the same 13eb1446), nothing written to statcheck/rs
  export WARROOM_TRAINER=$EN WARROOM_EXTRACT_EXE=WarRoomTrainer_e1x.exe WARROOM_TRAINER_EXE=WarRoomTrainer_e1x.exe WARROOM_ROOT=$EN WARROOM_LOAD_PROCS=0
  ARGS=""
  for r in $D/work/*.rep; do ARGS="$ARGS g$(basename $r .rep | sed 's/^rc[a-z]*\([0-9]*\)_.*/\1/')=$r"; done
  rm -rf $D/rs; mkdir -p $D/rs
  ( cd $XT; RES_JSONL=$D/res.jsonl nice -n 19 $PY $HERE/rs_extract.py $D/rs $PAR $ARGS > $D/rs/extract.log 2>&1 < /dev/null )
  export WARROOM_INDEX=$D/rs/index.json
  ( cd $TS; PYTHONPATH=$TS nice -n 19 $PY $HERE/rs_score.py $MODEL $D/rs/npz $D/rs/scored.jsonl $D/res.jsonl > $D/rs/score.log 2>&1 < /dev/null )
  RC=$?
  echo "rs_score $HERE/rs_score.py tree $TS rc=$RC" >> $D/rs/score.log
  # 3. the engine's crash dumps (kept in $D/crash), then the tag's engine and the replay copies removed
  NC=$(ls $EN/UserData/CrashDumps 2>/dev/null | wc -l)
  if [ $NC -gt 0 ] || [ -e $EN/UserData/ReleaseCrashInfo.txt ]; then
    mkdir -p $D/crash; cp -a $EN/UserData/CrashDumps/. $D/crash/ 2>/dev/null; cp $EN/UserData/ReleaseCrashInfo.txt $D/crash/ 2>/dev/null
    echo "$(date '+%F %T') the engine left $NC crash dumps ($D/crash): $(head -c 300 $EN/UserData/ReleaseCrashInfo.txt 2>/dev/null | tr '\n' ' ')" >> $PL
  fi
  rm -rf $EN $D/rs/inbox
  # 4. the verdict (post_verdict.py, its counts to post.log): post-done only when rs_score exited 0 with a row for every kept decision
  #    of every game (rs/scored.count.json, written after rs_score's own check), a trace per replay (bot_<replay>.json) and an npz
  #    per game (rs_extract's g<N>); else post-failed: <why>. (4 Nov: post-done was written whatever rs_score did.)
  $PY -I $HERE/post_verdict.py $D $RC >> $PL 2>&1 && exit 0
  grep -q '^post-failed' $PF 2>/dev/null || fail "post_verdict.py reached no verdict ($PL)"
  exit 1
elif [ $CMD = pl ]; then
  # host_gate.sh pl TAG - MODEL GAMES PAR F : the pro-length take-over eval (bot.pro_length_eval, unchanged; its data is in /scratch/user/pld on hostc, hostd, hostb)
  MODEL=$4; GAMES=$5; PAR=$6; FS=$7
  P=/scratch/user/pld; O=$G/$TAG/pl; mkdir -p $O
  TP=${GATE_TREE:-$P/tree}
  GATE_TREE=$TP bash $HERE/pro_length_run.sh $MODEL $GAMES $PAR $O --F $FS
  cd $TP
  WARROOM_UPGRADES=$R/lean/UserData/WarRoom/upgrades.json PYTHONPATH=$TP WARROOM_INDEX=$P/index.json WARROOM_TAKEOVER_CACHE=$P/cache nice -n 19 $PY -m bot.pro_length_eval measure \
    --res $O/res.jsonl --work $O/work --src $P/src --ts 11,13,15 --F $FS --json $O/measure.json > $O/measure.txt 2>&1 < /dev/null
  echo post-done > $O/pl.done
elif [ $CMD = verify ]; then
  shift 3
  cd $R/lean
  for GM in "$@"; do
    (
      P=$(ls $D/work 2>/dev/null | grep -E "^rc[a-z]+${GM}_[0-9a-f]+\.rep$" | head -1 | sed "s|^|$D/work/|")
      [ -n "$P" ] || { echo "g$GM no-replay"; exit; }
      B=$(basename $P .rep)
      cp $P UserData/Replays/gate_${TAG}_${B}.rep
      [ -f $P.wr.json ] && cp $P.wr.json UserData/Replays/gate_${TAG}_${B}.rep.wr.json
      timeout 1500 nice -n 19 wine WarRoomTrainer_e1x.exe -headless -nologo -wrstopat 2500 -replay gate_${TAG}_${B}.rep > $D/verify/$B.txt 2>&1 < /dev/null
      echo "g$GM $B rc=$? time=$(grep -o 'Game Time: [0-9:/]*' $D/verify/$B.txt | tail -n 1) mismatch=$(grep -c 'CRC Mismatch' $D/verify/$B.txt) md5=$(md5sum < $P | cut -c1-12)"
      rm -f UserData/Replays/gate_${TAG}_${B}.rep UserData/Replays/gate_${TAG}_${B}.rep.wr.json
    ) &
  done
  wait
fi
