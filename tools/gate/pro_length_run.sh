#!/bin/bash
# pro_length_run.sh MODEL GAMES PAR OUTDIR [extra pro_length_eval play args]  -- pro-length take-over eval on hostc/hostd (run under nice 19)
# Needs in /scratch/user/pld: tree/ (a copy of angplay2/tree with this branch's warroom/trainer.py, bot/takeover_rl.py, bot/pro_length_eval.py), src/<gid>.rep.gz, npz/<gid>_<slot>.npz, cache/ (takeover_rl prepare), index.json
# GATE_TREE (v7_gate --tree: a git archive of one commit) replaces pld/tree as the code; the data stays in pld.
# Each seat plays its own plan (pro_length_eval's default) from the caller's libraries (host_gate.sh pl: the tag's md5-checked copies);
# run alone, the ones it used before 4 Nov (rl/plans.npz, angplay/models/plans_net.npz: the same md5s as C:\WarRoomBot\models' on 4 Nov).
MODEL=$1; GAMES=$2; PAR=$3; D=$4; shift 4
R=/scratch/user/angplay; R2=/scratch/user/angplay2; P=/scratch/user/pld; G=/scratch/user/gate
T=${GATE_TREE:-$P/tree}
mkdir -p $D/work
export HOME=/scratch/user WINEPREFIX=/scratch/user/.wine90 DISPLAY=:73 WINEDLLOVERRIDES="ucrtbase=n,b" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WINEDEBUG=-all
export WARROOM_TRAINER=$R/lean PYTHONPATH=$T WARROOM_TRAINER_EXE=${WARROOM_PLAY_EXE:-WarRoomTrainer_e1x.exe} WARROOM_LEGAL=1 WARROOM_BUTTON_STATE=1 PYTHONUNBUFFERED=1
export WARROOM_PLANS=${WARROOM_PLANS:-/scratch/user/rl/plans.npz} WARROOM_PLANS_NET=${WARROOM_PLANS_NET:-$R/models/plans_net.npz}
export WARROOM_JOBS=$P/jobs WARROOM_INDEX=$P/index.json WARROOM_TAKEOVER_CACHE=$P/cache
export TMPDIR=$P/tmp
mkdir -p $P/jobs $P/tmp
ulimit -n 32768
if [ ! -e /tmp/.X11-unix/X73 ]; then
  setsid nohup nice -n 19 Xvfb :73 -nolisten tcp -maxclients 1024 -screen 0 1024x768x24 > $P/xvfb73.log 2>&1 < /dev/null &
  echo $! > $P/xvfb73.pid
  sleep 3
fi
cd $T
date +%s > $D/t0.txt
echo "$(date '+%F %T') tree $T plans $(md5sum $WARROOM_PLANS $WARROOM_PLANS_NET ${WARROOM_PLANS_V7:-} 2>&1 | cut -c1-8 | tr '\n' ' ')" > $D/run.log
nice -n 19 /scratch/user/venv/bin/python3 -m bot.pro_length_eval play --model $MODEL --src $P/src --npz $P/npz --games $GAMES \
  --parallel $PAR --out $D/res.jsonl --work $D/work "$@" >> $D/run.log 2>&1 < /dev/null
echo "rc=$?" >> $D/run.log
date +%s > $D/t1.txt
