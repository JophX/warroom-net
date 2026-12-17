#!/bin/bash
# ON a host, driven by bot/rl_actors.py (a bot/dispatch.py task): ONE game of system 3's actors (docs/RL_PIPELINE.md), its decisions
# leaving as segments into this host's spool while it is played.
#   actor_task.sh RROOT TREE SPOOL G LEVEL T AD [extra rl_actor flags...]
# The game's environment is task_gate.sh game's (same trainer, exe, legality and button flags), with the run's own Wine prefix and X
# server (:76), so a gate on the same host keeps its own Wine server (<= 88 games each). nice 19, /scratch only, HOME=/scratch/user.
# The exe: WARROOM_PLAY_EXE as the gates read it (task_gate.sh; aggro6 = the a6 protocol's), default e1x.
RROOT=$1; TREE=$2; SPOOL=$3; GM=$4; LEVEL=$5; TT=$6; AD=$7; shift 7
export HOME=/scratch/user WINEDLLOVERRIDES="ucrtbase=n,b" WINEDEBUG=-all OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
# (7 Nov) TWO LANES on hosta: every game on a host shares ONE single-threaded wineserver and ONE Xvfb, both at nice 19 (no priority raise
# allowed); at 85-88 games the wineserver got 55% of a core and the learner's data fell 7.5 -> 4.6 seg/s. Lane 1 = its own prefix, X
# server and trainer dir. Other hosts: lane 0 always. The lane is the one with fewer live games on this host (marker files, one per
# running task, stale ones dropped by kill -0), a tie by GM % 2: GM is the job-wide game counter, it is spread over all hosts and a
# replacement game takes the number of whichever finished, so GM % 2 alone random-walks away from balance; the live count self-corrects.
# WARROOM_LANE=0|1 forces a lane (the canary); WARROOM_HOSTNAME fakes the host and WARROOM_LANE_DRYRUN=1 prints the env and exits (tests).
HN=${WARROOM_HOSTNAME:-$(hostname -s)}
LD=${WARROOM_LANE_DIR:-/scratch/user/rl/lanes}
LANE=${WARROOM_LANE:-}
if [ -z "$LANE" ]; then
  LANE=0
  if [ "$HN" = hosta ]; then
    mkdir -p "$LD"; n0=0; n1=0
    for f in "$LD"/lane*.*; do
      [ -e "$f" ] || continue; b=${f##*/}; P=${b#lane?.}
      if kill -0 "$P" 2>/dev/null; then case $b in lane0.*) n0=$((n0+1));; *) n1=$((n1+1));; esac; else rm -f "$f"; fi
    done
    if [ $n1 -lt $n0 ]; then LANE=1; elif [ $n1 -gt $n0 ]; then LANE=0; else LANE=$((GM % 2)); fi
  fi
fi
if [ "$LANE" = 1 ]; then
  export WINEPREFIX=/scratch/user/.wine_rl2 DISPLAY=:77; LEAN=/scratch/user/rl/lean2; XN=X77
else
  export WINEPREFIX=/scratch/user/.wine_rl DISPLAY=:76; LEAN=/scratch/user/rl/lean; XN=X76
fi
# (5 Nov) the RL actors' OWN trainer dir (bot.rl_actors prep copies angplay/lean without its replays): hidden runs record to
# UserData/Replays/<last>_wr<Wine pid>.rep, a Wine pid is unique per wineserver only, and with one shared dir a gate game
# (.wine_gate) and an actor game (.wine_rl) of the same pid wrote one file (12 zeroed headers, 36 other games' replays of 10,795)
export WARROOM_TRAINER=$LEAN WARROOM_TRAINER_EXE=${WARROOM_PLAY_EXE:-WarRoomTrainer_e1x.exe} WARROOM_LEGAL=1 WARROOM_BUTTON_STATE=1
export WARROOM_PLANS=$RROOT/plans/plans.npz WARROOM_PLANS_NET=$RROOT/plans/plans_net.npz WARROOM_PLANS_V7=$RROOT/plans/plans_v7.npz
export WARROOM_JOBS=$RROOT/jobs PYTHONPATH=$TREE
if [ -n "$WARROOM_LANE_DRYRUN" ]; then echo "LANE=$LANE WINEPREFIX=$WINEPREFIX DISPLAY=$DISPLAY WARROOM_TRAINER=$WARROOM_TRAINER"; exit 0; fi
PY=/scratch/user/venv/bin/python3
ulimit -n 32768
mkdir -p $RROOT/jobs $AD/merge "$SPOOL/in"
[ -d $WINEPREFIX ] || { echo "no $WINEPREFIX on $(hostname -s): run bot.rl_actors prep"; exit 1; }
[ -d $WARROOM_TRAINER/UserData/Replays ] || { echo "no $WARROOM_TRAINER on $(hostname -s): run bot.rl_actors prep"; exit 1; }
[ -e /tmp/.X11-unix/$XN ] || { echo "no X server $DISPLAY on $(hostname -s): run bot.rl_actors prep"; exit 1; }
if [ "$HN" = hosta ]; then mkdir -p "$LD"; touch "$LD/lane$LANE.$$"; trap 'rm -f "$LD/lane$LANE.$$"' EXIT; fi
cd $TREE || exit 1
nice -n 19 $PY -m bot.rl_actor --run $RROOT --spool "$SPOOL" --g $GM --level "$LEVEL" --T $TT --out $AD/merge/actors.jsonl \
  --host $(hostname -s) --work $AD/work "$@" < /dev/null
RC=$?
rm -rf $AD/work
exit $RC
