#!/bin/bash
# pro_length_prepare.sh [extra takeover_rl prepare args]  -- make the engine's take-over cache (one headless replay each, CRC-checked)
# (several at once: give each its own --only list; log pld/prepare_<pid>.log) for every USA v USA 3-oils seat in /scratch/user/pld/src + npz; once per host, under nice 19. Same env and tree as pro_length_run.sh.
R=/scratch/user/angplay; P=/scratch/user/pld
mkdir -p $P/cache $P/jobs $P/tmp
export HOME=/scratch/user WINEPREFIX=/scratch/user/.wine90 DISPLAY=:73 WINEDLLOVERRIDES="ucrtbase=n,b" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WINEDEBUG=-all
export WARROOM_TRAINER=$R/lean WARROOM_PLANS_NET=$R/models/plans_net.npz PYTHONPATH=$P/tree WARROOM_TRAINER_EXE=WarRoomTrainer_e1x.exe WARROOM_LEGAL=1 WARROOM_BUTTON_STATE=1 PYTHONUNBUFFERED=1
export WARROOM_PLANS=/scratch/user/rl/plans.npz WARROOM_JOBS=$P/jobs WARROOM_INDEX=$P/index.json WARROOM_TAKEOVER_CACHE=$P/cache TMPDIR=$P/tmp
ulimit -n 32768
if [ ! -e /tmp/.X11-unix/X73 ]; then
  setsid nohup nice -n 19 Xvfb :73 -nolisten tcp -maxclients 1024 -screen 0 1024x768x24 > $P/xvfb73.log 2>&1 < /dev/null &
  echo $! > $P/xvfb73.pid
  sleep 3
fi
cd $P/tree
nice -n 19 /scratch/user/venv/bin/python3 -m bot.takeover_rl prepare --src $P/src --npz $P/npz --map-name '!1v1 cxn 3 oils' "$@" > $P/prepare_$$.log 2>&1 < /dev/null
echo "rc=$?" >> $P/prepare_$$.log
