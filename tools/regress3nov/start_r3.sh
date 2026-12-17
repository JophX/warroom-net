#!/bin/bash
# ON a host: our own Xvfb :94 (nice 19) and the regress3nov runner (nice 19). usage: start_r3.sh SLOTS
S=/scratch/user; R=$S/regress3nov; cd $R || exit 1
echo $1 > slots
if [ ! -e /tmp/.X11-unix/X94 ]; then
  setsid nohup nice -n 19 Xvfb :94 -nolisten tcp -maxclients 1024 -screen 0 1024x768x24 > xvfb.log 2>&1 < /dev/null &
  echo $! > xvfb.pid; sleep 2; echo "started Xvfb :94 pid $(cat xvfb.pid)"
fi
rm -f STOP STOP_NOW
export HOME=$S WINEDLLOVERRIDES="ucrtbase=n,b" WINEDEBUG=-all REGRESS3NOV=runner
ulimit -n 32768
P=$(cat runner.pid 2>/dev/null)
if [ -n "$P" ] && [ -d /proc/$P ] && tr '\0' '\n' < /proc/$P/environ 2>/dev/null | grep -q '^REGRESS3NOV=runner'; then
  echo "runner already running: $P (slots now $1)"; exit 0
fi
setsid nohup nice -n 19 $S/venv/bin/python $R/runner.py >> runner.out 2>&1 < /dev/null &
sleep 1; echo "runner started: $(cat runner.pid 2>/dev/null)"
