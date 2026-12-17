#!/bin/bash
# ON a host: stop regress3nov only (STOP: running games finish; "now": STOP_NOW, the runner kills its recorded game groups by exact PGID),
# stop our Xvfb :94 by its recorded PID (only if that PID still is our Xvfb :94), report any process left carrying our marker, and remove
# the live_prefixes.txt block once nothing of ours is left. usage: cleanup_r3.sh [now]
S=/scratch/user; R=$S/regress3nov; cd $R || exit 1
[ "$1" = now ] && touch STOP_NOW || touch STOP
for i in $(seq 1 60); do P=$(cat runner.pid 2>/dev/null); [ -n "$P" ] && [ -d /proc/$P ] && sleep 5 || break; done
P=$(cat runner.pid 2>/dev/null); [ -n "$P" ] && [ -d /proc/$P ] && { echo "runner $P still alive: games still running, run again later"; exit 1; } || echo "runner gone"
X=$(cat xvfb.pid 2>/dev/null)
if [ -n "$X" ] && tr '\0' ' ' < /proc/$X/cmdline 2>/dev/null | grep -q "^Xvfb :94"; then kill $X; sleep 1; [ -d /proc/$X ] && kill -9 $X; echo "xvfb $X killed"; else echo "xvfb not ours/gone"; fi
L=0
for p in /proc/[0-9]*; do pid=${p#/proc/}; [ -O $p ] && [ -r $p/environ ] || continue; if tr '\0' '\n' < $p/environ 2>/dev/null | grep -q "^REGRESS3NOV="; then echo "LEFTOVER $pid $(tr '\0' ' ' < $p/cmdline | cut -c1-100)"; L=1; fi; done
echo "leftover=$L"
if [ $L = 0 ]; then
  $S/venv/bin/python - <<'EOF'
p = "/scratch/user/live_prefixes.txt"
s = open(p).read().split("\n")
out, skip = [], False
for ln in s:
    if ln.startswith("# regress3nov begin"):
        skip = True
        continue
    if skip and ln.startswith("# regress3nov end"):
        skip = False
        continue
    if not skip:
        out.append(ln)
open(p + ".tmp", "w").write("\n".join(out))
import os
os.replace(p + ".tmp", p)
print("live_prefixes block removed")
EOF
fi
