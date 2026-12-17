#!/bin/bash
# ON a host (read only): what is running and what is free before regress3nov uses it. Prints, per Wine prefix, how many of our processes
# run in it (from WINEPREFIX in their environment), the load, memory, /scratch space, the lean copies with their e1u md5, display :94.
S=/scratch/user
echo "== $(hostname -s) nproc $(nproc) load $(cut -d' ' -f1-3 /proc/loadavg)"
awk '/MemTotal|MemAvailable|Committed_AS|CommitLimit/ {printf "%s %.1fG  ", $1, $2/1048576} END {print ""}' /proc/meminfo
df -h /scratch | tail -1
declare -A N
for p in /proc/[0-9]*; do
  [ -O $p ] || continue
  w=$(tr '\0' '\n' < $p/environ 2>/dev/null | grep -m1 '^WINEPREFIX=' | cut -d= -f2)
  [ -n "$w" ] && N[$w]=$(( ${N[$w]:-0} + 1 ))
done
for w in "${!N[@]}"; do echo "prefix $w: ${N[$w]} processes"; done
for p in $(pgrep -u user wineserver); do echo "wineserver $p prefix $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -m1 '^WINEPREFIX=' | cut -d= -f2)"; done
echo "games (WarRoomTrainer exe processes) by prefix:"
for p in $(pgrep -u user -f 'WarRoomTrainer'); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -m1 '^WINEPREFIX='; done | sort | uniq -c
ps -u user -o pid,ni,etime,args | grep -E "runner|Xvfb|parity|learner|actor" | grep -v grep | cut -c1-150
for l in $S/p18demo/lean $S/v10games/lean; do [ -f $l/WarRoomTrainer_e1u.exe ] && echo "lean $l e1u $(md5sum < $l/WarRoomTrainer_e1u.exe | cut -c1-32)"; done
[ -e /tmp/.X11-unix/X94 ] && echo "display :94 IN USE" || echo "display :94 free"
[ -d $S/regress3nov ] && echo "regress3nov exists: $(ls $S/regress3nov | tr '\n' ' ')"
grep -E "begin" $S/live_prefixes.txt 2>/dev/null | cut -c1-80
