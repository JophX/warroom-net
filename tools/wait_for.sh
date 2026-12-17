#!/usr/bin/env bash
# wait_for.sh --timeout SECS --every SECS -- <test command>     ends 0 when the command succeeds
# wait_for.sh --timeout SECS --every SECS --pid-alive PID       ends 0 when the process PID has exited
# The timeout is mandatory: on timeout prints TIMEOUT and exits 2.  Never runs forever.
T=""; E=5; PID=""
while [ $# -gt 0 ]; do
  case "$1" in
    --timeout) T="$2"; shift 2;;
    --every) E="$2"; shift 2;;
    --pid-alive) PID="$2"; shift 2;;
    --) shift; break;;
    *) echo "usage: wait_for.sh --timeout SECS [--every SECS] [--pid-alive PID | -- cmd...]" >&2; exit 64;;
  esac
done
[ -n "$T" ] || { echo "wait_for: --timeout is mandatory" >&2; exit 64; }
[ -n "$PID" ] || [ $# -gt 0 ] || { echo "wait_for: need --pid-alive PID or -- <command>" >&2; exit 64; }
end=$(( $(date +%s) + T ))
while :; do
  if [ -n "$PID" ]; then
    kill -0 "$PID" 2>/dev/null || { echo "EXITED $PID"; exit 0; }
  else
    ( "$@" ) >/dev/null 2>&1 && { echo "OK"; exit 0; }
  fi
  [ "$(date +%s)" -ge "$end" ] && { echo "TIMEOUT"; exit 2; }
  sleep "$E"
done
