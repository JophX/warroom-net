r"""Heartbeat of the utilisation monitor, and the independent check that raises MONITOR-DOWN when it stops.  Standard library only.

The monitor rewrites C:\WarRoomBot\util\heartbeat.json every tick.  check() (called by bot/progress.py's loop, or `python tools/util_monitor.py check`
from any scheduler) writes `HH:MM:SS RAISE MONITOR-DOWN ...` to alerts.log once when the file is older than MAX_AGE_S, and `CLEAR` when it is fresh again.
A dead dispatch daemon is the monitor's own DISPATCH-DOWN alarm (it needs the monitor alive: this file is what covers the monitor itself)."""
import json
import os
import time

WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")
UTIL_DIR = os.environ.get("WARROOM_UTIL_DIR", os.path.join(WRB, "util"))
HEARTBEAT = os.path.join(UTIL_DIR, "heartbeat.json")
STATE = os.path.join(UTIL_DIR, "heartbeat_alarm.json")
ALERTS = os.path.join(WRB, "alerts.log")
MAX_AGE_S = 180


def write(rec, path=None):
    path = path or HEARTBEAT
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)


def read(path=None):
    try:
        return json.load(open(path or HEARTBEAT))
    except Exception:
        return {}


def check(now=None, heartbeat=None, state=None, alerts=None, max_age=MAX_AGE_S):
    """One check.  Returns 'RAISE', 'CLEAR' or None (state change only: once per episode)."""
    now = now or time.time()
    heartbeat, state, alerts = heartbeat or HEARTBEAT, state or STATE, alerts or ALERTS
    hb = read(heartbeat)
    age = now - hb["t"] if hb.get("t") else None
    down = age is None or age > max_age
    was = read(state).get("down", False)
    if down == was:
        return None
    stamp = time.strftime("%H:%M:%S", time.localtime(now))
    if down:
        txt = f"{stamp} RAISE MONITOR-DOWN util_monitor heartbeat " + (f"{int(age)} s old (limit {max_age} s)" if age is not None else "missing") + ", restart: python tools/util_monitor.py run\n"
    else:
        txt = f"{stamp} CLEAR MONITOR-DOWN (heartbeat fresh again, pid {hb.get('pid')})\n"
    with open(alerts, "a", encoding="utf-8") as f:
        f.write(txt)
    write({"down": down, "t": now}, state)
    return "RAISE" if down else "CLEAR"
