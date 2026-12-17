"""Daily byte budget of the PC <-> host traffic (6 Nov: the home line cuts out after ~40 GB a day, and a 1000-step RL block moved ~6 GB).

Host <-> host traffic is free; only what crosses the PC's Wi-Fi counts. Three jobs, all stdlib:

  LEDGER   <DIR>/<YYYY-MM-DD>.jsonl, one line "t comp up down" per add(): append-only, safe from any number of processes, a new file at
           local midnight (the reset). Components: segments (the learner's stream rx, read from status.json by the meter), publish
           (bot/broadcast.push), side (gate/resim pulls, via add()), wifi (the interface's own counters: the truth, all traffic).
  METER    `python -m bot.netbudget meter`: every 15 s reads the Wi-Fi adapter's cumulative counters (WMI Win32_PerfRawData_Tcpip_
           NetworkInterface: works without admin, unlike Get-NetAdapterStatistics) and the learner's rx_bytes, writes the ledger, the
           one-line summary (NET_LINE, read by bot/progress.py) and THROTTLE.json (below).
  GUARD    THROTTLE.json {level, publish_factor, side_ok, rx_cap_bps, ...}, read (cached 5 s) by the code that moves bytes:
             level 1  the policy publish interval is multiplied (impala publisher: publish_factor)
             level 2  + side pulls wait (side_ok false; callers use wait_side())
             level 3  + the segment stream is paced to rx_cap_bps (bot/stream.py StreamClient: TCP back-pressure, the hosts hold segments)
           The level follows the projection: used so far + (recent rate x hours left to midnight) against the day's budget (default 25 GB
           for the pipeline; --budget-gb). Never raises into a caller: any failure here means "no throttle".
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

DIR = os.environ.get("NETBUDGET_DIR", r"C:\WarRoomBot\netbudget")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
THROTTLE = os.path.join(DIR, "THROTTLE.json")
NET_LINE = os.path.join(DIR, "NET_LINE.txt")
GB = 1e9
ALERT_GB = (30.0, 35.0, 38.0)        # the home line cap is ~40 GB/day: a plain sound at each (6 Nov, "dont throttle us ... just notify me")
MEDIA = r"C:\Windows\Media"
WAVS = {30.0: "Windows Exclamation.wav", 35.0: "Windows Exclamation.wav", 38.0: "Windows Critical Stop.wav"}


def play_sound(wav: str | None = None, times: int = 3, gap: float = 0.6) -> None:
    """A plain sound on the PC speakers, `times` times (winsound: works from pythonw; no toast, no notification, no window). Blocks."""
    try:
        import winsound
        path = os.path.join(MEDIA, wav or "Windows Exclamation.wav")
        for i in range(times):
            try:
                winsound.PlaySound(path, winsound.SND_FILENAME)
            except Exception:
                winsound.Beep(1000, 400)
            if i + 1 < times:
                time.sleep(gap)
    except Exception:
        pass


def alerts_path(day: str | None = None) -> str:
    return os.path.join(DIR, f"alerts-{day or day_of()}.json")


def check_alerts(total_gb: float, day: str, play=None) -> list:
    """Thresholds newly crossed today (each fires once per day, remembered in alerts-<day>.json across meter restarts). Several crossed at
    once (a meter started late in the day): one sound, the highest. Returns the thresholds marked fired."""
    path = alerts_path(day)
    try:
        with open(path, encoding="utf-8") as f:
            fired = [float(x) for x in json.load(f)]
    except (OSError, ValueError):
        fired = []
    new = [t for t in ALERT_GB if total_gb >= t and t not in fired]
    if new:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(sorted(fired + new), f)
        threading.Thread(target=(play or play_sound), args=(WAVS[max(new)],), daemon=True).start()
    return new
PIPE = ("segments", "publish", "side")       # the components that count against the pipeline's budget
_lock = threading.Lock()


def day_of(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t or time.time()))


def ledger_path(day: str | None = None) -> str:
    return os.path.join(DIR, f"{day or day_of()}.jsonl")


def add(comp: str, up: int = 0, down: int = 0) -> None:
    """Count bytes sent (up) / received (down) by the PC for a component. Never raises."""
    if not (up or down):
        return
    try:
        os.makedirs(DIR, exist_ok=True)
        with _lock, open(ledger_path(), "a", encoding="ascii") as f:
            f.write(f"{time.time():.1f} {comp} {int(up)} {int(down)}\n")
    except Exception:
        pass


def totals(day: str | None = None, since: float = 0.0) -> dict:
    """{comp: [up, down]} for the day (lines newer than `since`)."""
    out: dict = {}
    try:
        with open(ledger_path(day), encoding="ascii") as f:
            for ln in f:
                p = ln.split()
                if len(p) == 4 and float(p[0]) >= since:
                    o = out.setdefault(p[1], [0, 0])
                    o[0] += int(p[2])
                    o[1] += int(p[3])
    except (OSError, ValueError):
        pass
    return out


def pipeline_bytes(tot: dict) -> int:
    return sum(tot.get(c, [0, 0])[0] + tot.get(c, [0, 0])[1] for c in PIPE)


# ================================================================================================================ the guard (readers)
_cache = {"t": 0.0, "v": {}}


def state() -> dict:
    """THROTTLE.json (cached 5 s); {} when absent or stale (> 10 min: the meter is not running -> no throttle)."""
    now = time.time()
    if now - _cache["t"] > 5:
        _cache["t"] = now
        try:
            with open(THROTTLE, encoding="utf-8") as f:
                v = json.load(f)
            _cache["v"] = v if now - float(v.get("t", 0)) < 600 else {}
        except (OSError, ValueError):
            _cache["v"] = {}
    return _cache["v"]


def publish_factor() -> float:
    try:
        return max(1.0, float(state().get("publish_factor", 1.0)))
    except (TypeError, ValueError):
        return 1.0


def side_ok() -> bool:
    return bool(state().get("side_ok", True))


def wait_side(max_s: float = 3600.0) -> float:
    """Block (up to max_s) while side pulls are throttled; the seconds waited. For gate/resim pulls: call before each big pull."""
    t0 = time.time()
    while not side_ok() and time.time() - t0 < max_s:
        time.sleep(15)
    return time.time() - t0


_rx = {"t": 0.0}
_rx_lock = threading.Lock()


def pace_rx(n: int) -> None:
    """Called by the stream clients after each frame of n bytes: sleeps so the process-wide rate stays under rx_cap_bps (level 3)."""
    try:
        cap = float(state().get("rx_cap_bps") or 0)
    except (TypeError, ValueError):
        cap = 0.0
    if cap <= 0:
        _rx["t"] = 0.0
        return
    with _rx_lock:
        start = max(time.time(), _rx["t"])
        _rx["t"] = start + n / cap
    d = start - time.time()
    if d > 0:
        time.sleep(min(d, 120.0))


# ===================================================================================================================== the meter
def wifi_counters():
    """(rx, tx) cumulative bytes of the active adapter(s), or None. Counters are the interface's own: everything the PC sends."""
    cmd = ("Get-CimInstance Win32_PerfRawData_Tcpip_NetworkInterface | Where-Object { $_.Name -notmatch 'Teredo|isatap|Loopback' } | "
           "ForEach-Object { \"$($_.BytesReceivedPersec) $($_.BytesSentPersec)\" }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True, timeout=30,
                           creationflags=NO_WINDOW)
        rx = tx = 0
        for ln in r.stdout.split("\n"):
            p = ln.split()
            if len(p) == 2:
                rx += int(p[0])
                tx += int(p[1])
        return rx, tx
    except Exception:
        return None


def decide(used: float, rate_h: float, left_h: float, budget: float, level: int, since_change: float, pub_rate_h: float = 0.0) -> tuple:
    """(new level, rx_cap bytes/s or None). used/rate_h/budget in bytes (rate per hour). Escalate one level per 2 min while the projection
    is over budget, relax one level after 10 min under 60% of the allowed rate. Over budget outright: level 3 with a trickle."""
    left_h = max(left_h, 0.05)
    allowed = max(0.0, budget - used) / left_h                     # bytes/hour the rest of the day may use
    over = used >= budget or rate_h > allowed
    if over and level < 3 and since_change >= 120:
        level += 1
    elif not over and rate_h < 0.6 * allowed and level > 0 and since_change >= 600:
        level -= 1
    cap = None
    if level >= 3:
        cap = max(0.1 * 2 ** 20, (allowed - pub_rate_h) / 3600.0)  # the segments' share of the allowed rate (floor 0.1 MB/s: never a full stop)
    return level, cap


def meter(a) -> int:
    os.makedirs(DIR, exist_ok=True)
    budget = a.budget_gb * GB
    lvl, t_change, prev_w, prev_rx, hist = 0, 0.0, None, None, []
    day = day_of()
    if a.seed_gb:
        if "seed" in totals():       # a restart must not seed the day twice (6 Nov: two restarts had put 50 + 51 GB in the ledger)
            print(time.strftime("%H:%M:%S"), "seed already in today's ledger: not added again", flush=True)
        else:
            add("seed", down=int(a.seed_gb * GB))
    alerted = []
    print(time.strftime("%H:%M:%S"), f"meter start: budget {a.budget_gb} GB/day, status {a.status}", flush=True)
    while True:
        try:
            now = time.time()
            if day_of(now) != day:                              # midnight: a new ledger, level back to 0
                day, lvl, hist, t_change = day_of(now), 0, [], now
            w = wifi_counters()
            if w and prev_w and w[0] >= prev_w[0] and w[1] >= prev_w[1]:
                add("wifi", up=w[1] - prev_w[1], down=w[0] - prev_w[0])
            if w:
                prev_w = w
            try:
                with open(a.status, encoding="utf-8") as f:
                    rx = int(json.load(f)["rx_bytes"])
                if prev_rx is not None:
                    add("segments", down=(rx - prev_rx) if rx >= prev_rx else rx)       # a new learner process starts its counter at 0
                prev_rx = rx
            except (OSError, ValueError, KeyError):
                prev_rx = None
            tot = totals()
            # until every uploader reports (a learner started before this code ignores the ledger), the interface's own upload counts as
            # publish: what the PC sends is the policy to the hosts, other uploads are small
            used = (tot.get("segments", [0, 0])[1] + max(tot.get("publish", [0, 0])[0], tot.get("wifi", [0, 0])[0]) + sum(tot.get("side", [0, 0]))
                    + tot.get("seed", [0, 0])[1])
            hist.append((now, used))
            hist = [h for h in hist if now - h[0] <= 1200]
            rate_h = (hist[-1][1] - hist[0][1]) / max(60.0, hist[-1][0] - hist[0][0]) * 3600
            t20 = totals(since=now - 1200)
            pub_h = max(t20.get("publish", [0, 0])[0], t20.get("wifi", [0, 0])[0]) / 1200 * 3600
            lt = time.localtime(now)
            left_h = (86400 - (lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)) / 3600
            new, cap = decide(used, rate_h, left_h, budget, lvl, now - t_change, pub_h)
            if getattr(a, "observe_only", False):                # never throttle: the level stays 0, the operator decides
                new, cap = 0, None
            if new != lvl:
                print(time.strftime("%H:%M:%S"), f"WARNING net budget: level {lvl} -> {new}: used {used / GB:.1f}/{a.budget_gb} GB, rate "
                      f"{rate_h / GB:.2f} GB/h, left {left_h:.1f} h", flush=True)
                lvl, t_change = new, now
            wtot = tot.get("wifi", [0, 0])
            line_gb = (wtot[0] + wtot[1] + tot.get("seed", [0, 0])[1]) / GB        # the whole Wi-Fi line, every process, + what flowed before the meter
            for t in check_alerts(line_gb, day):
                alerted.append((t, time.strftime("%H:%M")))
                print(time.strftime("%H:%M:%S"), f"ALERT line total {line_gb:.1f} GB crossed {t:g} GB of the ~40 GB/day cap (sound played)", flush=True)
            st = {"t": now, "day": day, "level": lvl, "publish_factor": (1.0, 3.0, 3.0, 6.0)[lvl], "side_ok": lvl < 2,
                  "rx_cap_bps": cap if lvl >= 3 else None, "used_gb": round(used / GB, 2), "budget_gb": a.budget_gb,
                  "rate_gb_h": round(rate_h / GB, 2), "wifi_up_gb": round(wtot[0] / GB, 2), "wifi_down_gb": round(wtot[1] / GB, 2),
                  "by_comp_gb": {c: round((v[0] + v[1]) / GB, 2) for c, v in tot.items()}, "line_total_gb": round(line_gb, 2),
                  "observe_only": bool(getattr(a, "observe_only", False))}
            tmp = THROTTLE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f)
            os.replace(tmp, THROTTLE)
            seg, pub = tot.get("segments", [0, 0])[1] / GB, max(tot.get("publish", [0, 0])[0], tot.get("wifi", [0, 0])[0]) / GB
            try:
                with open(alerts_path(day), encoding="utf-8") as f:
                    fired_t = [float(x) for x in json.load(f)]
            except (OSError, ValueError):
                fired_t = []
            line = (f"NET today LINE {line_gb:.1f} GB of ~40 (all processes; alert sounds at 30/35/38"
                    + (f", played {','.join(f'{t:g}' for t in fired_t)}" if fired_t else "") + f"), pipeline: segments {seg:.1f} down, publish {pub:.1f} up, "
                    f"{rate_h / GB:.1f} GB/h"
                    + ("" if lvl == 0 else f", THROTTLE {lvl}: " + ("publish x3" if lvl == 1 else "publish x3, side pulls held" if lvl == 2
                                                                     else f"segments capped {st['rx_cap_bps'] / 2 ** 20:.2f} MB/s")))
            with open(NET_LINE + ".tmp", "w", encoding="utf-8") as f:
                f.write(line)
            os.replace(NET_LINE + ".tmp", NET_LINE)
        except Exception as e:                                  # the meter never dies on a bad sample
            print(time.strftime("%H:%M:%S"), f"meter error {e!r}", flush=True)
        if a.once:
            return 0
        time.sleep(a.every)


def net_line() -> str | None:
    """The progress line (fresh within 2 min), or None."""
    try:
        if time.time() - os.path.getmtime(NET_LINE) < 120:
            with open(NET_LINE, encoding="utf-8") as f:
                return f.read().strip()
    except OSError:
        pass
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("meter")
    m.add_argument("--budget-gb", type=float, default=25.0)
    m.add_argument("--status", default=r"C:\WarRoomBot\rl\rlnp0\status.json")
    m.add_argument("--every", type=float, default=15.0)
    m.add_argument("--seed-gb", type=float, default=0.0, help="bytes already used today before the meter started (counts as segments)")
    m.add_argument("--once", action="store_true")
    m.add_argument("--observe-only", action="store_true", help="never throttle (THROTTLE.json stays level 0); only measure and sound the line alerts")
    sub.add_parser("test-sound", help="play the alert sound once (3 beeps of the 30/35 GB wav)")
    sub.add_parser("show")
    a = ap.parse_args(argv)
    if a.cmd == "meter":
        return meter(a)
    if a.cmd == "test-sound":
        play_sound(WAVS[30.0])
        return 0
    print(json.dumps({"state": state(), "totals_gb": {c: [round(x / GB, 3) for x in v] for c, v in totals().items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
