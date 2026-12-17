"""Progress-based slot controller (item 6, 5 Nov).  The completion-throughput controller in bot/dispatch.py sees nothing while 20-30 min games run
(no completions in a 2 min window), so it cannot tell a slow host from a busy one.  This one measures PROGRESS: game-seconds simulated per wall second
(summed over the host's running games, read from their *.session.json.samples.jsonl by the Dispatcher's progress probe), which moves every window.

  * rate(n) = progress per wall second with n slots busy; a host at capacity K has rate ~ min(n, K) (games run at real-time speed or slower).
  * ramp: while each added slot still delivers (rate >= 90% of slots x per-slot progress at the last smaller count) the slots grow x GROW per window;
    the first window that falls short settles on rate/per-slot, which is the host's last-known-good capacity (persisted, so the next start begins there).
  * back off only on a MEASURED slowdown (rate < BACKOFF_FRAC of the recent peak at no more slots: another user took cores) or memory pressure
    (MemAvailable share < MEM_LOW), never on loadavg or on a window without completions.  Backing off holds, then probes up again (PROBE_EVERY).
Pure and offline-testable: tick() takes the cumulative progress, the clock and the counts; the Dispatcher only supplies them (flag progress_ctl)."""
import json
import os

GROW = 2.0
LINEAR = 0.9           # a window whose progress is under this share of (slots x unsaturated per-slot progress) shows the host is full
BACKOFF_FRAC = 0.6
MEM_LOW = 0.08
PROBE_EVERY = 10          # windows at capacity before one probe up
HOLD = 3                  # windows to wait after a back-off / revert
KEEP = 0.97
OVERSUB = 1.6            # runnable threads of ours per core above which a FULL host (no free cores) is oversubscribed: more slots only slow every game (no more games/s)
CPU_RESERVE = 1.0         # cores left to the host's own users / ssh when the probe is not subtracting one itself


class ProgressSlots:
    def __init__(self, path=None):
        self.path = path
        self.st = {}
        try:
            with open(path, encoding="utf-8") as f:
                self.good = {k: int(v) for k, v in json.load(f).items()}
        except (OSError, ValueError, TypeError):
            self.good = {}

    def initial(self, key, default, lo, hi):
        """The slot count a host starts with: its persisted last-known-good capacity, else `default`."""
        return max(lo, min(hi, self.good.get(self._k(key), default)))

    @staticmethod
    def _k(key):
        return "/".join(key) if isinstance(key, tuple) else str(key)

    def _persist(self, key, n):
        self.good[self._k(key)] = int(n)
        if self.path:
            try:
                tmp = self.path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(self.good, f)
                os.replace(tmp, self.path)
            except OSError:
                pass

    def tick(self, key, now, cum, active, wanted, cur, lo, hi, mem_free=1.0, cap=None):
        """-> (new slot count, reason or '').  cum: cumulative progress of the host (monotone); active: attempts running; wanted: work is waiting.
        cap: the host's measured CPU capacity (tools/host_capacity.py: nproc, ours, other_normal, free_for_us, in cores; idle-class load of others is
        free).  With it the slots are steered by cores, not by guessing from throughput: grow straight to the free cores (cores per slot = ours /
        active), shrink to what the cores left by normal-priority others allow, two windows running (6 Nov: completion counts of 25-minute games
        arrive in synchronised batches, so a rate ratio swung 5x between windows and the old controller cut hosta 32 -> 8 at 7% busy)."""
        s = self.st.setdefault(key, {"t": None, "cum": None, "by_n": {}, "hold": 0, "settle": 1, "up": True, "calm": 0, "peak": []})
        if s["t"] is None or now <= s["t"]:
            s["t"], s["cum"] = now, cum
            return cur, ""
        rate = max(0.0, (cum - s["cum"]) / (now - s["t"]))
        s["t"], s["cum"] = now, cum
        if mem_free < MEM_LOW:
            new = max(lo, int(cur * 0.9))
            s["hold"], s["settle"], s["by_n"] = HOLD, 1, {}
            return new, ("mem" if new != cur else "")
        if not wanted or active < max(1, cur - 1):      # not saturated: no information about capacity
            s["settle"] = 1
            return cur, ""
        if cap and cap.get("nproc") and active >= max(1, cur - 1):    # (6 Nov) cores need no warm-up window: a probe is a measurement; one window after each change only
            if s.get("cwait"):
                s["cwait"] = 0
                return cur, ""
            nxt = self._by_cores(key, s, cap, cur, active, lo, hi)
            if nxt is not None:
                if nxt[0] != cur:
                    s["cwait"] = 1
                return nxt
        if s["settle"] > 0:                              # the games just started or stopped: this window is a ramp, not a measurement
            s["settle"] -= 1
            return cur, ""
        by_n = s["by_n"]
        by_n[cur] = rate
        s["peak"] = (s["peak"] + [(rate, cur)])[-8:]
        peers = [r for r, c in s["peak"][:-1] if c <= cur]
        if len(s["peak"]) >= 2 and peers and max(peers) > 0 and rate < BACKOFF_FRAC * max(peers):
            new = max(lo, min(cur - 1, int(cur * rate / max(peers))))
            s.update(hold=HOLD, settle=1, up=False, calm=0, by_n={}, peak=[])
            self._persist(key, new)
            return new, "backoff"
        if s["hold"] > 0:
            s["hold"] -= 1
            return cur, ""
        if s["up"]:
            smaller = [n for n in by_n if n < cur]
            if smaller:
                n0 = max(smaller)
                per_slot = by_n[n0] / n0                            # progress per slot while the host was not full
                if per_slot > 0 and rate < LINEAR * per_slot * cur:    # the extra slots did not each deliver: the host is full
                    n = max(n0, min(cur, int(round(rate / per_slot))))   # slots the measured progress is worth at the unsaturated speed
                    s.update(up=False, hold=HOLD, settle=1, calm=0, by_n={})
                    self._persist(key, n)
                    return max(lo, n), "capacity"
            new = min(hi, max(cur + 1, int(cur * GROW)))
            if new == cur:
                s["up"] = False
                self._persist(key, cur)
                return cur, ""
            s["settle"] = 1
            return new, "ramp"
        s["calm"] += 1
        if s["calm"] >= PROBE_EVERY and cur < hi:        # probe up: the other user may have left
            s.update(up=True, calm=0, by_n={cur: rate}, settle=1)
            return min(hi, cur + max(1, cur // 8)), "probe"
        return cur, ""

    def _by_cores(self, key, s, cap, cur, active, lo, hi):
        """Core-guided step: always a (slots, reason).  per = cores one of our slots uses (measured, 0.5..2)."""
        per = min(2.0, max(0.5, float(cap.get("ours") or 0.0) / max(1, int(cap.get("n_active") or active)))) if cap.get("ours") else 1.0
        free = float(cap.get("free_for_us") or 0.0)
        other = float(cap.get("other_normal") or 0.0)
        fit = int((float(cap["nproc"]) - other - CPU_RESERVE) / per)     # slots the host can hold with its normal-priority users present
        if fit < cur - 1:                                    # others hold more than before: two windows in a row before we give cores back
            s["over"] = s.get("over", 0) + 1
            if s["over"] >= 2:
                s["over"] = 0
                new = max(lo, fit)
                s.update(hold=HOLD, settle=1, up=False, by_n={}, peak=[])
                self._persist(key, new)
                return new, "cores"
            return cur, ""
        s["over"] = 0
        rq = float(cap.get("ours_runnable") or 0.0)
        if rq > OVERSUB * float(cap["nproc"]) and cur > lo:     # (6 Nov) hostb: 31 slots, 29.5 of 32 cores, ~60 runnable threads, games 765 s vs 144 s on hostc
            s["ovs"] = s.get("ovs", 0) + 1                                      # (measured per = cores/slots cannot see demand above the cores)
            if s["ovs"] >= 2:
                s["ovs"] = 0
                new = max(lo, min(cur - 1, int(cur * 1.2 * float(cap["nproc"]) / rq)))
                s.update(hold=HOLD, settle=1, up=False, by_n={}, peak=[])
                self._persist(key, new)
                return new, "oversub"
            return cur, ""
        s["ovs"] = 0
        room = int(free / per)
        if room >= 1 and cur < hi and not (rq > float(cap["nproc"])):                           # free cores and work waiting: take them, at most doubling per window
            new = min(hi, cur + min(room, max(1, cur)))
            s.update(settle=1, up=True, hold=0, by_n={})
            self._persist(key, new)
            return new, "cores_up"
        return cur, ""                                       # the host is full by its cores: hold (no rate-based guess on top)


# ---- placement (6 Nov: "hosta filled first, then hostb, then hostc and hostd") ----
def placement_score(cap, speed=1.0, free_slots=0):
    """How good a host is for the NEXT game: the cores it has free (nproc - ours - normal-priority others; idle-class load counts as free, so
    host_capacity.free_for_us + its reserve) x its measured relative game speed.  A small share of nproc breaks ties between full hosts (the
    bigger and faster one first).  No capacity probe yet: the free slots stand in for the free cores."""
    if cap and cap.get("nproc"):
        free = float(cap.get("free_for_us") or 0.0) + 1.0
        return (free + 0.02 * float(cap["nproc"])) * speed
    return float(free_slots) * speed


def should_defer(host, scores, free_slots, pending):
    """True when this host's slot should leave the next pending game to a better host: some host scores higher AND the free slots on the hosts
    that score higher can take every pending game.  scores/free_slots: host -> number; pending: games this host could take now."""
    mine = scores.get(host, 0.0)
    better = [h for h, s in scores.items() if h != host and (s > mine or (s == mine and h < host))]
    room = sum(free_slots.get(h, 0) for h in better)
    return room >= 1 and pending <= room
