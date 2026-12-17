"""actpy-1011 (design review 11 Nov, section 8.4 steps 1-3): per-phase actor timers and cheap per-decision trims, all behind flags.

Nothing here runs unless a rl_actor flag asks for it (--act-timers, --act-profile, --act-lean); with no flag the actor is unchanged.
This module touches neither the policy forward nor its precision (the int8 / batched-server worker owns that): the timers only WRAP
callables from outside (instance attributes, restored at the end), and the trims are in the Python around the forward.

Timers (--act-timers): every wrapped call adds its wall seconds (perf_counter) and count into Timers.t / Timers.n; Timers.report() is the
dict that goes into the game's result line ("act_timers") and the one-line summary. Per decision:
    act_total      the online.play act() closure (everything the actor does for one decision, outside the engine)
      obs_batch    imitate.observation_batch (observation -> tensors)
      encode       net.encode            \\
      remember     net.remember           |  the policy forward, as wrapped on the net instance
      type_logits  net.type_logits        |
      heads        net.heads             /
      sample       Policy._sample (multinomial draws; also the unit pointer's)
      decode       Policy._decode (the unit pointer loop)
      tape         Segmenter.row (tape replay with the stub net + bookkeeping)
      opp_act      the league opponent's Policy.act (same process, same CPU)
    observe_wait   TcpEnv.observe (blocked on the engine + reading + parse_slot)
    send           TcpEnv.act (pack + sendall)
    py_other       act_total - the nested ones above: masks, legality loops, hopeless, trig, pickle of the raw obs, snapshots
Per game (marks, seconds since the process started): main entry, torch / bot.online imports, LATEST + cfg, Policy built, engine spawned,
first observation (the Wine start), last observation, game over (engine reaped, result read), result line written."""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict

pc = time.perf_counter


def proc_age() -> float:
    """Seconds since this process started (Linux /proc; -1 elsewhere)."""
    try:
        with open("/proc/self/stat") as f:
            st = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/uptime") as f:
            up = float(f.read().split()[0])
        return up - st / os.sysconf("SC_CLK_TCK")
    except Exception:
        return -1.0


class Timers:
    def __init__(self):
        self.t = defaultdict(float)
        self.n = Counter()
        self.marks = []                 # (label, seconds since the process started)
        self.undo_state = []
        self.undo = []                  # (obj, name, previous attribute or None if it was not an instance attribute)
        self.t_act_end = None           # end of the last act(): the gap to the next one is the engine's turn
        self.gap_s = 0.0
        self.first_obs = self.last_obs = None
        self.cprof = None

    def mark(self, label: str) -> None:
        self.marks.append((label, round(proc_age(), 3)))

    def wrap(self, fn, label: str):
        t, n = self.t, self.n

        def w(*a, **k):
            t0 = pc()
            try:
                return fn(*a, **k)
            finally:
                t[label] += pc() - t0
                n[label] += 1
        w.__wrapped__ = fn
        return w

    def patch(self, obj, name: str, label: str) -> None:
        """obj.name wrapped (an instance or a module or a class); put back by restore()."""
        had = name in getattr(obj, "__dict__", {})
        prev = obj.__dict__[name] if had else None
        self.undo.append((obj, name, had, prev))
        setattr(obj, name, self.wrap(getattr(obj, name), label))

    def restore(self) -> None:
        for obj, name, had, prev in reversed(self.undo):
            try:
                if had:
                    setattr(obj, name, prev)
                else:
                    delattr(obj, name)
            except Exception:
                pass
        self.undo = []
        if self.undo_state:
            from bot import online as O
            for nm in self.undo_state:
                O.NOT_STATE.discard(nm)
            self.undo_state = []

    # ------------------------------------------------------------------ what online.play hooks
    def act_wrapper(self, act):
        """The act() closure, timed, and the gap between two of its calls (the engine's turn + the send)."""
        t = self.t

        def w(obs):
            t0 = pc()
            if self.t_act_end is not None:
                self.gap_s += t0 - self.t_act_end
            try:
                return act(obs)
            finally:
                self.t_act_end = pc()
                t["act_total"] += self.t_act_end - t0
                self.n["act_total"] += 1
        return w

    def policy(self, pol, prefix: str = "") -> None:
        net = pol.net
        for nm in ("encode", "remember", "type_logits", "heads"):
            if hasattr(net, nm):
                self.patch(net, nm, prefix + nm)
        from bot import online as O
        for nm, lb in (("_sample", "sample"), ("_decode", "decode")):
            if hasattr(pol, nm):
                self.patch(pol, nm, prefix + lb)
                if nm not in O.NOT_STATE:          # online.snapshot pickles pol.__dict__: a wrapper must not be part of the state
                    O.NOT_STATE.add(nm)
                    self.undo_state.append(nm)

    def game(self, pol, hook, B, imitate_mod) -> None:
        """Wrap what one game calls per decision (online.play, right after the Policy and its hook exist)."""
        self.policy(pol)
        self.patch(imitate_mod, "observation_batch", "obs_batch")
        if hook is not None:
            self.patch(hook, "row", "tape")
        self.patch(B.TcpEnv, "act", "send")
        obs0 = B.TcpEnv.observe
        mine = self

        def observe(env, *a, **k):
            t0 = pc()
            try:
                return obs0(env, *a, **k)
            finally:
                mine.t["observe_wait"] += pc() - t0
                mine.n["observe_wait"] += 1
                if mine.first_obs is None:
                    mine.first_obs = proc_age()
                mine.last_obs = proc_age()
        self.undo.append((B.TcpEnv, "observe", "observe" in B.TcpEnv.__dict__, obs0))
        B.TcpEnv.observe = observe
        st0 = B.start_trainer

        def start_trainer(*a, **k):
            t0 = pc()
            try:
                return st0(*a, **k)
            finally:
                mine.t["engine_spawn"] += pc() - t0
                mine.mark("engine_spawned")
        self.undo.append((B, "start_trainer", True, st0))
        B.start_trainer = start_trainer

    def report(self) -> dict:
        t, n = self.t, self.n
        nested = ("obs_batch", "encode", "remember", "type_logits", "heads", "sample", "decode", "tape")
        r = {"s": {k: round(v, 3) for k, v in t.items()}, "n": dict(n), "marks": self.marks,
             "gap_s": round(self.gap_s, 3), "first_obs_s": None if self.first_obs is None else round(self.first_obs, 3),
             "last_obs_s": None if self.last_obs is None else round(self.last_obs, 3)}
        # decode is nested in the Policy's draw of the unit pointer, sample inside decode too: counted once, as the outer one
        inner = sum(t.get(k, 0.0) for k in ("obs_batch", "encode", "remember", "type_logits", "heads", "tape", "decode", "sample"))
        # sample() calls made outside decode (type, arg draws) are not inside it; keep this honest: py_other is an upper bound
        r["s"]["py_other_upper"] = round(t.get("act_total", 0.0) - inner + t.get("sample", 0.0) * 0.0, 3)
        return r

    def line(self) -> str:
        r = self.report()
        s, n = r["s"], r["n"]
        d = max(1, n.get("act_total", 1))
        parts = [f"{k} {1000 * v / d:.1f}ms" for k, v in s.items() if k in ("act_total", "obs_batch", "encode", "remember", "type_logits", "heads",
                                                                               "sample", "decode", "tape", "opp_act", "py_other_upper")]
        return f"act_timers per decision ({d}): " + ", ".join(parts) + f"; engine gap {1000 * r['gap_s'] / d:.1f}ms, observe_wait {1000 * s.get('observe_wait', 0) / d:.1f}ms"


# ---------------------------------------------------------------------------------- per-decision trims (flag --act-lean)
def lean_rows(a, hook, pre: bool) -> bool:
    """online.play's act() pickles and zlib-compresses every observation into rows[-1]["obs"] for the old file-based learner. In segment mode
    (a Segmenter hook that does not keep rows, no prescore) nothing reads it: Segmenter.row takes obs itself, rows are only counted and the
    last one's reward is set. True = skip that work (the row holds None). Off unless --act-lean."""
    return bool(getattr(a, "act_lean", False)) and hook is not None and not getattr(hook, "keep_rows", False) and not pre


# ---------------------------------------------------------------------------------- Policy._upgrades_allowed, same answer, ~8x cheaper
# Policy._upgrades_allowed (bot/imitate.py) runs for every decision of both seats and, by the profile of one game (11 Nov, hosta), cost 6.8 of
# 92 s: for each of ~31 upgrades it rebuilt the template column, two np.isin calls (about 90 us each on a handful of ints), the production-queue
# loop and a per-row up_has scan. The rules are per row and per upgrade, so the answer for upgrade i is any(selectable & finished & maker &
# can_take) over rows: the same booleans, with the per-look columns built once, np.isin replaced by a lookup table, and the up_has set turned
# into a dict by building id. The segment tape's replay (Segmenter -> SegRecorder -> Policy._act_rows) calls it as well, so it gets the same gain.
_LUT = {}          # id(rules list) -> (rules list, {key: bool lookup table over template ids}); the list is kept so the id cannot be reused


def _lut(rules, key, vals):
    ent = _LUT.get(id(rules))
    if ent is None or ent[0] is not rules:
        ent = _LUT[id(rules)] = (rules, {})
    d = ent[1]
    t = d.get(key)
    if t is None:
        import numpy as np
        vals = [int(v) for v in vals]
        t = np.zeros(max(vals) + 1 if vals else 1, bool)
        for v in vals:
            if v >= 0:
                t[v] = True
        d[key] = t
    return t


def _in(lut, t):
    import numpy as np
    out = np.zeros(len(t), bool)
    ok = (t >= 0) & (t < len(lut))
    out[ok] = lut[t[ok]]
    return out


def fast_upgrades_allowed(self, obs, b):
    import numpy as np
    import torch
    from bot import obs_spec as S
    money = float(obs.scalars[S.SCALAR.index("money")])
    res = torch.zeros(self.net.n_upg, dtype=torch.bool, device=self.dev)
    n = b["umask"].shape[1]
    um = b["umask"][0].cpu().numpy().astype(bool)
    ent = obs.entities
    built = ent[:n, S.ENTITY.index("built")] >= 1
    base = um & built
    if not base.any():
        return res
    t = ent[:n, S.ENTITY.index("template")].astype(np.int64)
    btn = self.btn
    if btn:
        if getattr(self, "_room", (None,))[0] is not obs:        # Policy._can_take's own per-look cache, kept the same
            self._room = (obs, np.array([btn["queue_max"].get(str(x), 0) for x in t]))
        room_ok = ent[:n, S.ENTITY.index("queue_n")].astype(np.int64) < self._room[1]
        q = obs.queue[obs.queue[:, 0] == 2]
        qpairs = [(int(k), int(row)) for k, row in zip(q[:, 1], q[:, 2])]
        has = {}
        for i_, c_ in self.up_has:
            has.setdefault(i_, set()).add(c_)
        ids = obs.ids
    rules = self.upg_rules
    for i, r in enumerate(rules):
        if not (r["makers"] and r["cost"] <= money and not (r["player"] and obs.upgrades[i])):
            continue
        ok = base & _in(_lut(rules, (i, "m"), r["makers"]), t)
        if btn:
            rb = btn["upgrades"][i]
            if not rb["player"] and rb.get("affects"):
                ok &= _in(_lut(rules, (i, "a"), rb["affects"]), t)
            ok &= room_ok
            same = [i] + list(rb.get("conflicts", ()))
            for k, row in qpairs:
                if k in same and 0 <= row < n:
                    ok[row] = False
            if not rb["player"]:
                sm = set(same)
                for j in np.nonzero(ok)[0]:
                    h = has.get(int(ids[j]))
                    if h and not h.isdisjoint(sm):
                        ok[j] = False
        res[i] = bool(ok.any())
    return res


MISMATCH = {"calls": 0, "bad": 0}


def install_fast(check: bool = False) -> None:
    """--act-lean: Policy._upgrades_allowed = fast_upgrades_allowed (process-wide; an actor process plays one game). check: compute both and count
    differences in MISMATCH (a test mode, WARROOM_ACT_LEAN_CHECK=1: the original's answer is the one returned)."""
    from bot import imitate as IM
    orig = IM.Policy._upgrades_allowed
    if not check:
        IM.Policy._upgrades_allowed = fast_upgrades_allowed
        return

    def both(self, obs, b):
        o = orig(self, obs, b)
        f = fast_upgrades_allowed(self, obs, b)
        MISMATCH["calls"] += 1
        if not bool((o == f).all()):
            MISMATCH["bad"] += 1
        return o
    IM.Policy._upgrades_allowed = both
