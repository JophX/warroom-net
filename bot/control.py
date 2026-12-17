"""<run>/control.json and the guardrails (DESIGN_NOTES, 1 Nov 2026 "B1 re-decision", D4 and D5).  numpy and json only: no torch, no game.

D4. Learner-only settings are switched by a file, not a restart.  At each iteration boundary bot.online.train() reads
<run>/control.json, {"adv_critic": "f" | "l" | "p", "upgo": c_U >= 0}:
  - an unknown key or value is a SystemExit (so is a file that is not a JSON object);
  - a key the file leaves out takes the CLI flag's value (the file may hold one of the two);
  - the file is optional: absent, the CLI flags (--adv-critic, --upgo) apply;
  - rec keeps "adv_critic" and "upgo" as applied (critic_gate's window key), plus rec["control"];
  - K2's selftest runs at the first update after a change (train() sets learner._selftested = False).

D5. Changes need >= 10 iterations between them (rec["control"]["warn"] says so when they do not; the change is still applied, the rule is the
operator's).  The guardrails are computed and logged every iteration (rec["guard"]); a trip reverts the latest change by writing the previous
values back to control.json, and is written to <run>/guard_trips.jsonl:
  (a) the mean kl_to_imitation of the last 3 iterations exceeds 2x the median of the 10 before the change;
  (b) at any level, the training win rate of the last 10 iterations is below that of the 10 before the change (since the restart, if fewer),
      one-sided two-proportion z < -2.33;
  (c) a K2 selftest fails (train() catches bot.gpu_learner.SelfTestFailed after a change, reverts, and carries on with the previous values).
"The last 10 / last 3 iterations" never reach back before the change itself: fewer iterations since the change means fewer iterations in the
window.  The restart (the first boundary of a train() call, rec["control"]["start"]) is the baseline, not a change: nothing to revert to.
A revert is a change too (it gets the selftest), but a guardrail does not revert a revert."""
from __future__ import annotations

import json
import math
import os

import numpy as np

ADV = ("f", "l", "p")
KEYS = ("adv_critic", "upgo")
MIN_GAP = 10          # iterations between changes (D5)
KL_FACTOR, KL_LAST, KL_BASE = 2.0, 3, 10
Z_TRIP, WIN_LAST, WIN_BASE = -2.33, 10, 10


def path(run: str) -> str:
    return os.path.join(run, "control.json")


def validate(obj, where: str = "control.json") -> dict:
    """The file's content -> {key: value} for the keys it holds; SystemExit on anything unknown."""
    if not isinstance(obj, dict):
        raise SystemExit(f"{where}: expected a JSON object {{\"adv_critic\": \"f\"|\"l\"|\"p\", \"upgo\": c_U >= 0}}, got {type(obj).__name__}")
    out = {}
    for k, v in obj.items():
        if k not in KEYS:
            raise SystemExit(f"{where}: unknown key {k!r} (known: {', '.join(KEYS)})")
        if k == "adv_critic":
            if not isinstance(v, str) or v not in ADV:
                raise SystemExit(f"{where}: adv_critic {v!r} is not one of {ADV}")
            out[k] = v
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise SystemExit(f"{where}: upgo {v!r} is not a number >= 0")
            out[k] = float(v)
    return out


def read(run: str):
    """<run>/control.json validated, or None when the file is absent."""
    p = path(run)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError) as e:
        raise SystemExit(f"{p}: cannot be read as JSON ({e})")
    return validate(obj, p)


def write(run: str, d: dict) -> None:
    """Atomic: a reader at an iteration boundary never sees half a file."""
    d = validate(dict(d))
    os.makedirs(run, exist_ok=True)
    tmp = path(run) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    os.replace(tmp, path(run))


def applied_of(a) -> dict:
    return {"adv_critic": str(getattr(a, "adv_critic", "f")), "upgo": float(getattr(a, "upgo", 0) or 0)}


def check_args(applied: dict, priv_on: int, gpu: bool) -> None:
    """The flags' own rules (online.train), for whatever the file says."""
    if (priv_on or applied["adv_critic"] != "f" or applied["upgo"] > 0) and not gpu:
        raise SystemExit("--priv-critic 1, --adv-critic l|p and --upgo (control.json too) are implemented in the GPU learner only (--gpu-learner)")
    if applied["adv_critic"] != "f" and not priv_on:
        raise SystemExit("--adv-critic l|p (control.json too) needs --priv-critic 1 (the advantage critic must exist)")


# ---------------------------------------------------------------- guardrails

def ztest(w1: int, n1: int, w0: int, n0: int):
    """One-sided two-proportion z for p1 < p0 (p1 = w1/n1 the last window, p0 the one before); None when it is undefined."""
    if n1 <= 0 or n0 <= 0:
        return None
    p1, p0, pp = w1 / n1, w0 / n0, (w1 + w0) / (n1 + n0)
    var = pp * (1.0 - pp) * (1.0 / n1 + 1.0 / n0)
    if var <= 0:
        return None
    return (p1 - p0) / math.sqrt(var)


def guard_a(recs: list, chg_iter: int) -> dict:
    """(a): mean kl_to_imitation of the last 3 iterations (none before the change) v 2x the median of the 10 before it."""
    kl = lambda r: r.get("kl_to_imitation")
    cur = recs[-1]["iter"]
    after = [kl(r) for r in recs if r["iter"] >= max(chg_iter, cur - (KL_LAST - 1)) and kl(r) is not None]
    before = [kl(r) for r in recs if r["iter"] < chg_iter and kl(r) is not None][-KL_BASE:]
    out = {"n_last": len(after), "n_base": len(before), "last_mean": float(np.mean(after)) if after else None,
           "base_median": float(np.median(before)) if before else None, "trip": False}
    if after and before and out["base_median"] > 0:
        out["ratio"] = out["last_mean"] / out["base_median"]
        out["trip"] = bool(out["last_mean"] > KL_FACTOR * out["base_median"])
    return out


def _wins(recs: list) -> dict:
    """level -> [won, games] summed over records (win_by_level = {level: [won, lost, no result, games]})."""
    out: dict = {}
    for r in recs:
        for lv, x in (r.get("win_by_level") or {}).items():
            o = out.setdefault(lv, [0, 0])
            o[0] += int(x[0]); o[1] += int(x[3])
    return out


def guard_b(recs: list, chg_iter: int, start_iter: int) -> dict:
    """(b): per level, the win rate (wins / games, a time-out is no win) of the last 10 iterations (none before the change) v the 10 before the
    change (none before the restart); trip when z < -2.33 at any level."""
    cur = recs[-1]["iter"]
    after = [r for r in recs if r["iter"] >= max(chg_iter, cur - (WIN_LAST - 1))]
    before = [r for r in recs if start_iter <= r["iter"] < chg_iter][-WIN_BASE:]
    wa, wb = _wins(after), _wins(before)
    levels, trip = {}, False
    for lv in sorted(set(wa) & set(wb)):
        z = ztest(wa[lv][0], wa[lv][1], wb[lv][0], wb[lv][1])
        t = z is not None and z < Z_TRIP
        levels[lv] = {"last": wa[lv], "before": wb[lv], "z": z, "trip": bool(t)}
        trip = trip or bool(t)
    return {"iters_last": len(after), "iters_before": len(before), "levels": levels, "trip": trip}


def evaluate(recs: list, chg: dict | None, start_iter: int) -> dict:
    """All guardrails on the log so far (recs[-1] is the iteration just finished).  chg = {"iter", "prev", "applied", "revert"} or None."""
    if not recs or chg is None:
        return {"change": None, "a": None, "b": None, "tripped": []}
    a, b = guard_a(recs, chg["iter"]), guard_b(recs, chg["iter"], start_iter)
    tripped = [k for k, g in (("a", a), ("b", b)) if g["trip"]]
    return {"change": {k: chg[k] for k in ("iter", "prev", "applied", "revert")}, "a": a, "b": b, "tripped": tripped}


def load_hist(run: str) -> list:
    """The finished iterations in <run>/log.jsonl, slimmed to what the guardrails and the control state read."""
    out = []
    p = os.path.join(run, "log.jsonl")
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and "iter" in r:
                out.append({"iter": r["iter"], "kl_to_imitation": r.get("kl_to_imitation"), "win_by_level": r.get("win_by_level"),
                            "control": r.get("control"), "guard": {"trip": (r.get("guard") or {}).get("trip")}})
    return out


class Control:
    """The boundary logic of train(): which values apply now, which change is the latest, whether a guardrail wants it reverted."""

    def __init__(self, a, run: str, hist: list):
        self.run = run
        self.flags = applied_of(a)
        self.applied = None                  # set at the first boundary
        self.chg = None                      # the latest change: {"iter", "prev", "applied", "revert"}
        self.revert_pending = False
        self.start_iter = None
        for r in reversed(hist):             # a restart carries the latest change over, if the same values still apply (see boundary())
            c = (r.get("control") or {})
            if c.get("changed"):
                self.chg = {"iter": r["iter"], "prev": c.get("prev"), "applied": c.get("applied"), "revert": bool(c.get("revert"))}
                break
        if hist and (hist[-1].get("guard") or {}).get("trip"):
            self.revert_pending = True

    def boundary(self, it: int, a, priv_on: int, gpu: bool) -> dict:
        """Read the file, set a.adv_critic / a.upgo, return rec["control"].  A SystemExit is raised before anything is trained."""
        f = read(self.run)
        new = dict(self.flags)      # absent file: the flags apply; a key the file leaves out keeps its flag's value
        if f is not None:
            new.update(f)
        check_args(new, priv_on, gpu)
        out = {"source": "file" if f is not None else "flags", "applied": dict(new), "changed": False, "prev": None, "start": self.applied is None,
               "revert": False, "warn": None}
        if self.applied is None:
            self.start_iter = it
            if self.chg is not None and self.chg["applied"] != new:
                self.chg = None
        elif new != self.applied:
            out.update(changed=True, prev=dict(self.applied), revert=self.revert_pending)
            if self.chg is not None and not self.revert_pending and it - self.chg["iter"] < MIN_GAP:
                out["warn"] = f"change {it - self.chg['iter']} iterations after the previous one (D5: >= {MIN_GAP})"
            self.chg_prior = self.chg
            self.chg = {"iter": it, "prev": dict(self.applied), "applied": dict(new), "revert": self.revert_pending}
            self.revert_pending = False
        self.applied = dict(new)
        a.adv_critic, a.upgo = new["adv_critic"], new["upgo"]
        return out

    def revert_selftest(self, it: int, a, why: str) -> dict:
        """(c): the K2 selftest failed on this iteration's first update after a change: put the previous values back, in a.* and in control.json."""
        if self.chg is None or self.chg["iter"] != it or self.chg["revert"] or not self.chg.get("prev"):
            raise SystemExit(why)
        bad, prev = self.chg["applied"], self.chg["prev"]
        write(self.run, prev)
        a.adv_critic, a.upgo = prev["adv_critic"], prev["upgo"]
        self.applied = dict(prev)
        self.chg = getattr(self, "chg_prior", None)      # the change never took effect
        rec = {"rule": "c", "iter": it, "attempted": bad, "reverted_to": prev, "error": why}
        self.log_trip(rec)
        return rec

    def after_iteration(self, hist: list) -> dict:
        """rec["guard"] for the iteration just finished (hist ends with its record); on a trip, write the previous values back to control.json."""
        g = evaluate(hist, self.chg, self.start_iter if self.start_iter is not None else hist[0]["iter"])
        if g["tripped"] and self.chg is not None and not self.chg["revert"] and self.chg.get("prev"):
            prev = self.chg["prev"]
            write(self.run, prev)
            self.revert_pending = True
            g["trip"] = {"rule": "+".join(g["tripped"]), "iter": hist[-1]["iter"], "reverted_to": prev, "undone": self.chg["applied"]}
            self.log_trip(g["trip"])
        return g

    def log_trip(self, rec: dict) -> None:
        print("GUARDRAIL TRIP", json.dumps(rec), flush=True)
        try:
            with open(os.path.join(self.run, "guard_trips.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass
