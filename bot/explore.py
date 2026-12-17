"""(11 Nov 2026, explore-1011) Exploration actors: the design review of 11 Nov, section 4.4 (the review notes, approved by the
user). A share of the actor games samples the high-level choices (the order type and the template heads) at a higher temperature than
the target policy's 0.8, so options the RL policy has narrowed away (a second scout, selling the CC, Avengers, Patriots, a different
opening) are tried and the outcome can reward them. Different actors with different exploration rates: Ape-X (Horgan et al. 2018).

V-trace (Espeholt et al. 2018) stays correct because the two log-probabilities are kept apart:
  * mu, the behaviour ("played" on the tape): online.Scored adds log_softmax(logits / T_x)[a] for every draw it makes at T_x, the
    temperature the draw was actually made at (Scored._sample with temp=T_x samples AND scores at T_x);
  * pi, the target: the learner re-scores each draw at the temperature the tape records (gpu_learner._score: logits / temp). The tape is
    recorded by a separate SegRecorder replaying the same Python at the Policy's own temperature (0.8, never changed here), so every
    recorded draw says 0.8 and the learner evaluates the target policy, as V-trace wants (the review's question to the architect).
  rho = pi / mu then carries the exploration: < 1 on the rare options mu over-samples, clipped at rho_bar on the favourites.
  (Running a whole actor at --temperature 1.2 would NOT do this: the tape and mu would both say 1.2 and the learner would treat the
  1.2-tempered policy as its target.)

How a draw is recognised: imitate.Policy._act_rows makes each head's draw at one line ("typ = self._sample(...)" for the order type,
"tmpl = self._sample(tl_...)" for the template). sites() finds those lines in the source of the code object the game actually runs, and
the explore class's _sample looks at its caller's (code, line): only a draw from a selected site, made at the Policy's default
temperature (temp=None), is taken at T_x. Every other draw (delay at delay_temp, arguments, targets, cells, the unit pointer) is as
before. install() raises if a selected head's site is not found exactly once, so a refactor of _act_rows can never turn exploration
silently off while the games still say they explored.

The explore class is a subclass made per game and put on the live Policy (pol.__class__): nothing goes into pol.__dict__, so
online.snapshot / restore (the tape recorder's start state, pickled from __dict__) see exactly what they saw before.

Off (the default, p 0): rl_actor never imports anything from here that changes a game; the segments, records and rows are byte for
byte the ones before. Tags (only when a game explores): every segment header "explore" (header(), the OppHeader way: the body and the
tape code md5 are untouched), the game's record line, league/results_<host>.jsonl (bot/league.record), league/trig_ and behav_ rows.
"""
from __future__ import annotations

import re
import sys
from collections import Counter

import numpy as np

HEADS = ("type", "tmpl", "upg", "arg")           # the draws that can be explored (the review: type and template)
DEFAULT_HEADS = ("type", "tmpl")
RECOMMENDED_P = 0.15                              # the review: 2 or 3 of 16 actor slots
RECOMMENDED_TEMPS = (1.0, 1.15, 1.3)              # the review: 1.0 to 1.3 instead of 0.8; one per explore game (Ape-X's spread)
SEED_TAG = 1011                                   # this draw's own stream of the game number (plan-off 91, take-over 62, league 77)

# one regex per head, over the stripped source line of the draw in Policy._act_rows
SITE_RE = {"type": re.compile(r"^typ = self\._sample\("),
           "tmpl": re.compile(r"^tmpl = self\._sample\(tl_"),
           "upg": re.compile(r"^tmpl = self\._sample\(ctx_out\[\"upg\"\]"),
           "arg": re.compile(r"^arg = self\._sample\(")}


def parse_temps(s) -> tuple:
    t = tuple(float(x) for x in str(s).split(",") if x.strip())
    if not t or any(not (0.05 <= x <= 5.0) for x in t):
        raise ValueError(f"explore temperatures {s!r}: one or more numbers in [0.05, 5]")
    return t


def parse_heads(s) -> tuple:
    h = tuple(x.strip() for x in str(s).split(",") if x.strip())
    bad = [x for x in h if x not in HEADS]
    if not h or bad:
        raise ValueError(f"explore heads {s!r}: a comma list of {HEADS}")
    return h


def choose(g: int, p: float, temps) -> float | None:
    """Game g's exploration temperature, or None (most games): its own seeded stream of g, so a game number always gets the same answer
    and the share is p over many games."""
    if not p or p <= 0:
        return None
    rng = np.random.default_rng([int(g), SEED_TAG])
    if rng.random() >= float(p):
        return None
    temps = tuple(temps)
    return float(temps[int(rng.integers(len(temps)))])


def sites(fn=None) -> dict:
    """{(code object, absolute line): head} for the draws of fn (default imitate.Policy._act_rows) that SITE_RE recognises."""
    import inspect
    if fn is None:
        from bot.imitate import Policy
        fn = Policy._act_rows
    lines, start = inspect.getsourcelines(fn)
    out = {}
    for i, ln in enumerate(lines):
        s = ln.strip()
        for h, rx in SITE_RE.items():
            if rx.match(s):
                out[(fn.__code__, start + i)] = h
    return out


EXACT = ("type", "tmpl", "arg")                  # one draw site each; the upgrade head has three (cancel, allowed, plain)


def check_sites(st: dict, heads) -> None:
    n = Counter(st.values())
    bad = {h: n.get(h, 0) for h in heads if (n.get(h, 0) != 1 if h in EXACT else n.get(h, 0) < 1)}
    if bad:
        raise RuntimeError(f"explore: the draw sites of {sorted(bad)} are not found in Policy._act_rows as expected ({bad}): the "
                           "Policy's code changed; fix bot/explore.SITE_RE before exploring")


def explore_class(base: type, temp: float, heads, st: dict, stats: Counter) -> type:
    """A subclass of base (the live Policy's class) whose _sample draws (and, through online.Scored, scores) the selected heads at temp."""
    keys = {k: h for k, h in st.items() if h in set(heads)}
    T = float(temp)

    class Explore(base):
        def _sample(self, logits, temp=None):
            if temp is None:
                f = sys._getframe(1)
                h = keys.get((f.f_code, f.f_lineno))
                if h is not None:
                    stats[h] += 1
                    return base._sample(self, logits, T)
            return base._sample(self, logits, temp)

    Explore.__name__ = Explore.__qualname__ = f"Explore{base.__name__}"
    Explore.explore_temp, Explore.explore_heads = T, tuple(heads)
    return Explore


class Game:
    """One exploring game: its temperature and heads, the per-head count of tempered draws, and the tag the records carry."""

    def __init__(self, temp: float, heads=DEFAULT_HEADS, p: float | None = None, fn=None):
        self.temp, self.heads, self.p = float(temp), tuple(heads), p
        self.stats: Counter = Counter()
        self.st = sites(fn)
        check_sites(self.st, self.heads)
        self.installed = 0

    def tag(self) -> dict:
        t = {"temp": self.temp, "heads": list(self.heads)}
        if self.p is not None:
            t["p"] = float(self.p)
        return t

    def record(self) -> dict:
        return {**self.tag(), "draws": dict(self.stats), "installed": self.installed}

    def install(self, pol) -> None:
        """Put the explore class on the live Policy (online.play's Scored), keeping its own class as the base."""
        if getattr(type(pol), "explore_temp", None) is not None:
            return
        pol.__class__ = explore_class(type(pol), self.temp, self.heads, self.st, self.stats)
        self.installed += 1

    def wrap_install(self, seg) -> None:
        """online.play calls seg.install(pol) once its Policy exists (before the first decision): the explore class goes on there too.
        An instance attribute, so the Segmenter's class source (the tape code md5) is unchanged."""
        inner = seg.install

        def install(pol):
            self.install(pol)
            return inner(pol)
        seg.install = install


class Header:
    """A Segmenter emit wrapper (as segment.OppHeader): every segment of an exploring game leaves with "explore" in its JSON header; the
    body, its checksum and the file name are untouched."""

    def __init__(self, emit, tag: dict):
        self.emit, self.tag = emit, dict(tag)

    def __call__(self, header: dict, blob: bytes):
        from bot import segment as S
        return self.emit(dict(header, explore=self.tag), S.header_extra(blob, {"explore": self.tag}))
