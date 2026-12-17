"""Learned game adjudication for the gates (OFF unless --adjudicate; docs/ADJUDICATION.md).  Standard library only: the hosts have no numpy.

The engine appends one line per side per 30 game seconds to <session>.samples.jsonl while the game runs (t, cash, spent, buildings, units,
unit_types, structures, upgrades, power).  BOTH sides are recorded with ground truth (no fog), so the adjudicator reads that file; it never
touches the bot's observation.

 * who-wins predictor  : logistic regression on features of both sides at t (features(), Predictor; weights in bot/adjudicate_model.json,
                         written by bot/adjudicate_fit.py).  p = P(our bot wins), a time-out counting as a loss.  Importable as a critic seed.
 * decided rule        : the first sample at t >= t_min after p has been > p_hi (or < p_lo) at every sample for the last W s -> "decided",
                         the outcome is the side p favours.
 * stalemate rule      : nothing happening for N game minutes (dead(), exact definition below) -> "stalemate", scored as a time-out
                         (won None, -1 as today).
 * audit               : a random share of games is never adjudicated (is_audit(), seeded by the game number, so a rerun picks the same ones).
"""
import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
BOT_NAME = "WarRoom Bot"
LEVELS = ("easy", "medium", "hard")
STEP_S = 30.0
T_CLAMP_S = 2400.0


# ---------------------------------------------------------------------------------------------------------------- reading the samples
def read_samples(path: str, bot_name: str = BOT_NAME) -> list:
    """The samples file -> [(t, own, foe)] in time order, only times at which both sides were written.  A torn last line is skipped."""
    by_t = {}
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                try:
                    s = json.loads(ln)
                except ValueError:
                    continue
                d = by_t.setdefault(float(s["t"]), {})
                d["own" if s.get("name") == bot_name else "foe"] = s
    except OSError:
        return []
    return [(t, d["own"], d["foe"]) for t, d in sorted(by_t.items()) if "own" in d and "foe" in d]


def stats_from_samples(path: str, bot_name: str = BOT_NAME) -> dict:
    """(6 Nov) The row stats of a game the engine never wrote stats for (adjudicated: killed, or ended by quit before the stats file): from the first and
    last sample of each side.  money_earned = (cash + spent at the last sample) - (cash + spent at the first), per side; {} when there are no samples."""
    tr = read_samples(path, bot_name)
    if not tr:
        return {}
    t0, own0, foe0 = tr[0]
    t1, own1, foe1 = tr[-1]
    earn = lambda a, b: (b.get("cash", 0) + b.get("spent", 0)) - (a.get("cash", 0) + a.get("spent", 0))
    return {"money_earned": int(earn(own0, own1)), "foe_money_earned": int(earn(foe0, foe1)), "stats_t": t1, "stats_t0": t0,
            "own_buildings": own1.get("buildings"), "own_units": own1.get("units"), "foe_buildings": foe1.get("buildings"), "foe_units": foe1.get("units")}


ROW_REQUIRED = ("game", "won", "length_s", "money_earned", "exit_code")      # a result row without one of these is a data-integrity problem, never a 0


def row_problems(row: dict) -> list:
    """Why a result row is not complete (a missing key, or None where a number belongs; `won` may be None: a time-out).  [] when whole."""
    out = [k for k in ROW_REQUIRED if k not in row]
    out += [k for k in ("length_s", "money_earned") if k in row and row[k] is None]
    return out


def trace_from_rows(rows: list, bot_name: str = BOT_NAME) -> list:
    """The same as read_samples for rows already in memory (the fit script, the tests)."""
    by_t = {}
    for s in rows:
        by_t.setdefault(float(s["t"]), {})["own" if s.get("name") == bot_name else "foe"] = s
    return [(t, d["own"], d["foe"]) for t, d in sorted(by_t.items()) if "own" in d and "foe" in d]


# ------------------------------------------------------------------------------------------------------------------------ the features
SCALARS = ("cash", "spent", "buildings", "units", "n_upg", "power_made", "power_used")
LOGGED = ("cash", "spent")


def _scalar(s: dict, k: str) -> float:
    v = len(s.get("upgrades") or []) if k == "n_upg" else float(s.get(k) or 0)
    return math.log1p(max(v, 0.0)) if k in LOGGED else v


def _at(trace: list, i: int, back_s: float) -> dict:
    """The side's sample about back_s earlier than trace[i] (the first one when the game is younger)."""
    t = trace[i][0] - back_s
    j = i
    while j > 0 and trace[j][0] > t + 1e-6:
        j -= 1
    return j


def _counts(s: dict, key: str) -> dict:
    return {int(a): int(b) for a, b in (s.get(key) or [])}


def feature_names(vocab: dict) -> list:
    n = [f"{w}_{k}" for w in ("own", "foe") for k in SCALARS]
    n += [f"d_{k}" for k in ("buildings", "units", "n_upg", "spent_log")]
    n += [f"{w}_{k}_rate{b}" for b in (120, 300) for w in ("own", "foe") for k in ("spent", "units", "buildings")]
    n += [f"{w}_u{i}" for w in ("own", "foe") for i in vocab["unit"]]
    n += [f"{w}_s{i}" for w in ("own", "foe") for i in vocab["struct"]]
    n += ["t_min", "t_min_sq"] + [f"level_{l}" for l in LEVELS]
    return n


def features(trace: list, i: int, vocab: dict, level: str) -> list:
    """Feature vector at trace[i] = (t, own, foe).  Uses only samples up to i."""
    t, own, foe = trace[i]
    x = [_scalar(own, k) for k in SCALARS] + [_scalar(foe, k) for k in SCALARS]
    x += [own["buildings"] - foe["buildings"], own["units"] - foe["units"], _scalar(own, "n_upg") - _scalar(foe, "n_upg"),
          math.log1p(own["spent"]) - math.log1p(foe["spent"])]
    for b in (120, 300):
        j = _at(trace, i, b)
        dt = max(t - trace[j][0], 1.0)
        for k in (1, 2):          # own, foe
            for q in ("spent", "units", "buildings"):
                x.append((trace[i][k][q] - trace[j][k][q]) / dt * 60.0)
    for s in (own, foe):
        c = _counts(s, "unit_types")
        x += [float(c.get(u, 0)) for u in vocab["unit"]]
    for s in (own, foe):
        c = _counts(s, "structures")
        x += [float(c.get(u, 0)) for u in vocab["struct"]]
    tm = min(t, T_CLAMP_S) / 60.0      # no data beyond 40 min: the time terms stop growing there (no cap is assumed; a longer game is read as '40 min old')
    x += [tm, tm * tm / 40.0] + [1.0 if level == l else 0.0 for l in LEVELS]
    return x


def level_name(level: str) -> str:
    """'hard_nocheat+oil' -> 'hard'."""
    for l in LEVELS:
        if str(level).startswith(l):
            return l
    return "hard"


class Predictor:
    """P(our bot wins) from the trace so far.  Weights: bot/adjudicate_model.json (bot/adjudicate_fit.py)."""

    def __init__(self, path: str = None):
        with open(path or os.path.join(HERE, "adjudicate_model.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.m, self.vocab = m, m["vocab"]
        self.mean, self.std, self.w, self.b = m["mean"], m["std"], m["w"], m["b"]

    def logit(self, trace: list, i: int, level: str) -> float:
        x = features(trace, i, self.vocab, level)
        return self.b + sum(w * (v - mu) / sd for w, v, mu, sd in zip(self.w, x, self.mean, self.std))

    def p(self, trace: list, i: int = -1, level: str = "hard") -> float:
        i = i % len(trace)
        z = self.logit(trace, i, level_name(level))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


# --------------------------------------------------------------------------------------------------------------------- stalemate
def _lost(a: dict, b: dict) -> bool:
    """Something of this side was lost between two samples: any unit or structure type whose count went down."""
    for key in ("unit_types", "structures"):
        ca, cb = _counts(a, key), _counts(b, key)
        if any(cb.get(k, 0) < v for k, v in ca.items()):
            return True
    return False


def _structs(s: dict) -> int:
    return sum(n for _, n in (s.get("structures") or []))


def dead(trace: list, i: int, minutes: float, income_tol: float = 0.25, min_income: float = 0.0) -> bool:  # income_tol=None: rule 3 off
    """EXACT definition of 'nothing happening for `minutes` minutes' at trace[i] (30 s samples, window = the samples from t - 60*minutes to t):
      1. no loss on either side: between consecutive samples no unit type and no structure type of either side has a lower count;
      2. no new structure: the structure count of neither side ever rises above its count at the window start;
      3. no significant income change: earned = (cash + spent) (cumulative money in); the income of the window's first half and second half,
         for each side, differ by at most income_tol (relative to the larger; both halves below min_income $/min count as equal).
    Needs a full window (False while the game is younger)."""
    t = trace[i][0]
    t0 = t - 60.0 * minutes
    if t0 < trace[0][0] - 1e-6:
        return False
    j = i
    while j > 0 and trace[j - 1][0] >= t0 - 1e-6:
        j -= 1
    if trace[j][0] > t0 + STEP_S:
        return False
    win = trace[j:i + 1]
    if len(win) < 3:
        return False
    for (_, o0, f0), (_, o1, f1) in zip(win, win[1:]):
        if _lost(o0, o1) or _lost(f0, f1):
            return False
    for k in (1, 2):
        if max(_structs(w[k]) for w in win) > _structs(win[0][k]):
            return False
    if income_tol is None:
        return True
    mid = len(win) // 2
    for k in (1, 2):
        e = [w[k]["cash"] + w[k]["spent"] for w in win]
        d1, d2 = e[mid] - e[0], e[-1] - e[mid]
        h1, h2 = max(win[mid][0] - win[0][0], 1.0), max(win[-1][0] - win[mid][0], 1.0)
        r1, r2 = d1 / h1 * 60.0, d2 / h2 * 60.0
        if max(r1, r2) > min_income and abs(r1 - r2) > income_tol * max(r1, r2):
            return False
    return True


# ------------------------------------------------------------------------------------------------------------------------ the rules
def is_audit(game: int, audit: float, seed: int = 0) -> bool:
    """Audit games are played to the end.  Deterministic in (game, seed): a rerun of the same game makes the same choice."""
    return audit > 0 and random.Random(f"adj-audit-{seed}-{game}").random() < audit


class Adjudicator:
    """Call look() with the trace so far (read_samples).  Returns None, or {"kind": "decided"|"stalemate", "won": True|False|None, "t", "p"}.

    decided  : LOSS: p < p_lo at EVERY sample of the last W s, at t >= t_min.  A WIN (p > win_p_hi for win_W s from win_t_min) is only called with
               wins=True (--adjudicate-wins): a bot that fails to close out a game it dominates would be scored a win (4 Nov, audit game: a win at
               300 s that timed out).  With wins off the strict win rule is still evaluated and its first hit kept in .would_win (measurement only).
    stalemate: dead() for stalemate_min minutes (and t >= stalemate_min minutes; the game must also not be decided by the first rule)."""

    def __init__(self, predictor=None, p_lo=0.01, t_min=300.0, W=240.0, stalemate_min=None, stalemate_hard_min=None, income_tol=0.25, level="hard", audit=False,
                 wins=False, win_p_hi=0.98, win_t_min=300.0, win_W=240.0):
        self.pred, self.p_lo, self.t_min, self.W = predictor, p_lo, t_min, W
        self.wins, self.win_p_hi, self.win_t_min, self.win_W = wins, win_p_hi, win_t_min, win_W
        self.stalemate_min, self.stalemate_hard_min, self.income_tol, self.level, self.audit = stalemate_min, stalemate_hard_min, income_tol, level, audit
        self.would_win = None
        self.trace_log = []

    def p_series(self, trace: list) -> list:
        return [self.pred.p(trace, i, self.level) for i in range(len(trace))]

    def check(self, trace: list):
        """look(), except that an audit game is never adjudicated: the first call the rule would have made is kept in self.would
        (the error of the rule is then measured on games played to the end)."""
        if self.audit and self.pred is not None:      # (5 Nov) an audit game logs its whole p trace, not only the first call (row field adj_trace)
            for i in range(len(self.trace_log), len(trace)):
                self.trace_log.append([trace[i][0], round(self.pred.p(trace, i, self.level), 5)])
        hit = self.look(trace)
        if hit is not None and self.audit:
            self.would = self.would or hit
            return None
        return hit

    would = None

    def _tail(self, trace, i, W, ps=None):
        """the p of the last W s of samples, or None while the game is younger than that"""
        n = int(math.ceil(W / STEP_S)) + 1
        lo = max(0, i - n + 1)
        if trace[i][0] - trace[lo][0] < W - 1e-6:
            return None
        return [self.pred.p(trace, k, self.level) for k in range(lo, i + 1)] if ps is None else ps[lo:i + 1]

    def look(self, trace: list, ps: list = None):
        if not trace:
            return None
        i = len(trace) - 1
        t = trace[i][0]
        if self.pred is not None:
            if t >= self.t_min:
                tail = self._tail(trace, i, self.W, ps)
                if tail is not None and all(p < self.p_lo for p in tail):
                    return {"kind": "decided", "won": False, "t": t, "p": tail[-1]}
            if t >= self.win_t_min and (self.wins or self.would_win is None):
                tail = self._tail(trace, i, self.win_W, ps)
                if tail is not None and all(p > self.win_p_hi for p in tail):
                    hit = {"kind": "decided", "won": True, "t": t, "p": tail[-1]}
                    if self.wins:
                        return hit
                    self.would_win = hit
        # two tiers; the second ignores income, so a game that merely wobbles in income cannot run forever.  Both read only the state over time.
        if (self.stalemate_min and dead(trace, i, self.stalemate_min, self.income_tol)) or                 (self.stalemate_hard_min and dead(trace, i, self.stalemate_hard_min, None)):
            return {"kind": "stalemate", "won": None, "t": t, "p": (ps[-1] if ps else None)}
        return None


def from_args(a, game: int, level: str):
    """The Adjudicator a gate game uses, or None when --adjudicate is off (the game then runs exactly as before)."""
    if not getattr(a, "adjudicate", False):
        return None
    with open(a.adjudicate_settings or os.path.join(HERE, "adjudicate_settings.json"), encoding="utf-8") as f:
        st = json.load(f)
    if getattr(a, "adjudicate_hold", None) is not None:      # (5 Nov) the loss hold W (s) per job: --adjudicate-hold 240; default = adjudicate_settings.json
        st["W"] = float(a.adjudicate_hold)
    return Adjudicator(Predictor(a.adjudicate_model or None), level=level_name(level), audit=is_audit(game, a.adjudicate_audit, getattr(a, "seed_offset", 0)),
                       wins=bool(getattr(a, "adjudicate_wins", False)), **st)


def from_args_league(a, game: int, level: str, mode: int):
    """(12 Nov, adj-league-1212) The Adjudicator of a LEAGUE game (a scripted family or a past self as seat 1's opponent), or None when mode is 0.
    The built-in-AI adjudicator was fitted on bot v built-in AI games and almost never fires on league games (the design notes), so a league game
    reads its own model and settings (bot/adjudicate_model_league.json, bot/adjudicate_settings_league.json; --adjudicate-league-model/-settings override).
    mode 1: calls end the game as in from_args (the --adjudicate-audit share is still played to the end); mode 2: audit only, EVERY league game is played
    to the end and keeps the call it would have made (adj_would, adj_trace): the false-call rate is then measured on live traffic before mode 1 is used."""
    if not mode:
        return None
    with open(getattr(a, "adjudicate_league_settings", None) or os.path.join(HERE, "adjudicate_settings_league.json"), encoding="utf-8") as f:
        st = json.load(f)
    if getattr(a, "adjudicate_hold", None) is not None:
        st["W"] = float(a.adjudicate_hold)
    audit = True if int(mode) == 2 else is_audit(game, getattr(a, "adjudicate_audit", 0.0), getattr(a, "seed_offset", 0))
    return Adjudicator(Predictor(getattr(a, "adjudicate_league_model", None) or os.path.join(HERE, "adjudicate_model_league.json")), level=level_name(level), audit=audit,
                       wins=False, **st)
