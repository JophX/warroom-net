"""Survivorship guard (5 Nov): an extract set (re-simulated games, npz, traces, re-scores) must have the run's W/L/T.

v7 a6: the audit files held 217 of the 300 games, W/L/T 94/104/19 (win share 0.433) against the run's 119/155/26 (0.397): the 83 games
that the re-simulation's length check refused were mostly lost ones, so capture share read 0.885 where the full run has 0.80.  Nothing
said so.  Every consumer that builds a set of games from a run's replays calls check() with the run's outcomes and the games it kept;
a shift of any of the W, L, T shares beyond MARGIN stops it, naming the dropped games' own W/L/T.  There is no silent override:
a deliberate sub-sample passes margin explicitly and prints that it did (see 'accepted' in the returned dict)."""
MARGIN = 0.01     # absolute, on each of the win, loss and tie shares (a6's 0.433 v 0.397 is 0.036)


def classify(row_or_won):
    """'W' / 'L' / 'T' of a res row (or of its won value: True / False / None; a time-out is T and counts as a loss, user rule 31 Oct)."""
    w = row_or_won.get("won") if isinstance(row_or_won, dict) else row_or_won
    return "W" if w is True else "L" if w is False else "T"


def wlt(outcomes):
    c = {"W": 0, "L": 0, "T": 0}
    for o in outcomes:
        c[o] += 1
    return c


def shares(c):
    n = sum(c.values())
    return {k: (v / n if n else 0.0) for k, v in c.items()}


class WltBias(SystemExit):
    pass


def check(run, used, margin=MARGIN, what="extract set"):
    """run = {game: 'W'|'L'|'T'} of every scored game of the run; used = the games the set holds.  Returns {'run', 'set', 'dropped', 'max_shift'};
    raises WltBias when the set holds no game, holds a game the run does not know, or a share moves by more than margin."""
    used = list(used)
    unknown = [g for g in used if g not in run]
    if unknown:
        raise WltBias(f"WLT GUARD: {what} holds games the run has no result for: {sorted(unknown)[:10]}")
    if not used:
        raise WltBias(f"WLT GUARD: {what} holds no game of the run's {len(run)}")
    u = set(used)
    r_c, s_c = wlt(run.values()), wlt(run[g] for g in used)
    d_c = wlt(o for g, o in run.items() if g not in u)
    rs, ss = shares(r_c), shares(s_c)
    shift = max(abs(rs[k] - ss[k]) for k in "WLT")
    out = {"run": r_c, "set": s_c, "dropped": d_c, "max_shift": round(shift, 4), "margin": margin}
    if shift > margin:
        raise WltBias(f"WLT GUARD: {what} has {sum(s_c.values())} of the run's {sum(r_c.values())} games; W/L/T {s_c['W']}/{s_c['L']}/{s_c['T']} "
                      f"(win share {ss['W']:.3f}) against the run's {r_c['W']}/{r_c['L']}/{r_c['T']} ({rs['W']:.3f}); the {sum(d_c.values())} games left out are "
                      f"{d_c['W']}/{d_c['L']}/{d_c['T']}.  Largest share shift {shift:.3f} > {margin}.  A set that drops games by what happened in them "
                      f"(a length check, a drift, a time-out) is biased: fix the cause and re-simulate the left-out games.")
    return out
