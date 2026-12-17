"""How a res.jsonl row reads when the game may have been adjudicated (bot/adjudicate.py).  One place, so no consumer re-derives it.

 * decided   : won True/False at length_s = adj_t, the game was killed there.  It is that result (a win or a loss), not a time-out.
 * stalemate : won None, length_s = adj_t: a time-out scored early (-1, a loss), exactly as a game that reached the cap.
 * null      : played to the end (also every audit game, and every row from before adjudication existed).
The replay of an adjudicated game ends at adj_t (the game was killed there), so that, not the cap, is the end the replay guard expects."""


def kind(r: dict):
    return r.get("adjudicated")


def is_timeout(r: dict) -> bool:
    """A time-out: no winner and a game that ran (a stalemate row, or a game that reached the cap).  A decided row never is one."""
    return r.get("won") is None and bool(r.get("length_s"))


def is_no_game(r: dict) -> bool:
    return r.get("won") is None and not r.get("length_s")


def result(r: dict) -> str:
    """'win' | 'loss' | 'timeout' | 'none' (never played)."""
    if r.get("won") is True:
        return "win"
    if r.get("won") is False:
        return "loss"
    return "timeout" if r.get("length_s") else "none"


def is_decided_loss(r: dict) -> bool:
    """A lost game the engine ended itself (defeated) or the adjudicator called."""
    return r.get("won") is False and (bool((r.get("stats") or {}).get("defeated")) or kind(r) == "decided")


def expected_end_s(r: dict):
    """The game time the recorded replay should end at (replay guard): adj_t for an adjudicated game, else length_s."""
    if r.get("clean_quit") and r.get("quit_s") is not None:      # (5 Nov, exe e1x2) the engine ended the game at the frame the adjudicator was asked, not at the sample time
        return r["quit_s"]
    return r.get("adj_t") if kind(r) and r.get("adj_t") is not None else r.get("length_s")


def tally(rows) -> dict:
    return {"n": len(rows), "wins": sum(r.get("won") is True for r in rows), "losses": sum(r.get("won") is False for r in rows),
            "timeouts": sum(is_timeout(r) for r in rows), "no_game": sum(is_no_game(r) for r in rows),
            "decided": sum(kind(r) == "decided" for r in rows), "stalemate": sum(kind(r) == "stalemate" for r in rows)}


def has_replay(r):
    """An adjudicated game killed (no clean_quit) never gets its .rep written, so only played-out rows (audit games included) and
    clean-quit rows (exe e1x2: the engine ended the game itself) can be a replay bat."""
    return kind(r) is None or bool(r.get("clean_quit"))
