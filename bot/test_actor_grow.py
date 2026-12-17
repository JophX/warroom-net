"""Guard (6 Nov 22:15): the actor population grows into free game slots while the learner is not behind, and never when it is."""
import threading
import types

from bot import rl_actors as A


def _job(target, active, pend, backlog, max_backlog=600):
    j = A.ActorJob.__new__(A.ActorJob)
    j.hosts, j.stopped, j.max_backlog, j.live, j.lock = ["hosta", "hostc"], False, max_backlog, 0, threading.RLock()
    j.task = lambda avoid=(): "T"
    tasks = {i: types.SimpleNamespace(state="pending", cls="game") for i in range(pend)}
    j.disp = types.SimpleNamespace(target=target, active=active, tasks=tasks, dead_hosts={})
    return j._grow(backlog, None)


def test_grows_into_free_slots():
    assert len(_job({("hosta", "game"): 88, ("hostc", "game"): 10}, {("hosta", "game"): 50, ("hostc", "game"): 10}, 0, 0)) == 8


def test_pending_counts_against_free():
    assert len(_job({("hosta", "game"): 88}, {("hosta", "game"): 85}, 2, 0)) == 1


def test_no_growth_when_learner_behind():
    assert _job({("hosta", "game"): 88}, {("hosta", "game"): 50}, 0, 500) == []


def test_unavoid_frees_hosts_back_under_cap():
    j = A.ActorJob.__new__(A.ActorJob)
    t1 = types.SimpleNamespace(state="pending", cls="game", avoid={"hosta"})
    t2 = types.SimpleNamespace(state="running", cls="game", avoid={"hosta"})
    j.disp = types.SimpleNamespace(tasks={1: t1, 2: t2})
    j._unavoid({"hosta", "hostc"})
    assert t1.avoid == set() and t2.avoid == {"hosta"}
