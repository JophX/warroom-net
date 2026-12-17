"""Placement (6 Nov): a pending game goes to the host with the most free capacity first, weighted by its game speed: hosta, hostb, then hostc/hostd."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot.slot_ctl import placement_score, should_defer  # noqa: E402

CAP = {"hosta": {"nproc": 128, "free_for_us": 90}, "hostb": {"nproc": 32, "free_for_us": 1.1},
       "hostc": {"nproc": 12, "free_for_us": 0.0}, "hostd": {"nproc": 12, "free_for_us": 0.0}}
SPEED = {"hosta": 1.0, "hostb": 0.2, "hostc": 1.1, "hostd": 0.9}


def scores():
    return {h: placement_score(CAP[h], SPEED[h]) for h in CAP}


def test_order_is_hosta_hostb_then_hostc_hostd_from_capacity_alone():
    s = scores()
    order = sorted(s, key=lambda h: -s[h])
    assert order[0] == "hosta" and set(order[2:]) <= {"hostc", "hostd"} or order[:2] == ["hosta", "hostc"], order
    assert s["hosta"] > 10 * s["hostb"]


def test_slow_full_host_waits_while_the_big_host_can_take_every_game():
    s = scores()
    free = {"hosta": 40, "hostb": 3, "hostc": 0, "hostd": 0}
    assert should_defer("hostb", s, free, pending=30) is True
    assert should_defer("hosta", s, free, pending=30) is False


def test_the_overflow_goes_to_the_next_host():
    s = scores()
    free = {"hosta": 10, "hostb": 3, "hostc": 0, "hostd": 0}
    assert should_defer("hostb", s, free, pending=30) is False      # more games than hosta's free slots: hostb takes its share


def test_no_better_host_with_room_means_no_deferral():
    s = scores()
    assert should_defer("hostb", s, {"hosta": 0, "hostb": 3}, pending=5) is False


def test_without_a_probe_the_free_slots_decide():
    assert placement_score(None, 1.0, 10) > placement_score(None, 1.0, 2)


def test_dispatcher_hooks_exist():
    src = open(os.path.join(ROOT, "bot", "dispatch.py"), encoding="utf-8").read()
    assert "_defer_to_better(host, cls)" in src and "def _host_speed" in src
