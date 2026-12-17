"""Progress-based slot controller, offline: a synthetic host whose progress is min(slots, K) game-seconds per wall second (20-minute games: no
completion ever shows up inside the 1 min windows, which is what blinds the completion-throughput controller)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot.slot_ctl import ProgressSlots  # noqa: E402


def drive(ctl, K, n0, windows, win=60.0, key=("h", "game"), hi=64):
    """K: cores (a number or a function of the window index).  Returns the slot count after each window."""
    n, cum, t, out = n0, 0.0, 0.0, []
    ctl.tick(key, t, cum, n, True, n, 2, hi)
    for i in range(windows):
        k = K(i) if callable(K) else K
        cum += min(n, k) * win
        t += win
        n, why = ctl.tick(key, t, cum, n, True, n, 2, hi)
        out.append(n)
    return out


def test_ramp_reaches_capacity_in_a_few_windows_without_any_completion():
    seq = drive(ProgressSlots(), 40, 8, 12)
    assert 36 <= seq[7] <= 44 and 36 <= seq[-1] <= 44, seq


def test_persisted_capacity_is_the_next_start(tmp_path):
    p = str(tmp_path / "cap.json")
    drive(ProgressSlots(p), 40, 8, 12)
    again = ProgressSlots(p)
    assert 36 <= again.initial(("h", "game"), 8, 2, 64) <= 44
    assert again.initial(("other", "game"), 8, 2, 64) == 8


def test_backs_off_on_a_measured_slowdown_within_a_few_windows_and_probes_up_later():
    seq = drive(ProgressSlots(), lambda i: 40 if i < 12 else 20, 40, 40)
    assert 36 <= seq[11] <= 44, seq
    assert min(seq[12:17]) <= 24, seq                           # someone took half the cores: down to about 20 within 5 windows
    assert max(seq[17:]) > min(seq[12:17])                      # and it probes up again later


def test_no_back_off_on_a_quiet_window_or_when_not_saturated():
    ctl = ProgressSlots()
    key = ("h", "game")
    ctl.tick(key, 0, 0, 30, True, 30, 2, 64)
    for i in range(1, 8):                                       # progress 0 (games between loads) but no pending work: the slots stay
        n, why = ctl.tick(key, 60 * i, 0.0, 30, False, 30, 2, 64)
        assert n == 30 and not why


def test_memory_pressure_backs_off_without_a_rate():
    ctl = ProgressSlots()
    key = ("h", "game")
    ctl.tick(key, 0, 0, 30, True, 30, 2, 64)
    n, why = ctl.tick(key, 60, 1800.0, 30, True, 30, 2, 64, mem_free=0.03)
    assert n < 30 and why == "mem"


def test_start_is_never_below_the_floor_even_from_a_persisted_zero_or_corrupt_file(tmp_path):
    p = tmp_path / "cap.json"
    p.write_text('{"h/game": 0}')
    assert ProgressSlots(str(p)).initial(("h", "game"), 8, 2, 64) == 2
    p.write_text("not json")
    assert ProgressSlots(str(p)).initial(("h", "game"), 8, 2, 64) == 8
    assert ProgressSlots(None).initial(("h", "game"), 11, 1, 11) == 11


# ---- 6 Nov: core-guided slots (the host_capacity probe steers the progress controller) ------------------------------------------------
def cap_of(nproc, ours, other=0.0, reserve=1.0):
    return {"nproc": nproc, "ours": ours, "other_normal": other, "other_idle": 50.0, "free_for_us": max(0.0, nproc - ours - other - reserve)}


def drive_cap(ctl, nproc, other, n0, windows, hi=88, key=("h", "game")):
    n, cum, t, out = n0, 0.0, 0.0, []
    ctl.tick(key, t, cum, n, True, n, 2, hi)
    for i in range(windows):
        o = other(i) if callable(other) else other
        cum += min(n, max(0.0, nproc - o)) * 120
        t += 120
        n, why = ctl.tick(key, t, cum, n, True, n, 2, hi, cap=cap_of(nproc, float(n), o))
        out.append(n)
    return out


def test_slots_grow_to_the_free_cores_in_a_few_windows_on_a_big_idle_host():
    seq = drive_cap(ProgressSlots(), 128, 0.0, 32, 8)               # hosta: 128 cores, idle-class load of others is free (other_idle 50 here)
    assert seq[1] == 64 and seq[3] == 88 and seq[-1] == 88, seq     # ramps to the Wine ceiling (88), not stuck at the 32 start


def test_noise_that_cut_hosta_32_to_8_does_not_cut_the_core_guided_controller():
    """Replay of rlnp0 6 Nov: 25-minute games finish in synchronised batches, so the progress per window swings (here 1x, 0.1x, 1x ...) while the
    host's cores are free.  The rate rule would call each dip 'someone took the cores'; the cores say nobody did."""
    ctl = ProgressSlots()
    key = ("h", "game")
    n, cum, t = 32, 0.0, 0.0
    ctl.tick(key, t, cum, n, True, n, 2, 88)
    for i in range(12):
        cum += n * 120 * (0.1 if i % 3 == 1 else 1.0)                  # batches: a dip every third window
        t += 120
        n, why = ctl.tick(key, t, cum, n, True, n, 2, 88, cap=cap_of(128, float(n)))
        assert n >= 32, (i, n, why)
    assert n == 88


def test_a_normal_priority_neighbour_takes_cores_and_slots_follow_within_two_windows():
    seq = drive_cap(ProgressSlots(), 128, lambda i: 0.0 if i < 5 else 90.0, 32, 12)
    assert seq[4] == 88 and seq[5] == 88 and seq[6] <= 37 and seq[-1] <= 37, seq     # 128 - 90 - 1 = 37 slots fit; one window of grace
    seq = drive_cap(ProgressSlots(), 128, lambda i: 0.0 if i < 5 else 90.0 if i < 8 else 0.0, 32, 16)
    assert seq[-1] == 88, seq                                                        # the neighbour left: back to the free cores at once


def test_core_guided_growth_starts_at_the_first_measured_window():
    """6 Nov 17:10: hosta sat at 32 for 5 min after the restart (init tick + settle tick) with 95 cores free; the probe needs no warm-up."""
    ctl = ProgressSlots()
    key = ("h", "game")
    ctl.tick(key, 0, 0.0, 32, True, 32, 2, 88)
    n, why = ctl.tick(key, 120, 3840.0, 32, True, 32, 2, 88, cap=cap_of(128, 27.0))
    assert n == 64 and why == "cores_up"


def test_full_host_with_twice_the_cores_runnable_is_shrunk_and_not_regrown():
    """hostb 6 Nov: 31 slots on 32 cores, 29.5 used, ~60 runnable threads: slots go down in two windows and stay."""
    ctl, key = ProgressSlots(), ("h", "game")
    cap = {"nproc": 32, "ours": 29.5, "other_normal": 0.3, "free_for_us": 1.1, "n_active": 31, "ours_runnable": 62}
    n = 31
    ctl.tick(key, 0.0, 0.0, n, True, n, 4, 34)
    for i in range(1, 7):
        n, why = ctl.tick(key, 60.0 * i, 0.0 + i, n, True, n, 4, 34, cap=dict(cap, n_active=n, ours_runnable=62 * n / 31))
    assert 16 <= n <= 20, n
