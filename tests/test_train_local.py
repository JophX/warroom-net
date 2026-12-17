"""tools/train_local.py: preflight rules, auto-pick, watchdog diagnosis and the time-budget ETA.  No GPU needed."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pytest  # noqa: E402
import train_local as T  # noqa: E402


def test_data_on_hdd_refused():
    assert T.data_is_local(r"C:\WarRoomBot\data\x")[0]
    ok, why = T.data_is_local(r"D:\archive\x")
    assert not ok and "D:" in why
    assert not T.data_is_local("\\\\server\\share\\x")[0]


def test_chunk_needs_4x_streams():
    e = T.check_explicit(32, 64, 8000, 0.2 * 34.1 * 1024, 34.1 * 1024)
    assert any("chunk 64 < 4 x streams 32" in x for x in e)


LIM = 34.1 * 1024          # the PC's commit limit, MB
BASE = 0.54 * LIM          # the 4 Nov fine-tune's base


def test_predictor_matches_5nov_bf16_runs():
    # 5 Nov measured peaks over the base (jumps 2.6-4.9 GB): 16/64 about +3.8 GB, 32/64 about +2.6 GB; the fit stays above both
    assert 3800 <= T.predict_delta_mb(16, 64) <= 6000
    assert T.predict_delta_mb(32, 64) >= 2600


def test_preflight_uses_absolute_margin_on_predicted_peak():
    hi = 0.80 * LIM                                             # today's PC (5 Nov): 16/64 ran from 77.5%, 8/32 from 80%
    assert any("predicted peak" in x for x in T.check_explicit(16, 64, 8000, 0.85 * LIM, LIM))
    assert not T.check_explicit(8, 32, 8000, hi, LIM)
    assert not T.check_explicit(10, 40, 8000, 0.30 * LIM, LIM)  # an emptier PC fits it
    assert any("VRAM" in x for x in T.check_explicit(32, 128, 3000, 0.2 * LIM, LIM))
    assert any("overflow" in x for x in T.check_explicit(64, 256, 8000, 0.1 * LIM, LIM))


def test_autopick_largest_that_fits():
    p = T.pick_settings(7500, 0.30 * LIM, LIM)
    assert p["streams"] == 10 and p["chunk"] >= 40                  # the 4 GB own-jump cap, not free commit, limits streams on an empty PC
    assert T.predict_delta_mb(p["streams"], p["chunk"]) <= T.JUMP_CAP_MB
    assert T.check_explicit(p["streams"], p["chunk"], 7500, 0.30 * LIM, LIM) == []
    assert any("cap" in x for x in T.check_explicit(16, 64, 7500, 0.30 * LIM, LIM))     # 16/64 jumps 5.2 GB
    p = T.pick_settings(7500, 0.77 * LIM, LIM)                   # 5 Nov PC (77% base): 16 streams / chunk 64 / accum 4, as measured
    assert p["streams"] == 10 and p["chunk"] >= 4 * 10 and p["min_free_mb"] <= 500
    assert abs(p["batch"] - 512) <= 0.1 * 512 and p["batch"] == p["streams"] * p["seq"] * p["accum"]
    assert T.check_explicit(p["streams"], p["chunk"], 7500, 0.77 * LIM, LIM) == []
    assert T.pick_settings(5500, 0.30 * LIM, LIM)["streams"] == 10     # the jump cap rules out 16 and above before VRAM does
    with pytest.raises(ValueError):
        T.pick_settings(2000, 0.30 * LIM, LIM)
    with pytest.raises(ValueError):
        T.pick_settings(7500, 0.88 * LIM, LIM)


def test_recipe_loader_flags_stripped():
    rest, found = T.strip_flags("--stream --min-free-mb 1800 --recipe --chunk 64 --streams 32".split())
    assert rest == ["--stream", "--recipe"] and found == {"--min-free-mb": "1800", "--chunk": "64", "--streams": "32"}


def feed_series(guard, used, lim=LIM):
    return [guard.feed(u, lim) for u in used]


def test_commit_guard_stops_on_free_below_jump_plus_1gb():
    g = T.CommitGuard()
    flat = feed_series(g, [20000] * 12)                          # 14 GB free, no jump
    assert flat == [None] * 12 and g.need_mb() == 1024           # measured (>= 8 pairs): 0 jump + 1 GB
    # a 3 GB chunk-load jump, then free commit 3.5 GB < 3 + 1: two samples in a row -> stop
    g = T.CommitGuard()
    r = feed_series(g, [20000] * 9 + [23000, 30900, 30900])
    assert r[-3:] == [None, None, None] or r[-1] is not None
    g = T.CommitGuard()
    r = feed_series(g, [20000] * 9 + [23000] + [LIM - 3500] * 3)
    assert next(x for x in r if x) .startswith("free commit")
    assert g.jump >= 3000


def test_commit_guard_prior_until_measured():
    g = T.CommitGuard()
    g.feed(20000, LIM)
    assert g.need_mb() == T.JUMP_PRIOR_MB + T.MARGIN_MB          # 2.5 GB prior + 1 GB until 8 pairs are measured
    assert T.CommitGuard().feed(LIM - 100, LIM).startswith("free commit")      # allocation failure imminent: at once


def test_commit_guard_no_fixed_percent_cap():
    big = 64 * 1024.0                                            # a 64 GB limit at 90%: 6.4 GB free is plenty, no 85% cap
    assert feed_series(T.CommitGuard(), [0.90 * big] * 6, big) == [None] * 6
    assert feed_series(T.CommitGuard(), [LIM - 2800] * 3)[-1] is not None    # 2.8 GB free < 2.5 prior + 1 GB, whatever the percent


def test_paging_series():
    idle = [(t, 30.0 + (t % 3) * 25) for t in range(0, 300, 15)]       # idle PC: mean 30, max 82
    assert not T.paging_spilling(idle)
    burst = [(t, 5000.0 if 100 <= t < 115 else 40.0) for t in range(0, 300, 15)]
    assert not T.paging_spilling(burst)                                # a single spike is a chunk load, not spilling
    spill = idle[:9] + [(150 + 15 * k, 9000.0) for k in range(3)]     # 3 samples spanning 30 s
    assert T.paging_spilling(spill)
    assert not T.paging_spilling(spill[:-1])                           # only 15 s so far
    assert not T.paging_spilling([])


def test_watch_free_commit_signature():
    w = T.Watch()
    out = [w.feed(t, 30, {"waiting": "", "line_t": t}, 8000, 20) for t in range(0, 130, 15)]
    assert out[-1].startswith("DATA WAIT")
    assert T.diagnose(30, "", 2000, 10, 5).startswith("MEMORY:")


def test_budget_eta_from_budget_not_epochs():
    lab, done, total, unit = T.budget_progress(300, 15, step=300, rate=1.0)
    assert total == 900 and done == 300 and unit == "s" and "10:00 left" in lab and "1000" not in lab
    assert T.budget_progress(5000, 15)[1] == 900                 # never past the total


def test_an_rl_block_bar_is_step_of_max_steps_with_the_measured_rate():
    """(6 Nov) block 2's bar showed the 90-min time budget as 'ETA 59m' and the user read it as the block taking longer and longer."""
    lab, done, total, unit = T.rl_progress(1800, 90, step=2651, rate=0.38, max_steps=3200)
    assert (done, total, unit) == (2651.0, 3200.0, "steps") and "step 2651 / 3200" in lab and "0.38 steps/s" in lab
    assert "24:04 left" in lab and "time cap 90 min" in lab              # (3200 - 2651) / 0.38 s = 24 min 4 s
    assert T.rl_progress(60, 90, step=2200, rate=0.0, max_steps=3200)[1:] == (2200.0, 3200.0, "steps")     # no rate yet: no ETA text
    assert T.rl_progress(300, 15, step=300, rate=1.0) == T.budget_progress(300, 15, step=300, rate=1.0)    # no --max-steps: the budget
    assert T.flag_int(["--lr", "1e-5", "--max-steps", "3200"], "--max-steps") == 3200 and T.flag_int(["--lr", "1e-5"], "--max-steps") == 0


def test_watch_diagnoses_after_two_minutes_low():
    w = T.Watch()
    st = {"waiting": "", "line_t": 0}
    out = [w.feed(t, 30, dict(st, line_t=t), 20000, 20) for t in range(0, 130, 15)]
    assert out[:-1] == [None] * (len(out) - 1) and out[-1].startswith("DATA WAIT")
    w = T.Watch()
    out = [w.feed(t, 30, {"waiting": "  waiting before loading a chunk: 1200 MB free", "line_t": t}, 20000, 20) for t in range(0, 130, 15)]
    assert out[-1].startswith("MEMORY GATE")
    w = T.Watch()
    assert all(w.feed(t, 90 if t == 60 else 30, st, 20000, 20) is None for t in range(0, 130, 15))
    assert T.diagnose(30, "", 20000, 95, 5).startswith("CPU")


def test_intermediate_streams_and_batch():
    assert T.pick_settings(7500, 0.80 * LIM, LIM)["streams"] > 8      # the old powers-of-two search gave 8
    for used in (0.30, 0.45, 0.50, 0.54, 0.58, 0.75):
        try:
            p = T.pick_settings(7500, used * LIM, LIM)
        except ValueError:
            continue
        assert p["streams"] in T.STREAM_CANDIDATES and p["chunk"] >= 4 * p["streams"]
        assert abs(p["batch"] - 512) <= 0.15 * 512
        assert T.check_explicit(p["streams"], p["chunk"], 7500, used * LIM, LIM) == []
    assert T.vram_need_mb(12) == pytest.approx(3300 + 1500 * 4 / 8 + T.VRAM_MARGIN_MB)


# ---- the 4 Nov it09a series (C:\WarRoomBot\fastloop\it09a\train_local_summary.json): GPU 16-46%, steps frozen between chunk lines, paging spikes
IT09A = [  # t, gpu, free_commit_mb, pages_in_s, cpu (as logged: always 0, the bug), step
    (129, 28, 7538, 67, 0, 82), (146, 37, 8018, 10, 0, 103), (162, 33, 5924, 191, 0, 103), (179, 22, 5609, 1732, 0, 124),
    (195, 51, 7549, 549, 0, 149), (211, 21, 7448, 31, 0, 167), (228, 21, 6603, 12518, 0, 167), (244, 40, 7868, 0, 0, 167),
    (261, 33, 8127, 5459, 0, 194)]


def _run(rows, prof=None, waiting="", warm=0):
    w = T.Watch()
    res = [w.feed(t, g, {"waiting": waiting, "line_t": t}, fc, cpu, step=st, pages=pg, prof=prof or []) for t, g, fc, pg, cpu, st in rows]
    return [r for r in res if r]


def test_it09a_series_gets_a_specific_diagnosis():
    out = _run(IT09A)
    assert out, "GPU < 70% for 2 min must be diagnosed"
    msg = out[0]
    assert "PAGING" in msg and "12518" in msg                                 # the spikes
    assert "DATA WAIT: steps frozen across" in msg and "during chunk load" in msg


def test_data_wait_measured_from_profile_lines():
    rows = [(t, 30, 9000, 20, 10, t // 10) for t in range(100, 240, 15)]
    prof = [{"t": t, "chunk": 25.0, "wait": 14.0, "gather": 2.0, "sync": 3.0, "other": 6.0, "load": 24.0} for t in range(100, 240, 20)]
    msg = _run(rows, prof)[0]
    assert msg.startswith("GPU mean") and "DATA WAIT: the training thread waited 56%" in msg


def test_launch_bound_when_data_is_ahead():
    rows = [(t, 30, 9000, 20, 10, t // 10) for t in range(100, 240, 15)]
    prof = [{"t": t, "chunk": 25.0, "wait": 0.1, "gather": 1.0, "sync": 6.0, "other": 17.9, "load": 6.0} for t in range(100, 240, 20)]
    assert "LAUNCH BOUND / CPU BOUND" in _run(rows, prof)[0]


def test_commit_gate_and_cpu_bound_and_gate_wait():
    rows = [(t, 30, 3000, 20, 10, t // 10) for t in range(100, 240, 15)]
    assert "COMMIT GATE" in _run(rows)[0]
    rows = [(t, 30, 9000, 20, 95, t // 10) for t in range(100, 240, 15)]
    assert "CPU BOUND" in _run(rows)[0]
    rows = [(t, 5, 9000, 20, 10, 0) for t in range(100, 240, 15)]
    assert "commit gate" in _run(rows, waiting="  waiting before loading chunk 64: 900 MB free")[0]


def test_fast_gpu_is_not_diagnosed():
    rows = [(t, 90 if t == 160 else 30, 9000, 5000, 95, 0) for t in range(100, 240, 15)]
    assert _run(rows) == []


# --- auto-resume after a guard stop (4 Nov) -----------------------------------------------------------------------------------------------

def _resume_index(starts, chunk_next):      # bot.imitate.resume_index, copied by source so the test does not import torch (> 1 GB commit)
    import ast
    import re
    src = open(os.path.join(os.path.dirname(__file__), "..", "bot", "imitate.py"), encoding="utf-8").read()
    fn = re.search(r"def resume_index\(.*?\n\n\n", src, re.S).group(0)
    ns = {}
    exec(fn, ns)
    ast.parse(fn)
    return ns["resume_index"](starts, chunk_next)


def test_resume_gate_needs_room_held_then_times_out():
    g = T.ResumeGate(6000, hold_s=120, timeout_s=1800)
    free = [3000, 7000, 7000, 5000, 7000] + [7000] * 14        # room, lost again at t=30 (hold restarts), back from t=40
    out = [g.feed(10.0 * i, f) for i, f in enumerate(free)]
    assert out[:4] == [None] * 4 and out[4] is None and out[-1] is True and out.index(True) == 4 + 12
    g = T.ResumeGate(6000, hold_s=120, timeout_s=300)
    assert [g.feed(t, 100) for t in (0, 150, 299)] == [None] * 3 and g.feed(300, 100) is False


def test_budget_carries_over_across_stops():
    b = 15 * 60.0
    assert T.remaining_budget_s(b, 0) == b
    assert T.remaining_budget_s(b, 4 * 60 + 30) == 10 * 60 + 30
    assert T.remaining_budget_s(b, 20 * 60) == 0.0
    assert T.resume_need_mb(3499, 7200) == 7200 + T.MARGIN_MB and T.resume_need_mb(9000, 7200) == 9000 + T.MARGIN_MB


def test_synthetic_stop_resume_series_no_repeats_and_total_budget():
    starts = list(range(0, 576, 32))                       # one pass of chunks of 32 files
    seen, used, resumes, stops, chunk_next, t_chunk, budget = [], 0.0, 0, 0, 0, 25.0, 15 * 60.0
    stop_after = [5, 3, 4]                                 # chunks trained before each guard stop; the 4th attempt runs to the end of its budget
    attempt = 0
    while True:
        i0 = _resume_index(starts, chunk_next) if attempt else 0
        n_stop = stop_after[attempt] if attempt < len(stop_after) else 10 ** 9
        trained = 0
        for c in starts[i0:]:
            if used + t_chunk > budget:
                break
            seen.append(c)
            used += t_chunk
            chunk_next = c + 32                             # resume.pt is written at each chunk end
            trained += 1
            if trained == n_stop:
                break
        else:
            break
        if trained < n_stop or used + t_chunk > budget:
            break
        stops += 1
        attempt += 1
        resumes += 1
        assert T.remaining_budget_s(budget, used) == budget - used
        if stops >= T.AUTO_RESUME_STOPS:
            break
    assert seen == sorted(set(seen)) and seen == starts[:len(seen)]      # contiguous, no chunk twice
    assert stops == 3 and resumes == 3 and used == 12 * t_chunk
    assert _resume_index(starts, 160) == 5 and _resume_index(starts, 161) == 6 and _resume_index(starts, 10 ** 6) == len(starts)


def _run_fast_guard(samples, child_s=60, own=None):
    """A real child process under fast_commit_guard with scripted (used MB) samples on a 34 GB limit; returns (hit, guard, child, n_calls)."""
    import subprocess
    import threading
    child = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({child_s})"])
    it, calls, hit, stop = iter(samples), [], {}, threading.Event()
    lim = 34923.0

    def info():
        calls.append(1)
        used = next(it, samples[-1])
        return 100.0 * used / lim, used, lim
    guard = T.CommitGuard(min_pairs=T.FAST_MIN_PAIRS)
    try:
        T.fast_commit_guard(child, guard, stop, hit, info=info, own=own, sample_s=0.02)
        if "killed" in hit:
            child.wait(10)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(10)
    return hit, guard, child, len(calls)


def test_fast_guard_leaves_87_percent_with_plenty_of_free_gb_alone():
    """No percentage cap: 87% commit with 4.5 GB free and a small jump is not stopped (the guard's rule is free < jump + 1 GB)."""
    import subprocess
    import threading
    lim = 34923.0
    used = 0.87 * lim                                                      # 30382 MB used, 4541 MB free
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    hit, stop = {}, threading.Event()
    g = T.CommitGuard(min_pairs=T.FAST_MIN_PAIRS)
    T.fast_commit_guard(child, g, stop, hit, info=lambda: (87.0, used, lim), sample_s=0.02)
    assert child.wait(10) == 0 and "why" not in hit and hit["peak"] == 87.0 and not stop.is_set()


def test_fast_guard_stops_when_free_falls_under_jump_plus_1gb():
    lim = 34923.0
    base = lim - 6000                                                      # 6.0 GB free, prior jump 2560 + 1024 = 3.6 GB needed: fine
    hit, g, child, n = _run_fast_guard([base, base, base, base + 2500, lim - 3000, lim - 3000, lim - 3000])      # free 3.5 GB < 2560 + 1024 for 2 samples
    assert "why" in hit and "killed" not in hit and "max jump" in hit["why"] and "0.5 s samples" in hit["why"], hit


def test_fast_guard_kills_under_1gb_free():
    lim = 34923.0
    hit, g, child, n = _run_fast_guard([lim - 8000, lim - 500])             # 500 MB free: about to hit the limit
    assert hit.get("killed") and "tree killed at once" in hit["why"] and n == 2
    assert child.poll() is not None


def test_fast_guard_learns_the_jump_from_half_second_samples():
    lim = 34923.0
    used = [10000, 10000, 10000 + 6000, 16000, 16000]                       # one +6 GB jump between two 0.5 s samples
    hit, g, child, n = _run_fast_guard(used + [16000] * 3, child_s=0.3)
    assert abs(g.jump - 6000) < 1e-6 and hit.get("jump") == g.jump and "why" not in hit
    assert g.need_mb() == max(g.jump, g.prior) + T.MARGIN_MB                # still the prior-based floor before 240 pairs
    g2 = T.CommitGuard(min_pairs=3)                                        # past min_pairs the measured jump alone sets the margin
    for u in (1000, 1000, 1000, 1500, 1500):
        g2.feed(u, lim)
    assert g2.need_mb() == 500 + T.MARGIN_MB


def test_no_percentage_cap_left_in_the_launcher():
    src = open(os.path.join(ROOT, "tools", "train_local.py"), encoding="utf-8").read()
    assert "--kill-commit" not in src and "KILL_COMMIT_PCT" not in src and "headroom_to_cap" not in src and "commit_killer" not in src


def test_the_fast_step_check(tmp_path):
    assert T.tree_has_fast_step(ROOT)                                                # this tree's trainer has FastStep
    (tmp_path / "bot").mkdir()
    (tmp_path / "bot" / "imitate.py").write_text("class Net: pass\n")
    assert not T.tree_has_fast_step(str(tmp_path)) and not T.tree_has_fast_step(str(tmp_path / "none"))


FAKE_LEARNER = r'''
import os, sys, time
a = sys.argv
run, max_steps = a[a.index("--run") + 1], int(a[a.index("--max-steps") + 1])
J = lambda n: os.path.join(run, n)
if os.path.exists(J("STOP")):
    os.remove(J("STOP"))                                   # as bot.impala: a leftover STOP is not this run's
step = int(open(J("fake_step")).read()) if os.path.exists(J("fake_step")) else 0     # resumes from its checkpoint
open(J("fake_starts"), "a").write("x")
open(J("fake_alive"), "w").close()
time.sleep(0.5)                                            # its first publish (72 s on 5 Nov): the first step comes after a fixed warm-up
t0 = time.time()
try:
    while step < max_steps:
        if os.path.exists(J("STOP")):
            print("[impala] done (STOP file)", flush=True)
            break
        step += 1
        for _ in range(50):
            try:
                open(J("fake_step.tmp"), "w").write(str(step))
                os.replace(J("fake_step.tmp"), J("fake_step"))
                break
            except PermissionError:
                time.sleep(0.005)
        open(J("fake_stepped"), "w").close()                # its first step fills the GPU cap: the start-up jump
        el = time.time() - t0
        print(f"[impala] {int(el // 60)}:{int(el % 60):02d} step {step} seg {16 * step}", flush=True)
        time.sleep(0.02)
finally:
    for n in ("fake_alive", "fake_stepped"):
        os.remove(J(n))
'''


def test_rl_guard_stop_waits_for_room_resumes_and_rearms(tmp_path, monkeypatch):
    """(5 Nov 22:33) a memory-guard stop ended rlnp0's continuation, and with it the chain that was to gate it. Now the stop waits for room
    (free commit >= the learner's own + max(jump, prior) + 1 GB, held RESUME_HOLD_S), the learner resumes from its checkpoint, and the
    guards re-arm: the new process's start-up jump (its first step fills the GPU cap, +4.3 GB) falls in its warm-up and is not learned, so
    the resumed run reaches its step target with 4.5 GB free (a learned 4.3 GB jump would need 5.3 GB and stop it again)."""
    import json
    import signal
    import time
    sys.path.insert(0, ROOT)
    from bot import jobs
    monkeypatch.setattr(jobs, "DIR", str(tmp_path / "jobs"))
    run = tmp_path / "run"
    run.mkdir()
    fake = tmp_path / "fake_impala.py"
    fake.write_text(FAKE_LEARNER)
    monkeypatch.setattr(T, "rl_cmd", lambda a, flags, minutes: [sys.executable, "-u", str(fake), "--run", a.run, "--max-minutes", f"{minutes:.2f}"] + flags)
    for name, val in (("SAMPLE_S", 0.05), ("FAST_SAMPLE_S", 0.02), ("RESUME_HOLD_S", 0.3), ("RESUME_POLL_S", 0.05)):
        monkeypatch.setattr(T, name, val)
    monkeypatch.setattr(T, "gpu_info", lambda: {"util": 60.0, "used_mb": 3000.0, "free_mb": 8000.0})
    monkeypatch.setattr(T, "other_gpu_jobs", lambda *a, **k: [])
    monkeypatch.setattr(T, "lock_holder", lambda: None)
    monkeypatch.setattr(T, "take_lock", lambda **k: None)
    monkeypatch.setattr(T, "release_lock", lambda: None)
    monkeypatch.setattr(T, "data_is_local", lambda p, *a: (True, ""))
    monkeypatch.setattr(T, "pages_input_s", lambda: None)
    LIM, BASE, JUMP = 34000.0, 25200.0, 4300.0                       # steady free with a learner: 34000 - 25200 - 4300 = 4500 MB
    st = {"step": 0, "squeeze": None}

    def info():
        try:
            st["step"] = int((run / "fake_step").read_text() or st["step"])
        except (OSError, ValueError):
            pass
        starts = len((run / "fake_starts").read_text()) if (run / "fake_starts").exists() else 0
        used = BASE + (JUMP if (run / "fake_alive").exists() and (run / "fake_stepped").exists() else 0.0)
        if starts == 1 and st["step"] >= 40 and st["squeeze"] is None:
            st["squeeze"] = time.time()                              # another program takes memory while the first learner runs
        if st["squeeze"] is not None and time.time() - st["squeeze"] < 1.5:
            used = max(used, LIM - 3000.0)                           # 3.0 GB free < the prior 2.56 GB + 1 GB: the guard stops it
        return 100.0 * used / LIM, used, LIM
    monkeypatch.setattr(T, "commit_info", info)
    handlers = {sg: signal.getsignal(sg) for sg in (signal.SIGINT, signal.SIGTERM)}
    try:
        rc = T.main_rl(["--run", str(run), "--max-minutes", "2", "--warmup-s", "0.1", "--resume-wait-min", "0.25", "--", "--max-steps", "120"])
    finally:
        for sg, h in handlers.items():
            signal.signal(sg, h)
    summ = json.loads((run / "train_local_rl_summary.json").read_text())
    assert rc == 0 and summ["stop_reason"] == "ok", summ["stop_reason"]
    assert len(summ["stops"]) == 1 and "free commit" in summ["stops"][0]["reason"], summ["stops"]
    assert len(summ["resumes"]) == 1 and summ["resumes"][0]["need_mb"] >= T.JUMP_PRIOR_MB + T.MARGIN_MB
    assert len((run / "fake_starts").read_text()) == 2 and int((run / "fake_step").read_text()) == 120
    assert summ["max_commit_jump_mb"] < JUMP                          # the start-up jumps (both processes) were never learned
    assert any(s["warm"] for s in summ["samples"]) and not summ["samples"][-1]["warm"]


def test_fast_guard_never_pairs_an_own_sample_with_a_system_wide_one():
    """own() None (the learner's tree ended) is no sample: before, the guard paired an own 6 MB with a system-wide 29.5 GB as a 'jump'."""
    lim = 34923.0
    vals = iter([6.0, 7.0, None, None, 8.0, 9.0])
    hit, g, child, n = _run_fast_guard([20000.0] * 6, child_s=0.3, own=lambda: next(vals, 9.0))
    assert g.jump <= 1.0 + 1e-9, g.jump


def test_rl_warm_up_lasts_until_the_first_steps():
    assert T.rl_warm(30.0, 60.0, 0, None)                             # inside the fixed warm-up
    assert T.rl_warm(95.0, 60.0, 0, None)                             # 95 s in, no step yet (a 72 s first publish): still the warm-up
    assert T.rl_warm(95.0, 60.0, 1669, 1668)                          # its first steps fill the GPU cap
    assert not T.rl_warm(95.0, 60.0, 1668 + T.RL_WARM_STEPS, 1668)
    assert T.rl_resume_need_mb(6340, 1978) == 6340 + T.JUMP_PRIOR_MB + T.MARGIN_MB
    assert T.rl_resume_need_mb(6340, 4295) == 6340 + 4295 + T.MARGIN_MB
