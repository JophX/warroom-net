"""tools/pc_heavy.py (5 Nov): a full suite waits for a training's learner lock and never runs twice at once."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pc_heavy as H  # noqa: E402
from bot import learner_lock as LL  # noqa: E402


def test_training_lock_blocks_then_frees(tmp_path, monkeypatch):
    lock = tmp_path / "gpu_train.lock"
    monkeypatch.setenv("WARROOM_LEARNER_LOCK", str(lock))
    lock.write_text(json.dumps({"pid": os.getpid(), "ctime": LL._ctime(os.getpid()), "out": "x"}))      # a live holder (this process)
    why = H.wait_until_free(0.0, log=lambda *_: None)
    assert why and "learner lock" in why
    lock.unlink()
    assert H.wait_until_free(0.0, log=lambda *_: None) is None
    H.release_suite_lock()
    assert H.suite_holder() is None


def test_second_suite_is_refused_and_a_dead_owner_dropped(tmp_path, monkeypatch):
    monkeypatch.setenv("WARROOM_LEARNER_LOCK", str(tmp_path / "gpu_train.lock"))
    assert H.take_suite_lock()
    assert H.suite_holder()["pid"] == os.getpid()
    assert H.suite_holder() is not None and H.take_suite_lock() is False      # a live owner: a second suite is refused
    H.release_suite_lock()
    (tmp_path / "suite.lock").write_text(json.dumps({"pid": 99999999, "ctime": 1.0}))      # no such process
    assert H.take_suite_lock()
    H.release_suite_lock()
