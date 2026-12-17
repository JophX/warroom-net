"""5 Nov 00:36: train_ab_fp32_8, train_ab_bf16_8, train_p_fp32 and train_p_bf16 stayed on screen with growing ETAs after their runs ended
(written by a copy of bot/jobs.py without pid, judged only by 30 min of quiet); only train_ab_bf16_16 (pid 35116) was alive."""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import jobs


def rec(label, t, **kw):
    return dict({"label": label, "done": 100.0, "total": 360.0, "unit": "s", "started": t - 200, "done0": 0.0, "t": t}, **kw)


def test_four_stale_files_dropped_live_one_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DIR", str(tmp_path))
    now = time.time()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    import psutil
    me = psutil.Process().create_time()
    files = {
        "train_ab_fp32_8": rec("training ab_fp32_8", now - 400),                                  # old copy, no pid: quiet > 2 min
        "train_ab_bf16_8": rec("training ab_bf16_8", now - 900),
        "train_p_fp32": rec("training p_fp32", now - 1500, pid=dead.pid, pid_t=me - 50, host=jobs.HOST),   # owner dead
        "train_p_bf16": rec("training p_bf16", now - 30, pid=dead.pid, pid_t=me - 50, host=jobs.HOST),      # owner dead, even though fresh
        "train_ab_bf16_16": rec("training ab_bf16_16", now - 5, pid=os.getpid(), pid_t=round(me, 2), host=jobs.HOST),
    }
    for n, r in files.items():
        (tmp_path / (n + ".json")).write_text(json.dumps(r))
    kept = [r["name"] for r in jobs.live(now)]
    assert kept == ["train_ab_bf16_16"]
    assert sorted(f for f in os.listdir(tmp_path)) == ["train_ab_bf16_16.json"]            # the dead bars are deleted, not just hidden
    # a pid-less record that updated a minute ago is still shown
    (tmp_path / "x.json").write_text(json.dumps(rec("x", now - 60)))
    assert [r["name"] for r in jobs.live(now)] == ["train_ab_bf16_16", "x"]
