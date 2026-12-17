"""tools/rl/rl_check.py with a fake dispatch daemon: the version checks of an RL run (docs/RL_PIPELINE.md, "Staged RL run").

    python -m pytest tests/test_rl_check.py
A version under the margin is a strike; a check at or over it resets the count; a check without a result (a failed job) keeps it; behind,
only the newest registered version is checked; the strike limit writes the run's STOP and its reason; a restarted checker keeps the count.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "rl"))
import rl_check as RC  # noqa: E402


def test_strikes_stop_and_restart(tmp_path):
    run = tmp_path / "rl1"
    run.mkdir()
    reg = run / "registered.jsonl"
    results, state, calls = {}, {}, []

    def addreg(v, rc=0):
        with open(reg, "a") as f:
            f.write(json.dumps({"v": v, "md5": f"m{v}", "name": f"rl_rl1_s{v}", "path": str(run / f"w{v}.pt"), "archive": "", "rc": rc}) + "\n")

    def call(cmd, **kw):
        calls.append((cmd, kw))
        if cmd == "submit":
            return {"ok": True, "job": "j" + kw["name"].rsplit("_s", 1)[1]}
        v = int(kw["job"][1:])
        return {"jobs": [{"state": state.get(v, "done"), "rc": 0, "result": results[v]}]}
    a = RC.build_parser().parse_args(["--run", str(run), "--tree", "abc123", "--poll-s", "0"])
    a.tag, a.state = "rl_rl1", "unused"
    logs = []
    ck = RC.Checker(a, call=call, log=logs.append, sleep=lambda s: None)
    assert ck.step() is None
    addreg(200)
    results[200] = "SPRT CONTINUE: W/L/T 4/8/0 of 12, LLR -1.20 in [-2.20, +2.20], H0 p=0.53 vs H1 p=0.68"
    r = ck.step()
    assert r["rate"] == round(4 / 12, 4) and r["under"] and ck.strikes == 1                     # 0.333 < 0.53 - 0.15
    argv = calls[0][1]["argv"]
    assert argv[argv.index("--tag") + 1] == "rl_rl1_s200" and argv[argv.index("--baseline") + 1] == "0.53"
    assert argv[argv.index("--sprt-cap") + 1] == "12" and argv[argv.index("--extra") + 1] == RC.PLAY and "--sprt" in argv
    assert argv[argv.index("--model") + 1] == str(run / "w200.pt") and argv[argv.index("--tree") + 1] == "abc123"
    addreg(400)
    results[400] = "SPRT CONTINUE: W/L/T 6/6/0 of 12, LLR +0.10"
    assert not ck.step()["under"] and ck.strikes == 0                                            # 0.5: reset
    addreg(600)
    results[600] = "SPRT FAIL: W/L/T 3/9/0 of 12"
    ck.step()
    assert ck.strikes == 1
    addreg(700, rc=2)                                                                            # a failed registration is not checked
    addreg(800)
    state[800] = "failed"
    results[800] = "job crashed"
    r = ck.step()
    assert r["rate"] is None and ck.strikes == 1                                                 # no result: no evidence, the count is kept
    addreg(900)
    addreg(1000)
    results[1000] = "SPRT FAIL: W/L/T 2/10/0 of 12"
    assert not (run / "STOP").exists()
    r = ck.step()
    assert r["v"] == 1000 and ck.skipped == 1 and ck.strikes == 2                               # behind: 900 skipped, 1000 checked
    assert (run / "STOP").exists() and "2 checks in a row" in (run / "STOP_REASON").read_text()
    rows = [json.loads(x) for x in open(run / "checks.jsonl")]
    assert [x["v"] for x in rows] == [200, 400, 600, 800, 1000] and [x["strikes"] for x in rows] == [1, 0, 1, 1, 2]
    ck2 = RC.Checker(a, call=call, log=logs.append, sleep=lambda s: None)
    assert ck2.strikes == 2 and ck2.checked >= {200, 400, 600, 800, 1000}
    assert ck2.run() == 0 and "STOP exists" in logs[-1]


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    test_strikes_stop_and_restart(Path(tempfile.mkdtemp()))
    print("ok")
