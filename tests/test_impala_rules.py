"""bot/impala.py: the learner's stop rules and the model registration of published versions, without a GPU or hosts (docs/RL_PIPELINE.md).

    python -m pytest tests/test_impala_rules.py
a. stop_rule: non-finite gradients in --stop-nonfinite steps in a row; a KL blow-up (the mean of the last 5 per-decision log pi - log pi_ref
   over --kl-stop); nothing below either, and 0 turns a rule off
b. register: the registry tool gets the published file, its name (<prefix>_s<steps>), the init model's file md5 as parent, kind
   intermediate; registered.jsonl gets the version, both md5s and the archive path; a failing tool is counted and logged, never raised
"""
import json
import os
import sys
from collections import Counter
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import impala as IM  # noqa: E402


def test_a_stop_rules():
    assert IM.stop_rule(0, [], 3, 0.5) == ""
    assert IM.stop_rule(2, [], 3, 0.5) == ""
    assert "non-finite" in IM.stop_rule(3, [], 3, 0.5)
    assert IM.stop_rule(10, [], 0, 0.5) == ""                     # off
    assert IM.stop_rule(0, [0.9] * 4, 3, 0.5) == ""              # fewer than 5 steps: no decision
    assert IM.stop_rule(0, [0.1, 0.2, 0.3, 0.4, 0.5], 3, 0.5) == ""
    assert "KL blow-up" in IM.stop_rule(0, [0.4, 0.5, 0.6, 0.7, 0.8], 3, 0.5)
    assert IM.stop_rule(0, [9.0] * 5, 3, 0.0) == ""              # off


def test_b_register(tmp_path):
    run = tmp_path / "rlrun"
    (run / "weights").mkdir(parents=True)
    w = run / "weights" / "abc123.pt"
    w.write_bytes(b"weights bytes")
    argv_file = tmp_path / "argv.json"
    tool = tmp_path / "fake_register.py"
    tool.write_text("import json, sys\n"
                    f"json.dump(sys.argv[1:], open({str(argv_file)!r}, 'w'))\n"
                    "print('registered'); sys.exit(0 if '--name' in sys.argv else 3)\n")
    logs = []
    a = NS(run=str(run), register_name="", register_tool=str(tool), register_archive="C:/WarRoomBot/models", lr=1e-5, value_lr=1e-4, kl=0.1,
           upgo=0.0, batch=16)
    me = NS(a=a, model_md5="ca10ce6003d41cfa85033d35f11abab4", c=Counter(), log=logs.append, reg_last=0, vlr_p=1e-4)
    rec = IM.Learner.register(me, {"v": 200, "md5": "abc123"})
    args = json.load(open(argv_file))
    assert args[0] == str(w) and args[args.index("--name") + 1] == "rl_rlrun_s200"
    assert args[args.index("--parent") + 1] == "ca10ce6003d41cfa85033d35f11abab4" and args[args.index("--kind") + 1] == "intermediate"
    assert "steps=200" in args[args.index("--recipe") + 1] and "lr=1e-05" in args[args.index("--recipe") + 1]
    fm = IM.file_md5(str(w))
    line = json.loads((run / "registered.jsonl").read_text().splitlines()[-1])
    assert line["v"] == 200 and line["md5"] == "abc123" and line["file_md5"] == fm and line["rc"] == 0
    assert line["archive"] == f"C:/WarRoomBot/models/rl_rlrun_s200__{fm[:8]}.pt" and rec == line
    assert me.reg_last == 200 and me.c["registered"] == 1
    tool.write_text("import sys; print('boom'); sys.exit(2)\n")
    rec2 = IM.Learner.register(me, {"v": 400, "md5": "abc123"})
    assert rec2["rc"] == 2 and me.c["register_failed"] == 1 and "boom" in rec2["out"] and "rc 2" in logs[-1]
    assert len((run / "registered.jsonl").read_text().splitlines()) == 2


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    test_a_stop_rules()
    test_b_register(Path(tempfile.mkdtemp()))
    print("ok")
