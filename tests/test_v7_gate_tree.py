"""The v7 gate's --tree and plan provenance (4 Nov): a tag is one setting (tree, plan on/off, tools, the libraries its games read, model),
checked before anything is pushed; the tree is the commit's bytes; the libraries the gate requires are the ones play reads."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import v7_gate as V  # noqa: E402

LIBS = {"plans.npz": ("p.npz", "a" * 32), "plans_net.npz": ("n.npz", "b" * 32), "plans_v7.npz": ("v.npz", "c" * 32)}


class Reached(Exception):
    pass


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def commit_where(has_all):
    """the newest commit before HEAD that has (has_all) or lacks (not has_all) every file the gate runs."""
    need = V.TREE_KEY + tuple(f"tools/gate/{f}" for f in V.GATE_TOOLS)
    head = git("rev-parse", "HEAD").decode().strip()
    for sha in git("rev-list", "--max-count=300", "HEAD").decode().split():
        if sha == head:
            continue
        ok = all(subprocess.run(["git", "-C", ROOT, "cat-file", "-e", f"{sha}:{k}"], capture_output=True).returncode == 0 for k in need)
        if ok == has_all:
            return sha
    pytest.skip("no such commit in the last 300")


@pytest.fixture
def gate(tmp_path, monkeypatch):
    """v7_gate with no ssh, its outputs and temp files under tmp_path; returns (make_model, tag dir, calls)."""
    monkeypatch.setattr(V, "WRB", str(tmp_path))
    monkeypatch.setattr(V.tempfile, "gettempdir", lambda: str(tmp_path))
    calls = {"push_tree": [], "push_tools": [], "play_level": []}

    def no_ssh(*a, **k):
        raise AssertionError(f"ssh before the gate reached play: {a[:2]}")

    def push_tree(hosts, full, tar, want):
        calls["push_tree"].append((hosts, full))
        return f"{V.TREES}/{full[:12]}"

    def push_tools(hosts, model, tag, src=V.TOOLS, libs=None):
        calls["push_tools"].append((hosts, src, sorted(libs)))
        return {"tools": V.tool_md5s(src), "plans": {k: m for k, (_, m) in libs.items()}, "plan_paths": {k: p for k, (p, _) in libs.items()},
                "model_md5": V.md5_local(model)}

    def play_level(hosts, tag, level, n, par, extra, env="", hg=V.HG):
        calls["play_level"].append({"extra": extra, "env": env, "hg": hg})
        raise Reached

    monkeypatch.setattr(V, "ssh", no_ssh)
    monkeypatch.setattr(V, "push_tree", push_tree)
    monkeypatch.setattr(V, "push_tools", push_tools)
    monkeypatch.setattr(V, "play_level", play_level)
    monkeypatch.setattr(V, "plan_libs", lambda: dict(LIBS))

    def make_model(z_rep=None):
        import torch
        p = tmp_path / f"m_{z_rep}.pt"
        torch.save({"cfg": {"z_rep": z_rep} if z_rep else {}}, p)
        return str(p)

    return make_model, tmp_path / "gate", calls


def run(model, tag, *extra):
    return V.main(["--model", model, "--tag", tag, "--stage", "play", "--games", "4", "--pl-games", "0", *extra])


def test_libs_used_is_play_library(tmp_path, monkeypatch):
    from bot import imitate as I
    lib = tmp_path / "plans_v7.npz"
    lib.write_bytes(b"x")
    monkeypatch.setattr(I, "PLANS_V7", str(lib))
    for z in (None, "fixed", "v2", "alphastar"):
        assert (I.play_library({"z_rep": z}) == I.PLANS_V7) == ("plans_v7.npz" in V.libs_used("on", z)), z
    assert V.libs_used("off", "v2") == () and V.libs_used("on", None) == ("plans.npz", "plans_net.npz")


def test_build_tree_is_the_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(V.tempfile, "gettempdir", lambda: str(tmp_path))
    full, tar, base, want = V.build_tree("HEAD")
    assert full == git("rev-parse", "HEAD").decode().strip()
    assert set(want) == set(V.TREE_KEY)
    for k, m in want.items():
        assert hashlib.md5(git("cat-file", "blob", f"{full}:{k}")).hexdigest() == m, k
        assert V.md5_local(os.path.join(base, k)) == m, k
    for f in V.GATE_TOOLS:
        assert os.path.isfile(os.path.join(base, "tools", "gate", f)), f
    assert os.path.isfile(os.path.join(base, ".complete"))
    with pytest.raises(RuntimeError, match="lacks"):           # a commit without the gate's code is refused, not half-run
        V.build_tree(commit_where(False))


def test_first_run_records_and_runs_the_tree(gate):
    make_model, out, calls = gate
    m = make_model()
    with pytest.raises(Reached):
        run(m, "t", "--tree", "HEAD")
    prov = json.load(open(out / "t" / "gate_provenance.json"))
    head = git("rev-parse", "HEAD").decode().strip()
    assert prov["tree"] == head and prov["plan"] == "on" and prov["plans_used"] == ["plans.npz", "plans_net.npz"]
    assert calls["push_tools"][0][1] == os.path.join(prov["tree_local"], "tools", "gate")      # the hosts get the commit's tools/gate
    pl = calls["play_level"][0]
    assert pl["env"] == f"GATE_TREE={V.TREES}/{head[:12]} WARROOM_PLAY_EXE=WarRoomTrainer_aggro6.exe " and pl["hg"] == f"bash {V.TREES}/{head[:12]}/tools/gate/host_gate.sh"
    assert "--no-plan" not in pl["extra"].split()                                             # plan on: refusal_count's default


def test_later_stage_keeps_the_tree_and_refuses_another(gate):
    make_model, out, calls = gate
    m = make_model()
    with pytest.raises(Reached):
        run(m, "t", "--tree", "HEAD")
    with pytest.raises(Reached):                       # no --tree: the tag's own
        run(m, "t")
    assert calls["play_level"][1]["hg"] == calls["play_level"][0]["hg"]
    n = len(calls["push_tools"])
    with pytest.raises(SystemExit, match="tree"):
        run(m, "t", "--tree", commit_where(True))
    with pytest.raises(SystemExit, match="plan"):
        run(m, "t", "--no-plan")
    assert len(calls["push_tools"]) == n and len(calls["push_tree"]) == 2          # refused before anything was pushed


def test_library_change_refuses_only_when_read(gate, monkeypatch):
    make_model, out, calls = gate
    fixed, v2 = make_model(), make_model("v2")
    with pytest.raises(Reached):
        run(fixed, "f")
    with pytest.raises(Reached):
        run(v2, "v")
    monkeypatch.setattr(V, "plan_libs", lambda: dict(LIBS, **{"plans_v7.npz": ("v.npz", "d" * 32)}))
    with pytest.raises(Reached):                       # a v6 model does not read plans_v7.npz
        run(fixed, "f")
    with pytest.raises(SystemExit, match="plans"):
        run(v2, "v")


def test_missing_library_refused_before_push(gate, monkeypatch):
    make_model, out, calls = gate
    monkeypatch.setattr(V, "plan_libs", lambda: {k: v for k, v in LIBS.items() if k != "plans_v7.npz"})
    with pytest.raises(SystemExit, match="plans_v7.npz"):
        run(make_model("alphastar"), "a")
    assert not calls["push_tools"]
    with pytest.raises(Reached):                       # without a plan nothing is read
        run(make_model("alphastar"), "a2", "--no-plan")
    assert "--no-plan" in calls["play_level"][-1]["extra"].split()


@pytest.mark.parametrize("free", [True, False])
def test_zdiag_gpu_only_while_generalsonline_closed(gate, monkeypatch, free):
    """plan_matters runs zdiag_eval on the PC GPU: never beside GeneralsOnline (the user's game and EAC); --stage measure runs it later."""
    make_model, out, calls = gate
    m, ran = make_model(), []
    monkeypatch.setattr(V, "pc_gpu_free", lambda: free)
    monkeypatch.setattr(V, "pull", lambda *a, **k: None)
    monkeypatch.setattr(V.subprocess, "run", lambda argv, *a, **k: ran.append(list(argv)))
    for f in ("pro_reference", "run_items", "ladder_items", "pro_length_items", "plan_matters", "carryover"):
        monkeypatch.setattr(V, f, lambda *a, **k: {})
    monkeypatch.setattr(V, "table", lambda r: "")
    V.main(["--model", m, "--tag", "z", "--stage", "measure", "--games", "4", "--pl-games", "0"])
    assert any("zdiag_eval.py" in " ".join(c) for c in ran) == free


def test_model_change_refused(gate):
    make_model, out, calls = gate
    m = make_model()
    with pytest.raises(Reached):
        run(m, "t")
    import torch
    torch.save({"cfg": {}, "other": 1}, m)
    with pytest.raises(SystemExit, match="model_md5"):
        run(m, "t")


def test_jobs_on_one_tree_share_one_push(monkeypatch):
    """5 Nov: 4 jobs on tree e7eefb7 each pushed it, one after another (150-170 s of setup each).  Now the first job pushes (host, tree) and
    the others wait on the same key lock and find it verified: one scp and one import check per host, however many jobs."""
    import threading
    import time
    present, log = {}, {"scp": 0, "import": 0}
    want = {"a.py": "1" * 32}

    def ssh(h, cmd, check=True, timeout=120):
        time.sleep(0.02)
        if "echo complete" in cmd:
            return "\n".join(f"{m}  {k}" for k, m in want.items()) + "\ncomplete" if present.get(h) else ""
        if "tar xf" in cmd:
            present[h] = True
        if "imports ok" in cmd:
            log["import"] += 1
            return "imports ok"
        return ""

    class R:
        returncode = 0

    def run(cmd, *a, **k):
        if cmd[0] == "scp":
            log["scp"] += 1
        return R()

    monkeypatch.setattr(V, "ssh", ssh)
    monkeypatch.setattr(V.subprocess, "run", run)
    monkeypatch.setattr(V, "TREE_KEY", ("a.py",))
    V.PUSHED.clear()
    hosts, errs = ["h1", "h2"], []

    def job():
        try:
            assert V.push_tree(hosts, "f" * 40, "t.tar", want).endswith("f" * 12)
        except Exception as e:      # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=job) for _ in range(4)]
    t0 = time.time()
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and log == {"scp": 2, "import": 2}, (errs, log)
    t1 = time.time()
    V.push_tree(hosts, "f" * 40, "t.tar", want)             # a fifth job: already verified, no ssh at all
    assert log == {"scp": 2, "import": 2} and time.time() - t1 < 0.05


def test_same_command_line_again_for_a_started_tag_keeps_its_saved_extra():
    """A daemon restart resubmits a job with its original argv; the tag's provenance holds the extra plus the adjudication arguments the first run added."""
    first = V.settle_extra("--units-decode any --move-bias 1.39", False, None, True)
    assert first.endswith(V.ADJ_ON)
    assert V.settle_extra("--units-decode any --move-bias 1.39", False, first, False) == first      # the same command again: the tag's own
    assert V.settle_extra("--units-decode any", False, first, False) == "--units-decode any"        # other settings stay other (refused later)
    assert V.settle_extra("", False, first, False) == ""


def test_fixed_n_summary_one_row_per_seed_by_host_rank():
    from bot import v7_gate as V
    rows = {"hosta": ['{"game": 0, "won": false, "length_s": 900, "sent": 5}', '{"game": 1, "won": true, "length_s": 900, "sent": 5}'],
            "hostc": ['{"game": 0, "won": true, "length_s": 900, "sent": 5}', '{"game": 2, "won": null, "length_s": 900, "sent": 5}',
                     '{"game": 3, "won": true, "length_s": 900, "sent": 5}', '{"game": 1, "won": true, "length_s": 0, "sent": 0}']}
    out = V.fixed_summary(["hosta", "hostc"], "t", "hard_nocheat+oil", 3, ssh_fn=lambda h, c: "\n".join(rows[h]))
    assert out.endswith("3 of 3 seeds, W/L/T 2/0/1"), out        # seed 0: hostc (rank 0) = win; seed 1: hosta; seed 2 tie; seed 3 out of range


def test_play_exe_env_names_aggro6_for_the_aggro_level_only():
    from bot import v7_gate as G, preflight as PF
    assert G.play_exe_env("hard_aggro") == f"WARROOM_PLAY_EXE={PF.AGGRO_ENGINE} "
    assert G.play_exe_env("hard_nocheat+oil") == f"WARROOM_PLAY_EXE={PF.AGGRO_ENGINE} "      # aggro6 is the default for every job
    assert G.play_exe_env("hard_nocheat+oil", PF.BTN2_ENGINE) == f"WARROOM_PLAY_EXE={PF.BTN2_ENGINE} "
    for bad in (("hard_aggro", PF.BTN2_ENGINE), ("hard_aggro", "evil.exe"), ("hard_nocheat+oil", "evil.exe")):
        try:
            G.play_exe_env(*bad)
            assert False, bad
        except SystemExit:
            pass


def test_play_exe_default_is_aggro6_but_an_old_tree_keeps_e1x(tmp_path):
    from bot import v7_gate as G, preflight as PF
    old = tmp_path / "tools" / "gate"
    old.mkdir(parents=True)
    (old / "host_gate.sh").write_text("exe=WarRoomTrainer_e1x.exe")
    assert G.play_exe_env("hard_nocheat+oil", "", str(tmp_path)) == ""
    (old / "host_gate.sh").write_text("WARROOM_TRAINER_EXE=${WARROOM_PLAY_EXE:-WarRoomTrainer_e1x.exe}")
    assert G.play_exe_env("hard_nocheat+oil", "", str(tmp_path)) == f"WARROOM_PLAY_EXE={PF.AGGRO_ENGINE} "
