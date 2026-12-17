"""Unit test (no hosts, no games): a failing preflight makes start_roll*.sh exit non-zero without starting a game, writes the FAIL lines to the log and the
PREFLIGHT_REFUSED marker; RollPool.check_refusals() reads the marker, stops that host and raises when every host refused.   python tools/t_preflight_gate.py"""
import os, shutil, stat, subprocess, sys, tempfile, types
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
BASH = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"


def posix(p):
    p = os.path.abspath(p).replace("\\", "/")
    return "/" + p[0].lower() + p[2:] if p[1:2] == ":" else p


def script_test(name):
    d = tempfile.mkdtemp(prefix="pfgate_")
    tree, run, shim = (os.path.join(d, x) for x in ("tree", "run", "shim"))
    os.makedirs(os.path.join(tree, "bot")); os.makedirs(shim)
    shutil.copy(os.path.join(R, name), tree)
    for n, body in (("flock", "#!/bin/bash\nexit 0\n"),
                    ("fakepy", "#!/bin/bash\necho 'PASS data: ok'\necho 'FAIL engine: WarRoomTrainer_e1v.exe is not the play engine'\necho 'PREFLIGHT REFUSED (engine)'\nexit 78\n"),
                    ("wineserver", "#!/bin/bash\ntouch %s/GAME_STARTED\n" % posix(d))):
        with open(os.path.join(shim, n), "w", newline="\n") as f:
            f.write(body)
    env = dict(os.environ, PATH=posix(shim) + ":" + os.environ["PATH"], GPU_RUN=posix(run), WR_PY=posix(os.path.join(shim, "fakepy")), WR_TREE=posix(tree))
    r = subprocess.run([BASH, posix(os.path.join(tree, name))], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    mark = os.path.join(run, "roll", "PREFLIGHT_REFUSED")
    ok = (r.returncode == 78 and "PREFLIGHT REFUSED" in r.stdout and os.path.isfile(mark) and "FAIL engine" in open(mark).read()
          and "FAIL engine" in open(os.path.join(run, "preflight_fail.log")).read() and not os.path.exists(os.path.join(d, "GAME_STARTED"))
          and not os.path.exists(os.path.join(run, "roll", "runner.pid")))
    print(("PASS" if ok else "FAIL"), name, "rc", r.returncode, r.stdout[-200:].replace("\n", " | "), r.stderr[-200:])
    shutil.rmtree(d, ignore_errors=True)
    return ok


def pool_test():
    from bot import online as O, roll
    pool = roll.RollPool.__new__(roll.RollPool)
    hs = [types.SimpleNamespace(host_tag=t, remote="h" + t, remote_run="/scratch/r" + t) for t in ("", "s")]
    pool.hosts, pool.refused, pool.last_refusal_check = hs, {}, 0.0
    calls = []
    def fake_ssh(h, cmd, timeout=60):
        calls.append(h.host_tag)
        return "07:00:00 host x rc=78\nFAIL engine: wrong exe" if h.host_tag == "s" else ""
    O.ssh = fake_ssh
    pool.check_refusals(force=True)
    ok1 = list(pool.refused) == ["s"]
    launched = []
    O_ssh_orig = O.ssh
    O.ssh = lambda h, cmd, timeout=60: launched.append(h.host_tag) or ""
    pool.a = types.SimpleNamespace(minutes=40, level="x", hopeless=2)
    pool.it0 = 0
    for h in hs:
        h.slots, h.g_base, h.roll_flags, h.host_env, h.remote_play = 2, 0, "", "", "/p/start.sh"
    pool.ensure_runners()
    ok2 = launched == [""]      # the refused host is not started again
    O.ssh = lambda h, cmd, timeout=60: "FAIL x" 
    pool.last_refusal_check = 0.0
    try:
        pool.check_refusals(force=True); ok3 = False
    except RuntimeError as e:
        ok3 = "every roll host refused" in str(e)
    print(("PASS" if ok1 and ok2 and ok3 else "FAIL"), "RollPool.check_refusals", ok1, ok2, ok3)
    return ok1 and ok2 and ok3


if __name__ == "__main__":
    res = [script_test(n) for n in ("start_roll.sh", "start_roll_s.sh", "start_roll_x.sh")] + [pool_test()]
    sys.exit(0 if all(res) else 1)
