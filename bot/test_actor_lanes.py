"""Guard (7 Nov): hosta's actors split over two lanes (own Wine prefix, X server, trainer dir), the other hosts stay on lane 0."""
import os
import shutil
import subprocess
import sys

import pytest

from bot import rl_actors as A

SH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "rl", "actor_task.sh")
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH, reason="no bash")


def _env(host, gm, tmp, lane=None):
    e = dict(os.environ, WARROOM_HOSTNAME=host, WARROOM_LANE_DIR=str(tmp), WARROOM_LANE_DRYRUN="1")
    e.pop("WARROOM_LANE", None)
    if lane is not None:
        e["WARROOM_LANE"] = str(lane)
    r = subprocess.run([BASH, SH, "R", "T", "S", str(gm), "easy", "64", "AD"], env=e, capture_output=True, text=True, timeout=60,
                       creationflags=0x08000000 if sys.platform == "win32" else 0)
    return dict(kv.split("=", 1) for kv in r.stdout.split())


def test_hosta_lane_alternates_and_is_stable(tmp_path):
    a = [_env("hosta", g, tmp_path)["LANE"] for g in range(10)]
    assert a == [str(g % 2) for g in range(10)]                       # tie: GM % 2
    assert a == [_env("hosta", g, tmp_path)["LANE"] for g in range(10)]


def test_lane1_has_own_prefix_display_trainer(tmp_path):
    e0, e1 = _env("hosta", 0, tmp_path), _env("hosta", 1, tmp_path)
    assert (e0["WINEPREFIX"], e0["DISPLAY"], e0["WARROOM_TRAINER"]) == ("/scratch/user/.wine_rl", ":76", "/scratch/user/rl/lean")
    assert (e1["WINEPREFIX"], e1["DISPLAY"], e1["WARROOM_TRAINER"]) == ("/scratch/user/.wine_rl2", ":77", "/scratch/user/rl/lean2")
    assert (e1["WINEPREFIX"], e1["DISPLAY"], e1["WARROOM_TRAINER"]) == (
        A.WINE1, f":{A.XDISP1}", A.RL_LEAN1) and e0["WARROOM_TRAINER"] == A.RL_LEAN


@pytest.mark.parametrize("host", ["hostc", "hostd", "hostb"])
def test_other_hosts_stay_on_lane0(host, tmp_path):
    for g in range(6):
        e = _env(host, g, tmp_path)
        assert e["LANE"] == "0" and e["DISPLAY"] == ":76" and e["WINEPREFIX"].endswith(".wine_rl")


def test_forced_lane(tmp_path):
    assert _env("hosta", 0, tmp_path, lane=1)["DISPLAY"] == ":77"


def test_live_count_rebalances(tmp_path):
    """Three live lane-0 games and one lane-1: the next game goes to lane 1 whatever its GM; dead markers are ignored."""
    script = (f'cd "{tmp_path.as_posix()}"; for i in 1 2 3; do sleep 30 & echo $! > p$i; touch "lane0.$!"; done; sleep 30 & touch "lane1.$!"; '
              f'K=$!; touch lane0.999999; echo ok')
    p = subprocess.Popen([BASH, "-c", script + "; wait"], stdout=subprocess.PIPE, text=True,
                         creationflags=0x08000000 if sys.platform == "win32" else 0)
    try:
        assert p.stdout.readline().strip() == "ok"
        assert {_env("hosta", g, tmp_path)["LANE"] for g in (0, 2, 4)} == {"1"}
        assert not os.path.exists(tmp_path / "lane0.999999")
    finally:
        p.kill()
        subprocess.run([BASH, "-c", "pkill -f 'sleep 30' || true"], creationflags=0x08000000 if sys.platform == "win32" else 0)


class _R:
    def __init__(self):
        self.scripts = {}

    def quick(self, h, script, t=0):
        self.scripts[h] = script
        return 0, "prep ok\nclean x: left[]"


def test_clean_kills_both_xvfb():
    r = _R()
    A.clean("n", ["hosta"], runner=r)
    s = r.scripts["hosta"]
    assert "xvfb76.pid" in s and "xvfb77.pid" in s and '"Xvfb :77"' in s


def test_lane1_prep_only_on_hosta(monkeypatch):
    from bot import v7_gate as V
    monkeypatch.setattr(V, "build_tree", lambda sha: ("f", "t", "b", "w"))
    monkeypatch.setattr(V, "push_tree", lambda *a: "/tree")
    monkeypatch.setattr(V, "plan_libs", lambda: {})
    r = _R()
    A.prep("n", ["hosta", "hostc"], runner=r)
    assert ".wine_rl2" in r.scripts["hosta"] and "Xvfb :77" in r.scripts["hosta"] and "rl/lean2" in r.scripts["hosta"]
    assert ".wine_rl2" not in r.scripts["hostc"] and ":77" not in r.scripts["hostc"] and "Xvfb :76" in r.scripts["hostc"]
    assert r.scripts["hosta"].count("Xvfb :76 -nolisten") == 1
