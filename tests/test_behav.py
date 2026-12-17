"""behav-1011: bot/behav.py (the compact per-game behaviour record) and tools/league/adapt_report.py.  Fakes only."""
import json
import os
import sys
from types import SimpleNamespace as NS

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "league"))
from bot import behav as BH  # noqa: E402
from bot import triggers as T  # noqa: E402
import adapt_report as AR  # noqa: E402

FIELDS = ["template", "relation", "x", "y", "built", "structure", "worker", "ghost", "cost"]
SCAL = ["money", "income", "power_made"]
NAMES = ["AmericaCommandCenter", "AmericaBarracks", "AmericaTankCrusader", "AmericaDozer", "ChinaBattleMaster", "ChinaStrategyCenter",
         "TechOilDerrick", "AmericaInfantryRanger", "ChinaRedGuard"]


def obs(t, ents, money=1000, income=50):
    # ent = (template, relation, x, y, built, structure, worker, ghost, cost)
    e = np.array(ents, dtype=np.float32).reshape(-1, len(FIELDS))
    return NS(header={"frame": int(t * 60), "n_entities": len(e)}, entities=e, scalars=np.array([money, income, 0], dtype=np.float32))


def tracker():
    return BH.BehavTracker(NAMES, FIELDS, SCAL, {"member": "m1", "family": "opus"})


MINE = [(0, 0, 0.1, 0.1, 1, 1, 0, 0, 2.0), (1, 0, 0.12, 0.1, 1, 1, 0, 0, 0.5), (3, 0, 0.11, 0.1, 1, 0, 1, 0, 0.1),
        (2, 0, 0.4, 0.4, 1, 0, 0, 0, 0.9), (2, 0, 0.88, 0.9, 1, 0, 0, 0, 0.9), (2, 0, 0.3, 0.3, 0.5, 0, 0, 0, 0.9)]
FOE = [(5, 2, 0.9, 0.9, 1, 1, 0, 0, 2.0), (4, 2, 0.6, 0.6, 1, 0, 0, 0, 0.8), (8, 2, 0.2, 0.2, 1, 0, 0, 1, 0.1)]


def test_sample_every_30s_and_counts():
    tr = tracker()
    for t in range(0, 100, 2):
        tr.update(obs(t, MINE + FOE), [])
    r = tr.finish()
    assert [s[0] for s in r["s"]] == [30.0, 60.0, 90.0] and r["dt"] == 30
    s = r["s"][0]
    cnt = dict(zip(r["tp"], s[1]))
    assert cnt["AmericaTankCrusader"] == 2 and cnt["AmericaCommandCenter"] == 1      # the 0.5-built tank is not counted
    assert s[2] == 1000 and s[3] == 50
    assert s[4] == 1800                       # army value: 2 tanks at cost 0.9 (workers and structures excluded)
    assert s[5] == 1                          # the tank at (0.88, 0.9) is in the enemy half, the others are not
    assert s[6] == 1                          # and it is the one near the enemy Strategy Center
    assert set(r["st"]) == {r["tp"].index("AmericaCommandCenter"), r["tp"].index("AmericaBarracks")}


def test_first_sighting_skips_ghosts_and_keeps_first_time():
    tr = tracker()
    tr.update(obs(10, MINE + FOE), [])
    tr.update(obs(50, MINE + FOE), [])
    r = tr.finish()
    assert r["seen"] == {"ChinaStrategyCenter": 10.0, "ChinaBattleMaster": 10.0}        # the ghost RedGuard is not "seen"
    tr.update(obs(70, MINE + FOE[:2] + [(8, 2, 0.2, 0.2, 1, 0, 0, 0, 0.1)]), [])
    assert tr.finish()["seen"]["ChinaRedGuard"] == 70.0


def test_cc_sold_and_push_and_never_raises():
    tr = tracker()
    tr.update(obs(5, MINE), [NS(type="sell", units=[0])])
    tr.update(NS(header={}, entities=None), None)
    trig = T.TrigTracker(NAMES, ["template", "relation", "x", "y", "built", "structure", "worker"])
    trig.push_t = 300.0
    r = tr.finish(trig, True, 612.34)
    assert r["ccs"] == 5.0 and r["push"] == 300.0 and r["won"] is True and r["len"] == 612.3 and r["opp"]["family"] == "opus"


def test_size_15_min_game_under_4kb():
    tr = tracker()
    rng = np.random.default_rng(0)
    for t in range(0, 900, 2):
        ents = [(int(rng.choice(4)), 0, float(rng.random()), float(rng.random()), 1, int(i % 3 == 0), 0, 0, 0.5) for i in range(60)]
        foe = [(int(rng.choice([4, 5, 8])), 2, float(rng.random()), float(rng.random()), 1, 0, 0, 0, 0.5) for _ in range(20)]
        tr.update(obs(t, ents + foe, money=int(rng.integers(0, 9000)), income=int(rng.integers(0, 900))), [])
    r = tr.finish(None, False, 900)
    n = len(json.dumps({"t": 1.1, "g": 1, "v": 5, **r}, separators=(",", ":")))
    print("record bytes", n)
    assert len(r["s"]) == 29 and n < 4096, n


# ---- adapt_report ----
def fake_game(rng, sight, with_effect):
    """A game with 30 s samples to 600 s; the opponent shows ChinaStrategyCenter at `sight` (None = never). Army value grows faster after it."""
    val, s = 0, []
    for t in [30.0 * i for i in range(1, 21)]:
        grow = 300 + int(rng.integers(-50, 50))
        if with_effect and sight is not None and sight <= t <= sight + 90:
            grow += 900
        val += grow
        s.append([t, [1], 0, 0, val, 0, 0])
    return {"opp": {"member": "m", "family": "opus"}, "s": s, "tp": ["AmericaTankCrusader"], "st": [],
            "seen": {} if sight is None else {"ChinaStrategyCenter": sight}, "push": None, "won": True, "len": 600.0}


def test_adapt_report_detects_synthetic_effect():
    rng = np.random.default_rng(1)
    items = {"strategy centre": "StrategyCenter"}
    rows = [fake_game(rng, float(rng.choice([180, 210, 240, 270])), True) for _ in range(40)] + [fake_game(rng, None, True) for _ in range(40)]
    out = AR.report(rows, items, n_boot=200, seed=0)
    r = out[0]
    assert r["family"] == "opus" and r["n_seen"] == 40 and r["n_unseen"] == 40
    d, lo, hi = r["army_value"]
    assert lo > 0 and 1200 < d < 2400, r["army_value"]
    nul = [fake_game(rng, float(rng.choice([180, 240])), False) for _ in range(40)] + [fake_game(rng, None, False) for _ in range(40)]
    null = AR.report(nul, items, n_boot=200, seed=0)[0]
    assert null["army_value"][1] < 0 < null["army_value"][2]
    assert "opus" in AR.table(out)
