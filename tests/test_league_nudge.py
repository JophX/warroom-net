"""10 Nov nudge-1011: bot/league.py scripted_kwargs / scripted_seat for every family, and the generic delay (OpusBot.slow_layer, Latent). Pure."""
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import league as L  # noqa: E402


def mem(path, level, **kw):
    return dict({"name": f"{path}_L{level}", "path": "scripted:" + path, "role": "x", "group": "g", "level": level}, **kw)


def test_legacy_members_keep_their_meaning():
    assert L.scripted_kwargs(mem("opus", 5)) == {"takeover_model": None, "level": 5}
    assert L.scripted_kwargs(mem("superweapon", 3)) == {"takeover_model": None, "sw_level": 3}


def test_new_rungs():
    assert L.scripted_kwargs(mem("opus", 5.5, slow=4.0)) == {"takeover_model": None, "slow": 4.0}
    k = L.scripted_kwargs(mem("superweapon", 1.5, strategy=1, knobs={"bombard": True}, slow=0.0))
    assert k == {"takeover_model": None, "sw_level": 1, "knobs": {"bombard": True}, "slow": 0.0}
    k = L.scripted_kwargs(mem("superweapon", 1.75, strategy=2, slow=3.0))
    assert k["sw_level"] == 2 and k["slow"] == 3.0 and "knobs" not in k
    k = L.scripted_kwargs(mem("oilkiller", 4, slow=3.0))
    assert k == {"takeover_model": None, "slow": 3.0}


def test_every_family_constructs_with_slow():
    for name, (mod, cls, kw) in L.SCRIPTED_FAMILIES.items():
        C = getattr(importlib.import_module(mod), cls)
        b = C(spawn=1, slow=3.0, **({"takeover_model": None}))
        assert b.slow == 3.0, name
        b0 = C(spawn=1, takeover_model=None)
        assert not (b0.slow or 0) > 0 or name == "opus", name


def test_knobs_only_for_superweapon():
    try:
        L.scripted_kwargs(mem("opus", 5.5, slow=4.0, knobs={"fb": 2}))
        assert False
    except RuntimeError:
        pass


def test_delay_applies():
    from bot.scripted_opus import Latent, OpusBot
    slow, fast = OpusBot(spawn=1, slow=4.0, takeover_model=None), OpusBot(spawn=1, slow=0.5, takeover_model=None)
    assert slow.latency > fast.latency > 0 and slow.react > fast.react
    class W:
        t = 100.0
        def react_filter(self, seen, react): self.rf = react
    w = W()
    slow.cands = []
    slow.slow_layer(w)
    assert isinstance(slow.cands, Latent) and w.rf == slow.react
    slow.cands.append("order")              # an order wanted this instant is not sent until the latency has passed
    slow.ident = lambda c, w: c
    slow.cands.sort()
    assert list(slow.cands) == []
    w.t = 100.0 + slow.latency + 0.1
    slow.cands = []
    slow.slow_layer(w)
    slow.cands.append("order")
    slow.cands.sort()
    assert list(slow.cands) == ["order"]
    z = OpusBot(spawn=1, slow=0.0, takeover_model=None)
    z.cands = []
    z.slow_layer(W())
    assert type(z.cands) is list
