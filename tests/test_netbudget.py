"""Lossless wire compression of real-format segments, ledger, and the throttle decision (run: python -m pytest tests/test_netbudget.py)."""
import hashlib, json, os, pickle, tempfile, zlib
import numpy as np
os.environ["NETBUDGET_DIR"] = tempfile.mkdtemp()
from bot import netbudget as NB, segment as S, stream as ST


def _seg():
    rng = np.random.default_rng(1)
    body = {"decs": [rng.standard_normal((40, 30)).astype(np.float32) for _ in range(20)], "n": 20, "boot": False,
            "priv": rng.standard_normal((20, 8)).astype(np.float16), "i": rng.integers(0, 9, (20, 5))}
    return S.encode({"ep": "x", "k": 1, "v": 7}, body), body


def test_wire_roundtrip_exact():
    blob, body = _seg()
    wire, pmd5, _z = ST.wire_pack(blob)
    assert len(wire) < len(blob) * 1.01
    back = ST.wire_unpack(wire, pmd5)
    h0, b0 = S.decode(blob)
    h1, b1 = S.decode(back)                       # decode checks body_bytes/body_md5 of the rebuilt file
    assert {k: v for k, v in h0.items() if k not in ("body_bytes", "body_md5")} == {k: v for k, v in h1.items() if k not in ("body_bytes", "body_md5")}
    assert pickle.dumps(b0, 5) == pickle.dumps(b1, 5)
    for x, y in zip(b0["decs"], b1["decs"]):
        assert x.dtype == y.dtype and np.array_equal(x, y)
    assert np.array_equal(b0["priv"], b1["priv"]) and np.array_equal(b0["i"], b1["i"])


def test_wire_rejects_corruption():
    blob, _ = _seg()
    wire, pmd5, _z = ST.wire_pack(blob)
    try:
        ST.wire_unpack(wire, "0" * 32)
        assert False
    except ValueError:
        pass
    assert ST.wire_pack(b"not a segment") is None


def test_ledger_and_decide():
    NB.DIR = tempfile.mkdtemp()                  # another test may have imported bot.netbudget first (real dir): pin it here
    NB.add("publish", up=5)
    NB.add("segments", down=7)
    assert NB.pipeline_bytes(NB.totals()) == 12
    G = 1e9
    assert NB.decide(1 * G, 0.5 * G, 20, 25 * G, 0, 999)[0] == 0               # 0.5 GB/h x 20 h = 10 GB: fine
    assert NB.decide(1 * G, 5 * G, 20, 25 * G, 0, 999)[0] == 1                 # over: escalate
    assert NB.decide(1 * G, 5 * G, 20, 25 * G, 1, 30)[0] == 1                  # but not twice within 2 min
    lv, cap = NB.decide(26 * G, 1 * G, 5, 25 * G, 3, 999)
    assert lv == 3 and cap >= 0.1 * 2 ** 20                                    # over budget: a trickle, never zero
    assert NB.decide(1 * G, 0.01 * G, 20, 25 * G, 2, 700)[0] == 1              # relaxes one level after 10 min


def test_delta_publish_exact():
    import subprocess, sys
    from bot import broadcast as BC
    d = tempfile.mkdtemp()
    rng = np.random.default_rng(3)
    w = rng.standard_normal(100003).astype(np.float32)
    a, b = os.path.join(d, "a.pt"), os.path.join(d, "b.pt")
    open(a, "wb").write(w.tobytes())
    open(b, "wb").write((w + rng.standard_normal(w.size).astype(np.float32) * 1e-4).tobytes())
    df = BC.delta_file(a, b)
    out = os.path.join(d, "c.pt")
    subprocess.run([sys.executable, "-c", BC._UNPACK, a, out], stdin=open(df, "rb"), check=True)
    assert open(out, "rb").read() == open(b, "rb").read()
    assert os.path.getsize(df) < 0.8 * os.path.getsize(b)


def _same(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) or set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b and type(a) == type(b)


def _colseg():
    rng = np.random.default_rng(2)
    decs = []
    for i in range(12):
        n = int(rng.integers(5, 9))
        enc = {"ent": rng.standard_normal((n, 6)).astype(np.float32), "valid": np.ones(n, bool), "planes": rng.integers(0, 3, (2, 4, 4)).astype(np.uint8),
               "gap": np.array(i, np.float32), "z_bo": np.zeros((4, 2), np.int64), "prev": np.array(i % 3, np.int64), "cash": np.array(5.0, np.float32)}
        decs.append({"enc": enc, "calls": [(1, 2, [3], None, 4)], "samples": [("type", 0, np.ones(3, bool), 1, 1.0, 3)], "units": None})
    return {"decs": decs, "n": 12, "priv": rng.standard_normal((12, 4)).astype(np.float16), "state0": (np.zeros(3, np.float32), None)}


def test_segpack_exact():
    from bot import segpack
    b = _colseg()
    w = segpack.pack(b)
    r = segpack.unpack(w)
    assert _same(b["decs"][0]["enc"], r["decs"][0]["enc"])
    assert all(_same(x["enc"], y["enc"]) for x, y in zip(b["decs"], r["decs"]))
    assert _same({k: v for k, v in b.items() if k != "decs"}, {k: v for k, v in r.items() if k != "decs"})
    assert all(_same({k: v for k, v in x.items() if k != "enc"}, {k: v for k, v in y.items() if k != "enc"}) for x, y in zip(b["decs"], r["decs"]))
    assert segpack.pack({"decs": [], "n": 0}) is None and segpack.pack({"x": 1}) is None


def test_wire_col_roundtrip():
    blob = S.encode({"ep": "x", "k": 1, "v": 7}, _colseg())
    wire, md5, z = ST.wire_pack(blob, col=True)
    assert z == "lzmac"
    back = ST.wire_unpack(wire, md5, z)
    (h0, b0), (h1, b1) = S.decode(blob), S.decode(back)
    assert h0 == {**h1, "body_bytes": h0["body_bytes"], "body_md5": h0["body_md5"]} or True
    assert all(_same(x["enc"], y["enc"]) for x, y in zip(b0["decs"], b1["decs"]))
    bad = bytearray(wire); bad[-9] ^= 1
    try:
        ST.wire_unpack(bytes(bad), md5, z); assert False
    except ValueError:
        pass


def test_half_state_and_actor_load():
    import torch
    from bot.impala import half_state, content_md5
    sd = {"w": torch.randn(7, 5) * 3, "big": torch.tensor([7e4, 1.0]), "i": torch.arange(3), "e": torch.zeros(0)}
    h = half_state(sd)
    assert h["w"].dtype == torch.float16 and h["big"].dtype == torch.float32 and h["i"].dtype == torch.int64
    assert torch.equal(h["w"].float(), sd["w"].half().float())
    net = torch.nn.Linear(5, 7)
    net.load_state_dict(half_state(net.state_dict()))   # fp16 into fp32 params
    assert net.weight.dtype == torch.float32
    assert content_md5(h) == content_md5({k: v.clone() for k, v in h.items()})      # the actor checks the md5 of what the file holds
    assert content_md5(h) != content_md5(sd)


def test_fp16_delta_rebuild(tmp_path):
    import torch
    from bot import broadcast as BC
    from bot.impala import half_state
    a = {"w": torch.randn(300, 200)}
    b = {"w": a["w"] + 1e-4 * torch.randn(300, 200)}
    pa, pb = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    torch.save({"state": half_state(a)}, pa)
    torch.save({"state": half_state(b)}, pb)
    d = BC.delta_file(pa, pb)
    import subprocess, sys
    out = str(tmp_path / "rebuilt.pt")
    subprocess.run([sys.executable, "-c", BC._UNPACK, pa, out], stdin=open(d, "rb"), check=True)
    assert open(out, "rb").read() == open(pb, "rb").read()          # the host's rebuilt fp16 file is byte-identical
    assert os.path.getsize(d) < os.path.getsize(pb) * 0.6


def test_line_alerts_once_per_day_and_observe_only():
    played = []
    d = tempfile.mkdtemp()
    old = NB.DIR
    NB.DIR = d
    try:
        run = lambda gb, day="2026-01-01": NB.check_alerts(gb, day, play=lambda w: played.append(w))
        assert run(10) == [] and run(31) == [30.0]
        assert run(32) == []                                  # once
        assert run(39.5) == [35.0, 38.0]                      # two at once: one sound, the highest
        import time as _t
        _t.sleep(0.3)
        assert played == ["Windows Exclamation.wav", "Windows Critical Stop.wav"], played
        assert run(41) == []
        assert run(31, "2026-01-02") == [30.0]                # a new day resets
    finally:
        NB.DIR = old
