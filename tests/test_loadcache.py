"""The memory-mapped pack cache (bot/loadcache.py) must give Data and its batches bit for bit as the npz loader does.
Needs the real data folder and the v7 parent checkpoint (flags); skipped elsewhere."""
import glob
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.environ.get("WARROOM_TEST_DATA", r"C:\WarRoomBot\data\x_stage1_e1x\out")
CKPT = os.environ.get("WARROOM_TEST_CKPT", r"C:\WarRoomBot\checkpoints\v7\v7_s3w_last.pt")
pytestmark = pytest.mark.skipif(not (os.path.isdir(DATA) and os.path.isfile(CKPT)), reason="needs the real data and checkpoint")


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif hasattr(a, "shape"):
        a, b = np.asarray(a.cpu() if hasattr(a, "cpu") else a), np.asarray(b.cpu() if hasattr(b, "cpu") else b)
        assert a.dtype == b.dtype and a.shape == b.shape, path
        assert a.tobytes() == b.tobytes(), path
    else:
        assert a == b, path


def test_pack_data_and_batches_bit_identical(tmp_path, monkeypatch):
    import torch
    from bot import imitate as I
    cfg = torch.load(CKPT, map_location="cpu", weights_only=False)["cfg"]
    I.set_data_flags(cfg)
    monkeypatch.setattr(I, "LOAD_PROCS", 0)
    files = sorted(glob.glob(os.path.join(DATA, "*.npz")))[::900][:8]
    mk = lambda: I.Data(DATA, "cpu", files=files, split="train", maps=cfg["maps"], players=cfg.get("players") or [], seed=1)
    monkeypatch.delenv("WARROOM_LOAD_CACHE", raising=False)
    ref = mk()
    monkeypatch.setenv("WARROOM_LOAD_CACHE", str(tmp_path))
    miss = mk()                                  # decodes and writes the packs
    assert len(list(tmp_path.rglob("*.pack"))) == len(files)
    hit = mk()                                   # reads them back, memory-mapped
    for d in (miss, hit):
        _same(ref.host, d.host)
        _same(ref.t, d.t)
        _same(ref.zf, d.zf)
        _same(ref.file_rows, d.file_rows)
        _same(ref.meta, d.meta)
        _same(ref.dropped, d.dropped)
        _same(ref.z_bo, d.z_bo)
        _same(ref.z_cum, d.z_cum)
        _same(ref.train_idx, d.train_idx)
    sa = I.Streams(ref.file_rows, 4, 8, np.random.default_rng(3), z_drop=0.1)
    sb = I.Streams(hit.file_rows, 4, 8, np.random.default_rng(3), z_drop=0.1)
    for _ in range(12):
        ia, wa, ra, za, da = sa.next()
        ib, wb, rb, zb, db = sb.next()
        assert (ia == ib).all() and da == db
        if da:
            break
        _same(ref.batch(ia.flatten()), hit.batch(ib.flatten()))


def test_stale_source_is_a_miss(tmp_path):
    from bot import loadcache as L
    f = tmp_path / "a.npz"
    f.write_bytes(b"x")
    res = ({"a": np.arange(5)}, np.zeros(2), np.zeros(2), np.ones(3, bool), {"w": 1}, np.arange(3), 3, "g")
    p = str(tmp_path / "k" / "a.pack")
    L.write_pack(p, res, L.source_stamp(str(f)))
    assert L.read_pack(p, L.source_stamp(str(f))) is not None
    f.write_bytes(b"xy")
    assert L.read_pack(p, L.source_stamp(str(f))) is None
    assert L.read_pack(str(tmp_path / "none.pack")) is None


def test_bulk_on_gpu_batches_bit_identical(monkeypatch):
    """(4 Nov) the chunk's bulk arrays gathered on the card give the same batches as the pinned host gather. Takes > 1 GB commit: run it under tools/with_gpu_lock.py."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from bot import imitate as I
    cfg = torch.load(CKPT, map_location="cpu", weights_only=False)["cfg"]
    I.set_data_flags(cfg)
    monkeypatch.setattr(I, "LOAD_PROCS", 0)
    files = sorted(glob.glob(os.path.join(DATA, "*.npz")))[::900][:8]
    mk = lambda: I.Data(DATA, "cuda", files=files, split="train", maps=cfg["maps"], players=cfg.get("players") or [], seed=1)
    monkeypatch.setenv("WARROOM_BULK_ON_GPU", "0")
    host = mk()
    monkeypatch.setenv("WARROOM_BULK_ON_GPU", "1")
    dev = mk()
    assert dev.on_dev and not host.on_dev and not any(v.is_pinned() for v in dev.host.values())
    sa = I.Streams(host.file_rows, 4, 8, np.random.default_rng(3), z_drop=0.1)
    sb = I.Streams(dev.file_rows, 4, 8, np.random.default_rng(3), z_drop=0.1)
    for _ in range(12):
        ia, wa, ra, za, da = sa.next()
        ib, wb, rb, zb, db = sb.next()
        assert (ia == ib).all() and da == db
        if da:
            break
        _same(host.batch(ia.flatten()), dev.batch(ib.flatten()))
