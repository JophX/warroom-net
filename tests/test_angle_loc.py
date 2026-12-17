"""(4 Nov) angle_loc guard: a construct's rotation is drawn AFTER its click and reads where the click is (imitate.Net.angle_at,
Policy._click_then_angle; the AlphaStar order, each head reading the embedding of the choices drawn before it).

1. An old cfg (no angle_loc) builds the old net and the old outputs; angle_loc without angle_bins / v2 is refused.
2. Warm start: an angle_loc net given its parent's weights gives the parent's outputs exactly (the last layer of the point's
   embedding starts at zero), at any point.
3. heads(point=) and angle_from(point_features) agree, and once trained the rotation depends on the point (only the rotation).
4. point_features reads the point's own cell: the map features there, the entities there (as the location head's scatter),
   and the point's Fourier features (as the encoder's).
5. The rotation's loss rows: an angle_loc model needs the label's click.
6. Play and replay (online.Scored) take the same path through _click_then_angle: same draws, same log-probability, the trace read
   to its end; with other weights the same draws too (the click the rotation read, the placement outcomes and the angle offset
   come from the trace), for the placement rules on, off, nothing legal, and only exact cell / bin centres legal (the fallback).
7. angle_at_points (one state, many points) is angle_at at each point.
8. The cell is drawn from the joint p(cell) p(rotation | cell) restricted to the legal (cell, bin) pairs: its logits are p(cell)
   times the mass of the rotations legal there (analytically), and the play path's cells follow that distribution (drawn), which
   the old draw among all cells where any bin is legal does not (4 Nov live games: Strategy Center L -45 share 0.48 v 0.67).

Run: python -m pytest tests/test_angle_loc.py -q
"""
import copy
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import imitate as I  # noqa: E402
from bot import online as O  # noqa: E402

KW = dict(n_tmpl=12, n_upg=5, d=32, layers=1, heads=4, angle_bins=16, v2=True, loc_margin=0.05, offset=True, coord=True)
C = I.OT["construct"]
STEP = 2 * math.pi / KW["angle_bins"]


def inputs(seed: int, B: int = 3, L: int = 6):
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(B, KW["d"], generator=g)
    ents = torch.randn(B, L, KW["d"], generator=g)
    m = torch.randn(B, 64, I.MAP_GRID, I.MAP_GRID, generator=g)
    xy = torch.rand(B, L, 2, generator=g)
    valid = torch.ones(B, L, dtype=torch.bool)
    typ = torch.full((B,), C, dtype=torch.long)
    tmpl = torch.arange(B) % KW["n_tmpl"] + 1
    return c, ents, m, xy, valid, typ, tmpl, torch.zeros(B, L)


def trained(net, seed: int = 0):
    """The point's embedding as after training (its last layer no longer zero)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.angle_loc_in.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    return net


def test_old_cfg_builds_the_old_net():
    torch.manual_seed(0)
    net = I.Net(**KW).eval()
    assert net.angle_loc is False and not hasattr(net, "angle_loc_in")
    a = inputs(0)
    with torch.no_grad():
        out = net.heads(*a)
        want = net.angle_head(out["ctx_units"])
    assert "ctx_angle" not in out
    assert torch.equal(out["angle"], want[:, :KW["angle_bins"]])
    assert torch.equal(out["angle_off"], 0.5 * torch.tanh(want[:, KW["angle_bins"]:]))
    with pytest.raises(ValueError):
        I.Net(**{**KW, "angle_bins": 0}, angle_loc=True)
    with pytest.raises(ValueError):
        I.Net(**{**KW, "v2": False}, angle_loc=True)


def test_warm_start_from_the_parent_is_the_parent():
    torch.manual_seed(0)
    old = I.Net(**KW).eval()
    new = I.Net(**KW, angle_loc=True).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(k.startswith("angle_loc_in.") for k in missing), missing
    a = inputs(1)
    c, ents, m, xy, valid = a[:5]
    with torch.no_grad():
        o_old = old.heads(*a)
        o_new = new.heads(*a, point=torch.rand(3, 2))
        o_none = new.heads(*a)
        al, ao = new.angle_at(o_none["ctx_angle"], m, ents, xy, valid, torch.rand(3, 2) * 1.1 - 0.05)
    for k, v in o_old.items():
        assert torch.equal(v, o_new[k]), k
    assert set(o_new) - set(o_old) == {"ctx_angle"}
    assert "angle" not in o_none and "angle_off" not in o_none
    assert torch.equal(al, o_old["angle"]) and torch.equal(ao, o_old["angle_off"])


def test_the_rotation_reads_the_point_and_nothing_else_does():
    torch.manual_seed(0)
    net = trained(I.Net(**KW, angle_loc=True).eval())
    a = inputs(2)
    c, ents, m, xy, valid = a[:5]
    p = torch.rand(3, 2)
    q = (p + 0.37) % 1.0
    with torch.no_grad():
        out = net.heads(*a, point=p)
        out_q = net.heads(*a, point=q)
        al, ao = net.angle_from(out["ctx_angle"], net.point_features(m, ents, xy, valid, p))
    assert torch.allclose(out["angle"], al) and torch.allclose(out["angle_off"], ao)
    assert not torch.allclose(out["angle"], out_q["angle"])
    for k, v in out.items():
        if k not in ("angle", "angle_off"):
            assert torch.equal(v, out_q[k]), k


def test_point_features_read_the_cell():
    torch.manual_seed(0)
    net = I.Net(**KW, angle_loc=True).eval()
    c, ents, m, _, _ = inputs(3, B=1, L=5)[:5]
    # cell (x 9, y 22) of the 32 x 32 map grid: x in [0.28125, 0.3125), y in [0.6875, 0.71875)
    xy = torch.tensor([[[0.30, 0.70], [0.31, 0.71], [0.30, 0.70], [0.50, 0.50], [0.305, 0.69]]])
    valid = torch.tensor([[True, True, False, True, True]])
    p = torch.tensor([[0.305, 0.705]])
    with torch.no_grad():
        pf = net.point_features(m, ents, xy, valid, p)
        four = torch.cat([torch.sin(p[..., :, None] * net.freq), torch.cos(p[..., :, None] * net.freq)], -1).flatten(-2)
        here = net.ent_to_map(ents[0, [0, 1, 4]]).sum(0)
        scat = net.scatter_entities(ents, xy, valid)[0, :, 22, 9]
    assert pf.shape == (1, 32 + 64 + 32)
    assert torch.allclose(pf[:, :32], four)
    assert torch.equal(pf[0, 32:96], m[0, :, 22, 9])
    assert torch.allclose(pf[0, 96:], here, atol=1e-6)
    assert torch.allclose(pf[0, 96:], scat, atol=1e-6)


def test_loss_rows_need_the_click():
    old, new = I.Net(**KW), I.Net(**KW, angle_loc=True)
    typ = torch.tensor([C, C, C, I.OT["noop"]])
    b = {"tmpl": torch.tensor([2, 2, -1, 2]), "x": torch.tensor([0.4, -1.0, 0.4, 0.4]), "y": torch.tensor([0.5, -1.0, 0.5, 0.5])}
    assert I.angle_rows(old, b, typ).tolist() == [True, True, False, False]
    assert I.angle_rows(new, b, typ).tolist() == [True, False, False, False]
    assert I.label_point(old, b) is None
    assert torch.equal(I.label_point(new, b), torch.stack([b["x"], b["y"]], 1))


# ---------------------------------------------------------------- play and replay

def centres(mg: float):
    """The cell centres exactly as Policy._angle_bins_legal computes them."""
    c = np.arange(I.LOC_GRID * I.LOC_GRID)
    return (np.clip(((c % I.LOC_GRID) + 0.5) / I.LOC_GRID * (1 + 2 * mg) - mg, 0.0, 1.0),
            np.clip(((c // I.LOC_GRID) + 0.5) / I.LOC_GRID * (1 + 2 * mg) - mg, 0.0, 1.0))      # clamped into the map (4 Nov)


def place_rules(kind: str, bins=(0, 4, 12), xmax: float = 0.6):
    """Stand-ins for place_rules.Legal (obs, tmpl, angle, xs, ys) -> bool array.
    half: legal left of xmax at the allowed bins, and only in the right half of a cell (half the drawn clicks fail).
    exact: legal only at an exact cell centre left of xmax and an exact bin centre (every drawn click fails: the fallback).
    none: nothing legal anywhere."""
    mg = KW["loc_margin"]
    cx, cy = centres(mg)
    exact = set(zip(cx.tolist(), cy.tolist()))

    def place(obs, tmpl, angle, xs, ys):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if kind == "none":
            return np.zeros(len(xs), bool)
        if kind == "exact":
            on_bin = any(angle == I.bin_angle(j) for j in bins)
            at = np.array([(x, y) in exact for x, y in zip(xs.tolist(), ys.tolist())], bool)
            return at & (xs < xmax) & on_bin
        k = int(round(angle / STEP)) % KW["angle_bins"]
        gx = (xs + mg) / (1 + 2 * mg) * I.LOC_GRID
        return (xs < xmax) & (k in bins) & (gx - np.floor(gx) >= 0.5 - 1e-9)
    return place


def scored(net, place, trace=None, seed: int = 0):
    p = object.__new__(O.Scored)
    p.net, p.dev, p.temp, p.min_p, p.explain, p.last = net, "cpu", 1.0, 0.0, False, {}
    p.gen = torch.Generator().manual_seed(seed)
    p.place = place
    p.begin(trace)
    return p


def construct(p, net, a, tmpl: int = 3, points: list | None = None):
    c, ents, m, xy, valid = (t[:1] for t in a[:5])
    if points is not None:
        f = net.angle_at
        net.angle_at = lambda *x: (points.append(tuple(float(v) for v in x[5][0])), f(*x))[1]
    try:
        with torch.no_grad():
            out = net.heads(c, ents, m, xy, valid, a[5][:1], torch.tensor([tmpl]), a[7][:1])
            return p._click_then_angle(None, out, (ents, m, xy, valid), net, tmpl)
    finally:
        if points is not None:
            del net.angle_at


@pytest.mark.parametrize("kind", ["half", "exact", "off", "none"])
@pytest.mark.parametrize("seed", range(6))
def test_play_and_replay_take_the_same_path(kind, seed):
    torch.manual_seed(seed)
    net = trained(I.Net(**KW, angle_loc=True).eval(), seed)
    other = copy.deepcopy(net)
    with torch.no_grad():
        for q in other.parameters():
            if q.requires_grad:
                q.add_(torch.randn_like(q) * 0.05)
    place = None if kind == "off" else place_rules(kind)
    a = inputs(10 + seed)
    tmpl = 3
    played_at = []
    p = scored(net, place, seed=seed)
    cell, sub, off, ang, a_off = got = construct(p, net, a, tmpl, played_at)
    trace, lp = list(p.trace), float(p.lp)
    assert 0 <= cell < I.LOC_GRID ** 2 and 0 <= sub < I.LOC_SUB ** 2 and 0 <= ang < KW["angle_bins"]
    assert played_at and math.isfinite(lp) and lp > -1e3
    if kind in ("half", "exact"):
        o = I.make_order(C, [], tmpl, -1, cell, ang, 0, sub=sub, margin=KW["loc_margin"], off=off, angle_off=a_off)
        assert place(None, tmpl, I.bin_angle(ang, a_off), [o.x], [o.y])[0], "the click and rotation played must be legal"
        assert any(type(t) is bool for t in trace)
    if kind == "exact":
        assert (sub, off, a_off) == ((I.LOC_SUB // 2) * I.LOC_SUB + I.LOC_SUB // 2, (-0.5, -0.5), 0.0)
    if kind in ("off", "none"):
        assert not any(type(t) is bool for t in trace) and len(played_at) == 1

    # the same weights: the same draws and log-probability, the trace read to its end
    r = scored(net, place, trace=trace)
    assert construct(r, net, a, tmpl) == got
    assert next(r.replay, None) is None and r.trace == trace
    assert abs(float(r.lp) - lp) < 1e-5

    # other weights (a learner's newer ones): the same draws; the rotation read where it was played
    replayed_at = []
    r2 = scored(other, place, trace=trace)
    g2 = construct(r2, other, a, tmpl, replayed_at)
    assert (g2[0], g2[1], g2[3]) == (cell, sub, ang)
    if kind in ("half", "exact"):
        assert g2[4] == a_off
    assert next(r2.replay, None) is None
    assert replayed_at == played_at
    assert math.isfinite(float(r2.lp)) and float(r2.lp) > -1e3 and abs(float(r2.lp) - lp) > 1e-6


def test_angle_at_points_is_angle_at():
    torch.manual_seed(0)
    net = trained(I.Net(**KW, angle_loc=True).eval())
    c, ents, m, xy, valid = inputs(20, B=1, L=8)[:5]
    valid[0, 3] = False
    g = torch.Generator().manual_seed(1)
    # on the entities (their own map cell: the entity sum, the invalid one left out), next to them, anywhere, past the edges
    pts = torch.cat([xy[0], xy[0] + (torch.rand(8, 2, generator=g) - 0.5) / I.MAP_GRID, torch.rand(24, 2, generator=g) * 1.2 - 0.1])
    with torch.no_grad():
        out = net.heads(c, ents, m, xy, valid, torch.tensor([C]), torch.tensor([3]), torch.zeros(1, 8))
        al, ao = net.angle_at_points(out["ctx_angle"], m, ents, xy, valid, pts)
        for i in range(len(pts)):
            a1, o1 = net.angle_at(out["ctx_angle"], m, ents, xy, valid, pts[i:i + 1])
            assert torch.allclose(al[i], a1[0], atol=1e-5) and torch.allclose(ao[i], o1[0], atol=1e-5), i


def cell_rules(allowed: dict):
    """place_rules stand-in: legal iff the point's cell is in `allowed` and the angle's bin is among its bins. Anywhere in a
    cell is that cell, so the exact test passes whenever the cell centre does (no redraws: the draw is the cell's draw)."""
    mg, G = KW["loc_margin"], I.LOC_GRID
    tab = np.zeros((KW["angle_bins"], G * G), bool)
    for cell, ks in allowed.items():
        tab[sorted(ks), cell] = True

    def place(obs, tmpl, angle, xs, ys):
        gx = np.floor((np.asarray(xs, float) + mg) / (1 + 2 * mg) * G).astype(int)
        gy = np.floor((np.asarray(ys, float) + mg) / (1 + 2 * mg) * G).astype(int)
        inside = (gx >= 0) & (gx < G) & (gy >= 0) & (gy < G)
        return inside & tab[int(round(angle / STEP)) % KW["angle_bins"], np.where(inside, gy * G + gx, 0)]
    return place


def test_cells_drawn_by_their_legal_rotation_mass():
    torch.manual_seed(3)
    net = trained(I.Net(**KW, angle_loc=True).eval(), 3)
    a = inputs(30)
    c, ents, m, xy, valid = (t[:1] for t in a[:5])
    tmpl, T = 3, 1.0
    with torch.no_grad():
        out = net.heads(c, ents, m, xy, valid, a[5][:1], torch.tensor([tmpl]), a[7][:1])
    ll = out["loc"][0].float()
    cx, cy = centres(KW["loc_margin"])
    cells = [int(i) for i in torch.topk(ll, 6).indices]          # the six likeliest cells, so they are drawn often enough
    with torch.no_grad():
        pk = [torch.softmax(net.angle_at(out["ctx_angle"], m, ents, xy, valid, torch.tensor([[cx[i], cy[i]]], dtype=torch.float32))[0][0] / T, -1)
              for i in cells]
    # the likeliest cells allow only their least likely bin; the others their likeliest two
    allowed = {i: ({int(p.argmin())} if j < 3 else set(int(v) for v in torch.topk(p, 2).indices)) for j, (i, p) in enumerate(zip(cells, pk))}
    place = cell_rules(allowed)
    pc = torch.softmax(ll[cells] / T, -1)
    mass = torch.stack([p[list(allowed[i])].sum() for i, p in zip(cells, pk)])
    want = (pc * mass / (pc * mass).sum()).numpy()
    old = pc.numpy()                                             # the 9a811a4 draw: p(cell) among cells where any bin passes

    p = scored(net, place)
    p.temp = T
    per_bin = p._angle_bins_legal(None, net, tmpl)
    assert per_bin is not None and set(np.flatnonzero(per_bin.any(0)).tolist()) == set(cells)
    with torch.no_grad():
        w = p._cells_by_rotation_mass(out, (ents, m, xy, valid), net, per_bin, ll)
    got = torch.softmax(w / T, -1)
    assert np.allclose(got[cells].numpy(), want, atol=1e-5), (got[cells].numpy(), want)
    elsewhere = torch.ones_like(got, dtype=torch.bool)
    elsewhere[cells] = False
    assert float(got[elsewhere].max()) < 1e-12

    # the play path (the same outputs; one generator per draw): its cells follow the restricted joint, every rotation passes
    n = 3000
    drawn = np.zeros(len(cells))
    for s in range(n):
        q = scored(net, place, seed=1000 + s)
        with torch.no_grad():
            cell, sub, off, ang, a_off = q._click_then_angle(None, out, (ents, m, xy, valid), net, tmpl)
        assert ang in allowed[cell] and sum(type(t) is bool for t in q.trace) == 1, "the first click passes: no redraw"
        drawn[cells.index(cell)] += 1
    tv = 0.5 * np.abs(drawn / n - want).sum()
    assert tv < 0.04, (drawn / n, want)
    assert 0.5 * np.abs(old - want).sum() > 0.15, "the test must tell the restricted joint from the old draw"
