"""(3 Nov) The button-state input (Net btn, bot/buttons.py) and the player's view (VIEW_MASK: view_file, view_observation):
training (an extracted file: _file_parts, Data) and play (a live observation: observation_batch, Policy) must give the net
the same arrays from the same engine output.
Run: python tests/test_btn_view_3nov.py (or pytest). Real-data checks skip when the data is absent. WARROOM_X_E1X: a folder of
e1x extractions (npz btn_* and the <gid>_<slot>.buttons.jsonl.gz sidecar)."""
import gzip
import io
import json
import os
import struct
import sys
import tempfile
from types import SimpleNamespace as NS

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B  # noqa: E402
from bot import buttons  # noqa: E402
from bot import imitate as I  # noqa: E402
from bot import obs_spec as S  # noqa: E402

torch.set_num_threads(1)
X_E1X = os.environ.get("WARROOM_X_E1X", r"C:\WarRoomBot\data\x_stage23_e1x\out")
GAME = "3939234_1"
E = S.ENTITY.index
NT, NU = I.vocab_sizes()
NS_ = len(buttons.STATES)
GH = S.SCALAR.index("ghosts")
# real checkpoints whose first layer glob_layout must account for (skipped when absent)
CKPTS = [r"C:\WarRoomBot\models\uvu_a\pass_18.pt", r"C:\WarRoomBot\v10games\p18\in\pass_18.pt",
         r"C:\WarRoomBot\models\v10_uvu2_best.pt", r"C:\WarRoomBot\models\v10d_3oils_best.pt",
         r"C:\WarRoomBot\models\v9c_cxn_3p_best.pt", r"C:\WarRoomBot\models\v8_uvu_6p_best.pt",
         r"C:\WarRoomBot\models\v7_bc6_3p_best.pt", r"C:\WarRoomBot\models\v8\best.pt"]


# ---------------------------------------------------------------- helpers
def slot_obs(frame: int, line, tag: bool = True) -> B.Observation:
    """An observation as the bridge reads it from a trainer's slot: the header, and the button line at OFF_BUTTONS."""
    buf = bytearray(S.SLOT_BYTES)
    h = {n: 0 for n in B.HEADER_NAMES}
    h.update(magic=S.MAGIC, frame=frame, reserved1=S.BTN_TAG if tag else 0)
    struct.pack_into(B.HEADER_FMT, buf, 0, *[h[n] for n in B.HEADER_NAMES])
    if line is not None:
        raw = line.encode("utf-8")
        struct.pack_into("<I", buf, S.OFF_BUTTONS, len(raw))
        buf[S.OFF_BUTTONS + 4:S.OFF_BUTTONS + 4 + len(raw)] = raw
    return B.parse_slot(buf, dict(zip(B.HEADER_NAMES, struct.unpack_from(B.HEADER_FMT, buf, 0))))


def sidecar_lines(path: str) -> dict:
    """<gid>_<slot>.buttons.jsonl.gz -> {frame: the line's text}; a frame's last line wins, as buttons.load reads it."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out[buttons.parse_line(ln)[0]] = ln.rstrip("\r\n")
    return out


def row(tmpl, rel, ghost=0, structure=0, x=0.5, y=0.5):
    r = np.zeros(S.ENTITY_FLOATS, np.float32)
    r[[E("template"), E("relation"), E("ghost"), E("structure"), E("x"), E("y"), E("built"), E("hp")]] = \
        [tmpl, rel, ghost, structure, x, y, 1, 1]
    return r


# decision 0 of the synthetic game: rows 2 (an enemy unit remembered under fog) and 4 (a moving neutral under fog) are not on
# a player's screen; row 5 (an enemy building remembered under fog) is
ROWS0 = [row(10, 0), row(11, 0, structure=1), row(20, 2, ghost=1), row(21, 2), row(30, 3, ghost=1), row(22, 2, ghost=1, structure=1)]
IDS0 = [101, 102, 201, 202, 301, 203]
ROWS1 = [row(10, 0), row(20, 2, ghost=1), row(22, 2, ghost=1, structure=1), row(21, 2)]
IDS1 = [101, 201, 203, 202]
AO = I.OT["attack_object"]


def syn_file():
    """Two decisions as extraction writes them (np.load of an npz), with every row pointer the view renumbers."""
    q = np.zeros((2, S.MAX_QUEUE, S.QUEUE_FIELDS), np.float32)
    q[0, 0] = [1, 10, 1, 0.5]                                   # a unit made by row 1
    units = np.full((2, S.MAX_UNITS), -1, np.int64)
    units[:, 0] = 0
    bb = np.full((2, S.MAX_BUILDABLE), -1, np.int32)
    bb[0, 0] = 1
    sc = np.zeros((2, S.SCALARS), np.float32)
    sc[:, GH] = 2                                               # the engine counts both remembered enemy rows
    ent = np.stack(ROWS0 + ROWS1)
    a = dict(type=np.array([AO, AO]), ent=ent.astype(np.float16), ent_n=np.array([6, 4]), ids=np.array(IDS0 + IDS1, np.uint32),
             unit_mask=np.array([1, 1, 0, 0, 0, 0, 1, 0, 0, 0], np.uint8), ent_tmpl=ent[:, E("template")].astype(np.int16),
             units=units, target=np.array([5, 1]), sel=np.array([0, 0], np.int16), sel_n=np.array([1, 1]),
             buildable_by=bb, queue=q, scalars=sc)
    mem = io.BytesIO()
    np.savez(mem, **a)
    mem.seek(0)
    return np.load(mem)


def syn_obs(line=None) -> B.Observation:
    """Decision 0 of syn_file as the bridge hands it to play, with the engine's legal and pair blocks."""
    n = len(ROWS0)
    q = np.zeros((S.MAX_QUEUE, S.QUEUE_FIELDS), np.float32)
    q[0] = [1, 10, 1, 0.5]
    sc = np.zeros(S.SCALARS, np.float32)
    sc[GH] = 2
    bit = np.uint64(1) << np.uint64(AO)
    lo = np.zeros(n, np.uint64)
    lo[0] = bit
    lt = np.zeros(n, np.uint64)
    lt[[2, 3, 5]] = bit
    pr = np.full(B.PAIR_ACTORS, 0xFFFF, np.uint16)
    pr[0] = 0                                                   # actor 0 is row 0
    kt = np.zeros(B.PAIR_KINDS, np.uint8)
    kt[0] = AO
    kp = np.full(B.PAIR_KINDS, -1, np.int16)
    pb = np.zeros((B.PAIR_KINDS, B.PAIR_ACTORS, B.PAIR_WORDS), np.uint64)
    for t in (2, 3, 5):                                         # actor 0 may attack rows 2, 3 and 5
        pb[0, 0, t >> 6] |= np.uint64(1) << np.uint64(t & 63)
    return B.Observation(
        header={"frame": 100, "n_entities": n, "reserved1": S.BTN_TAG, "illegal": 0, "sent": 0},
        entities=np.stack(ROWS0), ids=np.array(IDS0, np.uint32), planes=np.zeros((S.PLANES, S.GRID, S.GRID), np.uint8),
        scalars=sc, order_mask=np.ones(len(S.ORDERS), bool), unit_mask=np.array([1, 1, 0, 0, 0, 0], bool),
        buildable=np.array([10], np.int32), buildable_by=np.array([1], np.int32),
        powers=np.full(S.MAX_POWERS, -1, np.float32), sciences=np.zeros(S.MAX_SCIENCES, bool),
        own_sciences=np.zeros(S.MAX_SCIENCES, np.uint8), enemy_sciences=np.zeros(S.MAX_SCIENCES, np.uint8),
        upgrades=np.zeros(S.MAX_UPGRADES, np.uint8), enemy_powers=np.full(S.MAX_POWERS, -1, np.float32), queue=q,
        events=np.zeros((S.MAX_EVENTS, S.EVENT_FIELDS), np.float32), legal_obj=lo, legal_tgt=lt, buttons_line=line,
        pair_rows=pr, pair_ktype=kt, pair_kpow=kp, pair_bits=pb, pwr_ok=np.zeros((2, B.PAIR_ACTORS, 3), np.uint64))


def obs_of_file(d, i: int, off, line) -> B.Observation:
    """Decision i of an extracted file as the bridge would hand it to play: the engine's rows before any view (the template
    exact, as the engine sends it in float32; the npz keeps it exact in ent_tmpl)."""
    a, n, nb = int(off[i]), int(d["ent_n"][i]), int(d["n_buildable"][i])
    ent = d["ent"][a:a + n].astype(np.float32)
    ent[:, E("template")] = d["ent_tmpl"][a:a + n]
    return B.Observation(
        header={"frame": int(d["frame"][i]), "n_entities": n, "reserved1": S.BTN_TAG, "illegal": 0, "sent": 0},
        entities=ent, ids=d["ids"][a:a + n], planes=d["planes"][i], scalars=d["scalars"][i].astype(np.float32),
        order_mask=d["order_mask"][i].astype(bool), unit_mask=d["unit_mask"][a:a + n].astype(bool),
        buildable=d["buildable"][i][:nb], buildable_by=d["buildable_by"][i][:nb], powers=d["powers"][i].astype(np.float32),
        sciences=d["sciences"][i].astype(bool), own_sciences=d["own_sciences"][i], enemy_sciences=d["enemy_sciences"][i],
        upgrades=d["upgrades"][i], enemy_powers=d["enemy_powers"][i].astype(np.float32), queue=d["queue"][i].astype(np.float32),
        events=d["events"][i].astype(np.float32), buttons_line=line)


def tiny(**kw):
    return I.Net(NT, NU, d=32, layers=1, heads=4, **kw)


def items():
    return [{"kind": "thing", "idx": 5, "state": "available", "n_available": 1, "n_listing": 1, "cost": 500},
            {"kind": "thing", "idx": 7, "state": "no_money", "n_available": 0, "n_listing": 2, "cost": 2000},
            {"kind": "upgrade", "idx": 3, "state": "locked_prerequisite", "n_available": 0, "n_listing": 1, "cost": 800,
             "missing_tmpl": ["AmericaStrategyCenter"]},
            {"kind": "thing", "idx": -1, "state": "available"},                 # outside the vocabulary: left out (encode)
            {"kind": "upgrade", "idx": NU + 5, "state": "available"},           # past the model's vocabulary (button_codes)
            {"kind": "thing", "idx": 9, "state": "a_state_from_a_newer_exe"}]   # unknown state: 0 (encode's CODE.get)


# ---------------------------------------------------------------- the button input
def test_button_line_training_equals_play():
    line = json.dumps({"frame": 1234, "money": 5000, "items": items(), "mismatch": 0})
    # training: extract.examples stores buttons.encode(the items of the decision's frame) per decision (npz btn_*), and
    # Data reads them through file_button_codes
    fr, d = buttons.parse_line(line)
    mem = io.BytesIO()
    np.savez(mem, **{k: v[None] for k, v in buttons.encode(d["items"]).items()})
    mem.seek(0)
    train = I.file_button_codes(np.load(mem), "synthetic", NT, NU)[0]
    # play: the slot's bytes, the bridge's Observation, live_button_codes (observation_batch "btn")
    obs = slot_obs(fr, line)
    assert obs.buttons_line == line
    play = I.live_button_codes(obs, NT, NU)
    assert play.dtype == train.dtype == np.uint8 and play.shape == (NT + NU,)
    assert np.array_equal(play, train)
    C = buttons.CODE
    assert play[5] == C["available"] and play[7] == C["no_money"] and play[NT + 3] == C["locked_prerequisite"]
    assert play[9] == 0 and int((play > 0).sum()) == 3
    b = I.observation_batch(obs, I.T, 0.0, "cpu", btn=(NT, NU))
    assert b["btn"].shape == (1, NT + NU) and np.array_equal(b["btn"][0].numpy(), train)
    assert "btn" not in I.observation_batch(obs, I.T, 0.0, "cpu")
    # another frame's line is not this decision's (training: the sidecar line of the decision's own frame, else none)
    assert not I.live_button_codes(slot_obs(fr + 1, line), NT, NU).any()
    # the tag with no line: the engine listed nothing (training: no line of that frame) -> all "absent"
    assert not I.live_button_codes(slot_obs(fr, None), NT, NU).any()
    # no tag and no line: the exe sends no button state, and a --btn model must not play an all-"absent" screen
    try:
        I.live_button_codes(slot_obs(fr, None, tag=False), NT, NU)
    except RuntimeError:
        pass
    else:
        raise AssertionError("an observation without button state was accepted")
    mem = io.BytesIO()
    np.savez(mem, **{k: v[None] for k, v in buttons.encode(None).items()})
    mem.seek(0)
    try:
        I.file_button_codes(np.load(mem), "synthetic", NT, NU)
    except ValueError:
        return
    raise AssertionError("a file with no button on any decision was accepted")


def test_button_codes_real_file():
    """Every decision of a real e1x file: its npz btn_* are buttons.encode of the sidecar line of its frame, and play's
    live_button_codes on that line gives training's file_button_codes row."""
    f = os.path.join(X_E1X, GAME + ".npz")
    side = f[:-4] + ".buttons.jsonl.gz"
    if not (os.path.isfile(f) and os.path.isfile(side)):
        print("  (skipped: no e1x data)")
        return
    d = np.load(f)
    lines = sidecar_lines(side)
    train = I.file_button_codes(d, f, NT, NU)
    had = 0
    for i, fr in enumerate(d["frame"].astype(np.int64)):
        line = lines.get(int(fr))
        had += line is not None
        enc = buttons.encode(buttons.parse_line(line)[1].get("items") if line is not None else None)
        for k in buttons.FIELDS:
            assert np.array_equal(enc[k], d[k][i]), (i, k)
        obs = NS(header={"frame": int(fr), "reserved1": S.BTN_TAG}, buttons_line=line)
        assert np.array_equal(I.live_button_codes(obs, NT, NU), train[i]), i
    assert had > 0
    print(f"  {GAME}: {len(train)} decisions, {had} with a line of their frame; npz == encode(sidecar), training == play on all; "
          f"codes > 0 per decision: mean {float((train > 0).sum(1).mean()):.1f}")


# ---------------------------------------------------------------- the player's view
def test_view_file_renumbers_every_pointer():
    vd, hit = I.view_file(syn_file())
    assert vd["ent_n"].tolist() == [4, 3]
    assert vd["ids"].tolist() == [101, 102, 202, 203, 101, 203, 202]
    assert vd["ent_tmpl"].tolist() == [10, 11, 21, 22, 10, 22, 21] and vd["unit_mask"].tolist() == [1, 1, 0, 0, 1, 0, 0]
    assert vd["target"].tolist() == [3, -1] and hit.tolist() == [False, True]     # decision 1 aimed at the fogged unit
    assert vd["units"][:, 0].tolist() == [0, 0] and (vd["units"][:, 1:] == -1).all()
    assert vd["sel"].tolist() == [0, 0] and vd["sel_n"].tolist() == [1, 1]
    assert vd["buildable_by"][0, 0] == 1 and vd["queue"][0, 0, 2] == 1
    assert vd["scalars"][:, GH].tolist() == [1, 1]                # the remembered enemy building only
    assert vd["type"].tolist() == [AO, AO] and "planes" not in vd


def test_view_observation_equals_view_file():
    """Play's view of a live observation == training's view of the same decision in a file, and the engine's legal and pair
    blocks follow the rows."""
    obs = syn_obs()
    vobs, rows = I.view_observation(obs)
    vd, _ = I.view_file(syn_file())
    assert rows.tolist() == [0, 1, 3, 5] and vobs.header["n_entities"] == 4
    assert np.array_equal(vobs.entities, vd["ent"][:4].astype(np.float32)) and vobs.ids.tolist() == vd["ids"][:4].tolist()
    assert vobs.unit_mask.tolist() == vd["unit_mask"][:4].astype(bool).tolist()
    assert vobs.scalars[GH] == vd["scalars"][0, GH] == 1
    assert vobs.buildable_by.tolist() == [1] and vobs.queue[0, 2] == vd["queue"][0, 0, 2] == 1
    assert vobs.legal_obj.tolist() == [1 << AO, 0, 0, 0] and vobs.legal_tgt.tolist() == [0, 0, 1 << AO, 1 << AO]
    assert vobs.pair_rows[0] == 0 and (vobs.pair_rows[1:] == 0xFFFF).all()
    assert vobs.pair_targets(0, 4, [0]).tolist() == [False, False, True, True]     # row 3 -> 2, row 5 -> 3, row 2 gone
    assert vobs.pair_actor_rows(0, 4).tolist() == [True, False, False, False]
    assert obs.entities.shape[0] == 6 and obs.scalars[GH] == 2                       # the live observation is left as it was
    same, none = I.view_observation(vobs)                                            # nothing left to drop
    assert same is vobs and none is None


def test_policy_acts_on_the_view_and_answers_in_live_rows():
    obs = syn_obs()
    pol = I.Policy.__new__(I.Policy)                     # no checkpoint: _act's own job only
    pol.explain = True
    seen = {}

    def act_rows(o):
        seen["ids"] = o.ids.tolist()
        pol.last = {"units": [0], "target": 3, "target_top": [(3, 0.9), (2, 0.1)]}
        return [B.Order(type="attack_object", units=[0], target_kind="entity", target_row=3)]
    pol._act_rows = act_rows
    pol.net = NS(view_mask=True)
    out = I.Policy._act(pol, obs)
    assert seen["ids"] == [101, 102, 202, 203]
    assert out[0].units == [0] and out[0].target_row == 5 and obs.ids[out[0].target_row] == 203
    assert pol.last["target"] == 5 and pol.last["target_top"] == [(5, 0.9), (3, 0.1)]
    out = I.Policy._act.__wrapped__(pol, obs)            # online.py / menu_audit.py: the same code, with gradients
    assert out[0].target_row == 5
    pol.net = NS(view_mask=False)                        # a model trained without the view: the observation as it came
    out = I.Policy._act(pol, obs)
    assert len(seen["ids"]) == 6 and out[0].target_row == 3


def _real_file():
    f = os.path.join(X_E1X, GAME + ".npz")
    side = f[:-4] + ".buttons.jsonl.gz"
    return (f, side) if os.path.isfile(f) and os.path.isfile(side) else (None, None)


def test_view_and_buttons_training_equals_play_real_file():
    """A real e1x game: what _file_parts (training, view_mask and btn on) gives the net == what observation_batch gives it
    when play views the same decision (view_observation), for every screen input; and every kept label names the same
    object after the view."""
    f, side = _real_file()
    if f is None:
        print("  (skipped: no e1x data)")
        return
    d = np.load(f)
    lines = sidecar_lines(side)
    pp, _, _, keep, dropped, ent_n_v, n, _ = I._file_parts(f, False, False, False, False, False, "prefix", view_mask=True, btn=True)
    vd, hit = I.view_file(d)
    assert not (keep & hit).any()
    off = np.concatenate([[0], np.cumsum(d["ent_n"].astype(np.int64))])
    offv = np.concatenate([[0], np.cumsum(ent_n_v)])
    gone = (d["ent_n"].astype(np.int64) - ent_n_v) > 0
    test = sorted(set(np.nonzero(gone)[0][::max(1, int(gone.sum()) // 60)].tolist()) | set(range(0, n, 40)))
    ids_v, units0, units_v = vd["ids"], I.units_of(d), pp["units"]
    n_inf = int(np.isinf(d["ent"].astype(np.float32)).sum())
    for i in test:
        obs = obs_of_file(d, i, off, lines.get(int(d["frame"][i])))
        vobs, rows = I.view_observation(obs)
        b = I.observation_batch(vobs, I.T, 0.0, "cpu", btn=(NT, NU))
        a, m = int(offv[i]), int(ent_n_v[i])
        assert b["ent"].shape[1] == m, i
        if rows is not None:
            assert np.array_equal(obs.ids[rows], vobs.ids) and np.array_equal(vobs.ids, ids_v[a:a + m])
        cols = [c for c in range(S.ENTITY_FLOATS) if c != E("template")]      # (training's ent keeps the template in
        pe = np.nan_to_num(b["ent"][0].numpy(), posinf=60.0).astype(np.float16)  # float16; the net reads etmpl)
        assert np.array_equal(pe[:, cols], pp["ent"][a:a + m][:, cols]), i
        assert np.array_equal(b["etmpl"][0].numpy(), pp["etmpl"][a:a + m]), i
        assert np.array_equal(b["umask"][0].numpy(), pp["umask"][a:a + m].astype(bool)), i
        assert np.array_equal(b["scalars"][0].numpy(), pp["scalars"][i]), i
        om = np.ones(len(S.ORDERS), bool)
        om[I.OT["noop"]] = False                          # (the wait: play's rule on top, test_noop_rule_training_equals_play)
        assert np.array_equal(b["omask"][0].numpy()[om], pp["omask"][i][om]), i
        for kb, kp in (("buildable", "buildable"), ("bkind", "bkind"), ("planes", "planes"), ("own_sci", "own_sci"),
                       ("enemy_sci", "enemy_sci"), ("upgrades", "upgrades"), ("q_kind", "q_kind"), ("q_idx", "q_idx"),
                       ("btn", "btn")):
            assert np.array_equal(b[kb][0].numpy(), pp[kp][i]), (i, kb)
        for kb in ("powers", "enemy_powers", "q_prog", "events"):
            assert np.array_equal(b[kb][0].numpy().astype(np.float16), pp[kb][i].astype(np.float16)), (i, kb)
        assert np.array_equal(b["sciences"][0].numpy(), pp["sciences"][i]), i
        if keep[i]:                                        # a label names the same objects on the viewed rows
            u0 = units0[i][(units0[i] >= 0) & (units0[i] < d["ent_n"][i])]
            uv = units_v[i][(units_v[i] >= 0) & (units_v[i] < m)]
            assert np.array_equal(d["ids"][off[i] + u0], ids_v[a + uv]), i
            t0, tv = int(d["target"][i]), int(pp["target"][i])
            if 0 <= t0 < d["ent_n"][i]:
                assert d["ids"][off[i] + t0] == ids_v[a + tv], i
    print(f"  {GAME}: {len(test)} decisions compared ({int(gone[test].sum())} with rows dropped), training == play; "
          f"{int(gone.sum())} of {n} decisions lose rows, {int((d['ent_n'] - ent_n_v).sum())} of {int(d['ent_n'].sum())} rows; "
          f"labels left out by the view {dropped.get('label on a row the player could not see (view mask)', 0)}; "
          f"inf entity values in the file {n_inf}")


def test_data_batch_reads_the_view_and_buttons():
    f, _ = _real_file()
    if f is None:
        print("  (skipped: no e1x data)")
        return
    saved = (I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I._INDEX)
    try:
        I.set_data_flags({"view_mask": True, "btn": NS_})
        if I._INDEX is None:
            I._INDEX = {}            # (the game index adds only map, cash and player ids, none compared here)
        data = I.Data(X_E1X, "cpu", files=[f], split="train", maps=[], players=[])
    finally:
        I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I._INDEX = saved
    assert data.view_mask and data.btn
    d = np.load(f)
    vd, hit = I.view_file(d)
    codes = I.file_button_codes(d, f, NT, NU)
    assert not hit[data.train_idx.numpy()].any()          # no label on a row the player could not see
    idx = data.train_idx[::max(1, len(data.train_idx) // 40)]
    b = data.batch(idx)
    off = np.concatenate([[0], np.cumsum(vd["ent_n"].astype(np.int64))])
    for j, i in enumerate(idx.tolist()):
        m = int(vd["ent_n"][i])
        assert np.array_equal(b["btn"][j].numpy(), codes[i]) and int(b["valid"][j].sum()) == m
        ent = np.nan_to_num(vd["ent"][off[i]:off[i] + m].astype(np.float32), posinf=60.0).astype(np.float16)
        assert np.array_equal(b["ent"][j, :m].numpy(), ent.astype(np.float32)), i
    I.check_data_for(NS(view_mask=True, btn=NS_), data)
    for net in (NS(view_mask=False, btn=NS_), NS(view_mask=False, btn=0)):
        try:
            I.check_data_for(net, data)
        except ValueError:
            continue
        raise AssertionError(f"{net} accepted view-masked data")


# ---------------------------------------------------------------- the wait (noop)
class _Closed(Exception):
    """The type draw found the wait closed."""


def _tiny_policy(tmp: str, rule, hist: str):
    """A Policy on an untrained tiny model whose cfg records the wait rule (None: a model from before the key), every game-rule
    mask off: only the wait's own rule is under test."""
    torch.manual_seed(0)
    cfg = {"n_tmpl": NT, "n_upg": NU, "d": 32, "layers": 1, "heads": 4, "hist": hist, **({"noop": rule} if rule else {})}
    p = os.path.join(tmp, f"{rule}_{hist}.pt")
    torch.save({"cfg": cfg, "state": I.Net(**cfg).state_dict()}, p)
    return I.Policy(p, device="cpu", upgrade_mask=False, power_lock=False, button_rules=False, legal_menu=False)


def _decide(pol, obs):
    """One decision of pol: the type draw takes the wait whenever play offers it (the wait's length: the first bin).
    Returns (wait offered, orders); orders None when it was closed (the draw stops there)."""
    seen = []

    def draw(logits, temp=None):
        seen.append(logits)
        if len(seen) > 1:
            return 0
        if float(logits[I.OT["noop"]]) > -1e3:
            return I.OT["noop"]
        raise _Closed
    pol._sample = draw
    try:
        return True, pol.act(obs)
    except _Closed:
        return False, None


def test_noop_rule_training_equals_play():
    """(3 Nov) e1x labels a purchase the engine showed unaffordable as a wait, mid-game too (extract.py, the rule).
    Training's type mask (_file_parts) opens the wait where the engine's bit is open or the player waited; a model's cfg
    records when play offers it (noop_rule_of): "engine" (train / train_stream since 3 Nov) = training's mask, and play's
    History counts every wait as training's does; absent = "first_look", the rule the models before it were measured with."""
    noop = I.OT["noop"]
    assert "noop" in I.TRAIN_RECORD and I.NOOP_RULES == ("first_look", "engine")
    assert I.noop_rule_of(tiny()) == "first_look" and I.noop_rule_of(tiny(noop=None)) == "first_look"
    assert I.noop_rule_of(tiny(noop="engine")) == "engine" and I.noop_rule_of(NS()) == "first_look"
    for e in (False, True):
        for fl in (False, True):
            assert I.noop_open("engine", e, fl) == (e or fl) and I.noop_open("first_look", e, fl) == fl
    for bad in (lambda: I.noop_open("always", True, True), lambda: I.noop_rule_of(NS(record={"noop": "always"}))):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("an unknown wait rule was accepted")
    f, _ = _real_file()
    if f is None:
        print("  (skipped: no e1x data)")
        return
    d = np.load(f)
    typ = d["type"].astype(np.int64)
    first = np.arange(len(typ)) == 0                      # the first look: training's row 0, play's first decision
    bit = d["order_mask"][:, noop].astype(bool)
    parts, *_ = I._file_parts(f, True, True, False)
    train = parts["omask"][:, noop]
    play = np.array([I.noop_open("engine", b_, fl) for b_, fl in zip(bit, first)])
    old = np.array([I.noop_open("first_look", b_, fl) for b_, fl in zip(bit, first)])
    assert np.array_equal(train, play)                    # "engine": play's wait == training's on every decision
    mid = (typ == noop) & ~first
    assert first[0] and typ[0] == noop and mid.any() and d["nomoney"][mid].all()
    assert not old[mid].any()                             # "first_look" closed the waits this model is taught
    # the play path itself: Policy._act_rows's mask and History, on the first look and on the player's mid-game wait
    off = np.concatenate([[0], np.cumsum(d["ent_n"].astype(np.int64))])
    i_mid = int(np.nonzero(mid)[0][0])
    with tempfile.TemporaryDirectory() as tmp:
        for rule, hist in ((None, "all"), (None, "kept"), ("engine", "all"), ("engine", "kept")):
            pol = _tiny_policy(tmp, rule, hist)
            assert I.noop_rule_of(pol.net) == (rule or "first_look")
            ok, out = _decide(pol, obs_of_file(d, 0, off, None))
            assert ok and len(out) == 1 and out[0].type == "noop" and out[0].delay_frames >= 2, (rule, hist)
            # training's History counts the first-look row in both modes; play did so only with hist "kept" before the rule
            assert pol.hist.counts[noop] == (0 if (rule, hist) == (None, "all") else 1), (rule, hist)
            ok, out = _decide(pol, obs_of_file(d, i_mid, off, None))
            assert ok == (rule == "engine"), (rule, hist)
            if ok:
                assert out[0].type == "noop" and pol.hist.counts[noop] == 2 and pol.prev == noop
                assert pol.last_frame == int(d["frame"][i_mid])
    print(f"  {GAME}: training's wait mask == play's (\"engine\") on all {len(typ)} decisions; {int(mid.sum())} mid-game wait(s), "
          f"all no-money, closed under \"first_look\"; the Policy offers and counts them under \"engine\" only")


def test_check_data_for():
    ok = [(NS(view_mask=False, btn=0), NS(view_mask=False, btn=False)), (NS(view_mask=True, btn=NS_), NS(view_mask=True, btn=True)),
          (NS(view_mask=False, btn=0), NS(view_mask=False, btn=True))]        # an input the model does not read: unused
    bad = [(NS(view_mask=True, btn=0), NS(view_mask=False, btn=False)), (NS(view_mask=False, btn=NS_), NS(view_mask=False, btn=False)),
           (NS(view_mask=False, btn=0), NS(view_mask=True, btn=True))]
    for net, data in ok:
        I.check_data_for(net, data)
    for net, data in bad:
        try:
            I.check_data_for(net, data)
        except ValueError:
            continue
        raise AssertionError(f"{net} on {data} accepted")


def test_set_data_flags_and_obs_env():
    saved = (I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I.Z_REP, I.GUARD_ARG)
    try:
        I.set_data_flags({"hist": "kept", "plan_rule": "net", "refused_upgrades": True, "view_mask": True, "btn": NS_,
                          "z_rep": "v2", "guard_arg": True})
        assert (I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I.Z_REP, I.GUARD_ARG) == \
            (True, "net", True, True, True, "v2", True)
        I.set_data_flags({})         # a model from before the keys: the INPUT_DEFS values
        assert (I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I.Z_REP, I.GUARD_ARG) == \
            (False, "prefix", False, False, False, "fixed", False)
        assert dict(I.INPUT_DEFS) == {"hist": "all", "plan_rule": "prefix", "refused_upgrades": False, "btn": 0, "view_mask": False,
                                      "z_rep": "fixed", "spawn": False, "guard_arg": False}
    finally:
        I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I.Z_REP, I.GUARD_ARG = saved
    with tempfile.TemporaryDirectory() as t:
        for btn, want in ((NS_, "1"), (0, None)):
            p = os.path.join(t, f"m{btn}.pt")
            torch.save({"cfg": {"btn": btn, "cont": I.CONT}, "state": {}}, p)
            assert I.obs_env(p).get("WARROOM_BUTTON_STATE") == want


# ---------------------------------------------------------------- the first layer: glob_layout, glob_in_from, warm_start
def test_glob_layout_matches_net():
    combos = [dict(), dict(history=True), dict(history=True, v2=True),
              dict(history=True, v2=True, v3=True, n_maps=3, events=True),
              dict(history=True, v2=True, v3=True, n_maps=3, events=True, plan_next=True, players=[7, 8]),
              dict(history=True, v2=True, v3=True, n_maps=3, events=True, style=True),
              dict(history=True, v2=True, v3=True, n_maps=3, events=True, btn=NS_, view_mask=True)]
    for kw in combos:
        net = tiny(**kw)
        lay = I.glob_layout(net)
        assert sum(w for _, w in lay) == net.glob_in.in_features, kw
        assert I.glob_layout(dict(kw)) == lay, kw
    assert I.glob_layout({"btn": NS_})[-1] == ("btn", 64) and tiny(btn=NS_).btn_in.in_features == (NT + NU) * NS_


def test_glob_layout_matches_real_checkpoints():
    seen = 0
    for p in CKPTS:
        if not os.path.isfile(p):
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        except RuntimeError:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        w = ck["state"]["glob_in.weight"].shape[1]
        lay = I.glob_layout(ck["cfg"])
        assert sum(x for _, x in lay) == w, (p, w, lay)
        seen += 1
    print(f"  glob_layout adds up to glob_in on {seen} real checkpoints")


def test_glob_in_from_blocks():
    base = [("scalars", 4), ("fac", 2)]
    v = torch.arange(18, dtype=torch.float32).reshape(3, 6) + 1
    out, added, gone = I.glob_in_from(v, base, base + [("btn", 3)], torch.empty(3, 9))   # a new block: zero
    assert added == ["btn"] and gone == [] and torch.equal(out[:, :6], v) and not out[:, 6:].any()
    par = base + [("z_next", 2), ("player", 2)]
    vp = torch.arange(30, dtype=torch.float32).reshape(3, 10) + 1
    out, added, gone = I.glob_in_from(vp, par, base + [("player", 2)], torch.empty(3, 8))  # a block dropped: the rest close up
    assert gone == ["z_next"] and added == [] and torch.equal(out[:, :6], vp[:, :6]) and torch.equal(out[:, 6:], vp[:, 8:])
    out, added, gone = I.glob_in_from(vp, par, base + [("z_next", 2), ("style", 2)], torch.empty(3, 10))  # player -> style
    assert added == ["style"] and gone == ["player"] and torch.equal(out[:, :8], vp[:, :8]) and not out[:, 8:].any()
    assert I.glob_in_from(v, base + [("x", 1)], base, torch.empty(3, 6)) is None          # a layout that does not add up
    assert I.glob_in_from(v, base, base, torch.empty(4, 6)) is None                       # another output size


def test_warm_start_with_buttons_starts_as_the_parent():
    """A --btn net warm-started from a parent without it computes exactly the parent's function (its glob_in columns start at
    zero) whatever the buttons say, and the input is wired: once those columns move, the output does."""
    torch.manual_seed(0)
    kw = dict(history=True, v2=True, v3=True, n_maps=3, events=True)
    parent, child = tiny(**kw).eval(), tiny(**kw, btn=NS_, view_mask=True).eval()
    new, unused = I.warm_start(child, parent.state_dict(), kw)
    assert sorted(new) == ["btn_in.bias", "btn_in.weight"] and unused == ["glob_in.weight"], (new, unused)
    vobs, _ = I.view_observation(syn_obs(json.dumps({"frame": 100, "items": items()})))
    b = I.observation_batch(vobs, I.OT["move"], 30.0, "cpu", btn=(NT, NU))
    one = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt)[None]
    b.update(map=one(1, torch.int64), cash=one(10000.0, torch.float32), z_bo=one(np.zeros((child.n_bo, 2)), torch.int64),
             z_cum=one(np.zeros(NT + NU), torch.uint8), z_on=one(0.0, torch.float32))
    b["btn"] = torch.randint(0, NS_, b["btn"].shape, generator=torch.Generator().manual_seed(1)).to(torch.uint8)
    with torch.no_grad():
        cp, ep, *_ = parent.encode(b)
        cc, ec, *_ = child.encode(b)
        assert torch.allclose(cp, cc, atol=1e-5) and torch.allclose(ep, ec, atol=1e-5)
        child.glob_in.weight[:, -64:] = 0.1
        cc2, *_ = child.encode(b)
    assert not torch.allclose(cp, cc2, atol=1e-3)
    # the same parent, the same flags: nothing new, nothing cut (what a stage-3 fine-tune requires)
    again = tiny(**kw)
    assert I.warm_start(again, parent.state_dict(), kw) == ([], [])


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            print("ok", k)
