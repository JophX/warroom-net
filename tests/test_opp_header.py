"""(11 Nov 2026, auxopp-1011) The opponent's identity in the segment headers (bot/segment.py OppHeader, recording_pick, opp_meta;
bot/rl_actor.py), CPU only, no game. The same file is in the learner tree (WarRoom_v7_rlnp) and the actor tree (WarRoom_nudge).

(a) the tape code the learner checks is unchanged (code_md5 c5902d92..., the value before auxopp-1011 in both trees): actors with the
    header and a learner without it, or the other way round, still accept each other's segments
(b) OppHeader: with seg.opp the header carries "opp" and the file decodes (body and checksum untouched, the same file name); without it
    the file is the one it was given, byte for byte; opp_meta names a scripted member's family and a policy member "policy";
    recording_pick returns pick's own draw and records it
(c) bot/rl_actor.main end to end with online.play replaced by a fake game (the real Segmenter, Swapper, spool and record line): a league
    game's segments carry the member bot.league.pick drew, a game-AI game's carry "gameai" and its level, and league.pick is put back

    python -m pytest tests/test_opp_header.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)
import test_staleness as TS  # noqa: E402  (the synthetic decisions and weights)
from bot import segment as S  # noqa: E402

CODE_MD5 = "c5902d92990f5869d040ddc395c55923"      # S.code_md5() before auxopp-1011, in both trees (11 Nov)


def test_a_tape_code_unchanged():
    assert S.code_md5() == CODE_MD5, (f"the tape code changed ({S.code_md5()}): the learner rejects every segment of actors on the other "
                                      "code; if intended, deploy actors and learner together and re-pin CODE_MD5")


def test_b_opp_header_meta_and_pick():
    got = []
    w = S.OppHeader(lambda h, b: got.append((h, b)))
    body = {"n": 1, "decs": [None], "reward": np.zeros(1, np.float32)}
    h0 = {"ep": "e1", "k": 3, "v": 7}
    blob = S.encode(h0, body)
    w(h0, blob)                                       # no seg yet: as given
    w.seg = type("Seg", (), {})()
    w(h0, blob)                                       # a seg without opp: as given
    assert got[0][1] is blob and got[1][1] is blob and "opp" not in got[1][0]
    w.seg.opp = {"family": "fortress", "member": "fortress_L3"}
    w(h0, blob)
    h, b = got[2]
    assert h["opp"] == w.seg.opp and h["ep"] == "e1" and h["k"] == 3
    hd, bd = S.decode(b)
    assert hd["opp"] == w.seg.opp and hd["v"] == 7 and hd["body_md5"] == S.header_of(blob)["body_md5"] and bd["n"] == 1
    assert b.split(b"\n", 1)[1] == blob.split(b"\n", 1)[1], "the body bytes untouched"
    m = {"name": "opus_L6.125", "path": "scripted:opus", "role": "scripted", "level": 6.125, "slow": 2.75, "p": 0.1, "w": 0.4}
    assert S.opp_meta(m) == {"member": "opus_L6.125", "family": "opus", "role": "scripted", "level": 6.125, "strategy": None, "slow": 2.75}
    assert S.opp_meta({"name": "s6200", "path": "/x/league/s6200.pt", "role": "past"})["family"] == "policy"
    seg = type("Seg", (), {})()
    pick = S.recording_pick(lambda run, g, lvl, v=None: m, seg)
    assert pick("r", 3, "league", v=5) is m and seg.opp["member"] == "opus_L6.125"
    bad = type("Slots", (), {"__slots__": ()})()      # an object that refuses the attribute: the draw still comes back
    assert S.recording_pick(lambda *x, **y: m, bad)("r", 1, "league") is m


def _fake_play(T_dec: int, pick_args: list):
    """online.play's stand-in: draws a league member through bot.league.pick (the module attribute, as online.play does) for a league
    level, then feeds the real Segmenter (pa.seg_hook) T_dec synthetic decisions and ends the game won."""
    def play(job):
        pa, model, g, path = job
        from bot import league as LG
        lvl = pa.level.split(",")[g % len(pa.level.split(","))]
        if LG.is_league(lvl):
            pick_args.append(LG.pick(pa.run, g, lvl, v=getattr(pa, "it", None)))
        seg = pa.seg_hook
        rng = np.random.default_rng(g)
        decs = [TS._dec(rng, int(rng.integers(3, 8))) for _ in range(T_dec)]

        class Rec:
            def __init__(s):
                s.it, s.c, s.cur = iter(decs), None, None

            def replay_one(s, obs, trace):
                s.cur, s.c = next(s.it), 1
        seg.rec, seg.books, seg.memory = Rec(), True, False

        class Pol:
            books_kept = True
            state = _state0 = None
        pol, s_in, f = Pol(), None, 0
        for _ in decs:
            pol._state0 = s_in
            pol.state = object()
            f += 300
            seg.row(None, {"trace": None, "lp": -1.0, "f": f, "reward": 0.0}, pol, None)
            s_in = pol.state
        seg.end(1.0, cut=False, result={"won": True})
        return {"won": True, "length_s": f / 60.0, "reward": 1.0, "decisions": T_dec, "league": None, "trig": None, "behav": None}
    return play


def test_c_rl_actor_writes_the_opponent_into_every_header():
    from bot import league as LG
    from bot import online as ON
    from bot import rl_actor as RA
    tmp = tempfile.mkdtemp(prefix="opp_header_")
    play0, pick0, threads0 = ON.play, LG.pick, torch.get_num_threads()
    try:
        w = TS._weights(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        from bot.impala import content_md5
        with open(os.path.join(tmp, "LATEST.json"), "w") as f:
            json.dump({"v": 0, "md5": content_md5(w["state"], w.get("value", {})), "path": model}, f)
        member = {"name": "fortress_L3", "path": "scripted:fortress", "role": "scripted", "level": 3.0, "p": 0.2, "w": 0.5}
        fake_pick = lambda run, g, lvl, v=None: member
        LG.pick = fake_pick
        for lvl, want in (("league", {"member": "fortress_L3", "family": "fortress", "role": "scripted", "level": 3.0, "strategy": None,
                                      "slow": None}),
                          ("hard_cheat70+oil", {"family": "gameai", "member": "hard_cheat70+oil"})):
            drawn = []
            ON.play = _fake_play(11, drawn)
            spool = os.path.join(tmp, f"spool_{lvl}")
            rc = RA.main(["--run", tmp, "--spool", spool, "--g", "4", "--level", lvl, "--T", "4", "--out", os.path.join(tmp, "out.jsonl"),
                          "--host", "h1", "--wait-latest-s", "0"])
            assert rc == 0
            names = sorted(os.listdir(os.path.join(spool, "in")))
            assert len(names) == 3, names                 # 11 decisions in segments of 4
            for nm in names:
                raw = open(os.path.join(spool, "in", nm), "rb").read()
                h, body = S.decode(raw)
                assert h["opp"] == want and h["code"] == CODE_MD5 and h["level"] == lvl, (lvl, h.get("opp"))
            assert (len(drawn) == 1) == (lvl == "league")
            assert LG.pick is fake_pick, "rl_actor put league.pick back"
    finally:
        ON.play, LG.pick = play0, pick0
        torch.set_num_threads(threads0)
        shutil.rmtree(tmp, ignore_errors=True)
