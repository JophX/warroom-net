"""(12 Nov 2026, memory-1011) An explicit memory of what the player has seen of the enemy: the design review's item 4.7
(the review notes 3.2 cause 2, 4.7, 8.2). Off unless the policy's cfg has "seen" (bot/impala.py --seen-mem 1 adds it).

Why: enemy STRUCTURES persist under fog as the engine's ghost rows, but enemy UNITS that leave view vanish from the observation and live
only in the 256-wide LSTM, trained with 64-decision unrolls (about two game minutes): no gradient can connect "saw 3 Chinooks at 2:00"
with "needed Missile Defenders at 7:00". A human keeps that record in their head. Straka and Schmid (2025, Generals.io, arXiv
2507.06825) added the same kind of memory features to the observation and report them as one of their two accelerators.

The record (Record, numpy only: the actor's Python side, per game), over the 24 unit and 12 structure types of the privileged vector's
vocabulary (bot/adjudicate_model.json, the template ids of Trainer/UserData/WarRoom/templates.json; bot/aux_opp.NAMES names them) plus
one "other unit" and one "other structure" slot for anything outside it:
    max     the largest number of that type seen AT ONCE (one observation) so far this game
    first   game time it was first seen
    last    game time it was last seen (a remembered structure: the time its ghost row says it was seen, t - ghost_age)
and the largest number of enemy units, and of enemy structures, seen at once.

What counts as seen (no fog leak): rows of relation enemy (2) that are on the player's screen, the rule of imitate.view_keep: a visible
row, or a ghost row of a structure (the game draws the snapshot of an immobile thing it saw). Ghost rows of mobile things (the engine's
own 30 s memory of units, WarRoomObs.cpp g_memory) are NOT on a player's screen and are never counted, whatever the model's view_mask.
Neutral, own and allied rows are ignored. Nothing is read but the observation the policy itself was given.

The input vector (WIDTH = 3 x 38 + 3 = 117 float32), at a decision at game time t:
    per slot k:  log1p(max_k),  min(t - first_k, CAP_S) / SCALE_S,  min(t - last_k, CAP_S) / SCALE_S    (the two timers 0 if never seen)
    then:        log1p(max enemy units at once), log1p(max enemy structures at once), 1.0 (the "record present" flag)
The flag is what makes old segments safe: a tape without the record is read as zeros, and the net multiplies the record's whole
contribution by the flag (imitate.Net._encode), so a decision played without the record is scored by the learner exactly as it was played.

The net (imitate.Net, cfg "seen" = WIDTH): c = core(...) + seen_in(x) * x[-1], seen_in = Linear(WIDTH, d), GELU, Linear(d, d) with the
LAST layer zero-initialised (OpenAI Five's "surgery", Berner et al. 2019, Sec. 3.3 and Appendix B): at the switch the policy's outputs
are bit-identical to the old net's, and the new layer's gradient is not zero (the last layer's input is the GELU of the first's), so it
starts learning at once. The record goes straight into the core (after the mean-pooled entity tokens, before the LSTM), so one remembered
Chinook is not 1% of a mean.

Take-over / mid-game starts: Record.from_file(d, F0) rebuilds the record from an extracted seat file's decisions before frame F0 (the seat's
own observations), Record.rebuild(frames, entity arrays) from any sequence of observations; merge() joins two records of the same game
(bot/takeover_rl.restore merges the file's record into the burn-in's). update() is idempotent: seeing the same observation twice changes
nothing.
"""
from __future__ import annotations

import numpy as np

# the privileged vector's vocabulary (bot/adjudicate_model.json "vocab", 11 Nov 2026), FIXED here: a refit of the predictor must not move
# the record's layout under a trained net (tests/test_seen_mem.py checks it against the file while they agree, and fails loudly if not)
UNITS = (256, 258, 221, 217, 269, 261, 247, 266, 249, 270, 245, 248, 220, 257, 263, 216, 251, 231, 232, 267, 224, 260, 226, 219)
STRUCTS = (206, 240, 210, 243, 274, 1894, 239, 242, 213, 205, 244, 238)
NU, NS = len(UNITS), len(STRUCTS)
OTHER_UNIT, OTHER_STRUCT = NU + NS, NU + NS + 1
NT = NU + NS + 2                    # 38 slots
WIDTH = 3 * NT + 3                  # 117
CAP_S = 900.0                       # timers stop growing at 15 game minutes
SCALE_S = 300.0                     # ... and read 1.0 at 5 minutes
SEED = 1011                         # the new layer's first-layer init (its own generator: the global torch RNG is never touched)

# entity row fields (bot/obs_spec.ENTITY), by index so this module needs nothing but numpy
_TEMPLATE, _RELATION, _GHOST, _GHOST_AGE, _STRUCTURE = 0, 1, 10, 11, 19
ENEMY = 2

_SLOT = np.full(2048, -1, np.int64)
for _i, _t in enumerate(UNITS + STRUCTS):
    _SLOT[_t] = _i


def slots(tmpl: np.ndarray, struct: np.ndarray) -> np.ndarray:
    """The record slot of each row: its type's, else "other structure" / "other unit" by the row's structure flag."""
    t = np.asarray(tmpl, np.int64)
    k = np.where((t >= 0) & (t < len(_SLOT)), _SLOT[np.clip(t, 0, len(_SLOT) - 1)], -1)
    return np.where(k >= 0, k, np.where(struct, OTHER_STRUCT, OTHER_UNIT))


def on_screen_enemy(ent: np.ndarray) -> np.ndarray:
    """Per row: an enemy row the player's screen shows (imitate.view_keep's rule: not a ghost of a mobile thing)."""
    e = np.asarray(ent, np.float32)
    if e.ndim != 2 or len(e) == 0:
        return np.zeros(len(e), bool)
    ghost = e[:, _GHOST] > 0.5
    struct = e[:, _STRUCTURE] > 0.5
    return (np.rint(e[:, _RELATION]) == ENEMY) & ~(ghost & ~struct)


class Record:
    """One game's memory of the enemy (see the module doc). Plain numpy: pickled with the Policy (online.snapshot), so the segment
    recorder's replay continues from the same record the actor's Policy had."""

    def __init__(self):
        self.max = np.zeros(NT, np.float64)
        self.first = np.full(NT, np.inf)
        self.last = np.full(NT, -np.inf)
        self.max_units = 0.0
        self.max_structs = 0.0
        self.n = 0                       # observations read (for the record line / tests)

    def update(self, ent, frame: int) -> None:
        """Read one observation (its entity rows, the frame it is of)."""
        self.n += 1
        e = np.asarray(ent, np.float32)
        vis = on_screen_enemy(e)
        if not vis.any():
            return
        t = float(frame) / 60.0
        e = e[vis]
        struct = e[:, _STRUCTURE] > 0.5
        ghost = e[:, _GHOST] > 0.5
        k = slots(np.rint(e[:, _TEMPLATE]), struct)
        when = np.where(ghost, t - np.maximum(e[:, _GHOST_AGE].astype(np.float64), 0.0), t)
        when = np.clip(when, 0.0, t)
        np.maximum(self.max, np.bincount(k, minlength=NT).astype(np.float64), out=self.max)
        np.minimum.at(self.first, k, when)
        np.maximum.at(self.last, k, when)
        self.max_units = max(self.max_units, float((~struct).sum()))
        self.max_structs = max(self.max_structs, float(struct.sum()))

    def vector(self, frame: int) -> np.ndarray:
        """The net's input at a decision at this frame (float32 [WIDTH], the flag last)."""
        t = float(frame) / 60.0
        seen = self.max > 0
        since_first = np.where(seen, np.minimum(np.maximum(t - np.where(seen, self.first, t), 0.0), CAP_S) / SCALE_S, 0.0)
        since_last = np.where(seen, np.minimum(np.maximum(t - np.where(seen, self.last, t), 0.0), CAP_S) / SCALE_S, 0.0)
        out = np.empty(WIDTH, np.float64)
        out[0:3 * NT:3] = np.log1p(self.max)
        out[1:3 * NT:3] = since_first
        out[2:3 * NT:3] = since_last
        out[3 * NT:] = (np.log1p(self.max_units), np.log1p(self.max_structs), 1.0)
        return out.astype(np.float32)

    def merge(self, other: "Record") -> "Record":
        """Both records' knowledge (the same game's): the larger maxima, the earlier first sighting, the later last one."""
        np.maximum(self.max, other.max, out=self.max)
        np.minimum(self.first, other.first, out=self.first)
        np.maximum(self.last, other.last, out=self.last)
        self.max_units = max(self.max_units, other.max_units)
        self.max_structs = max(self.max_structs, other.max_structs)
        self.n += other.n
        return self

    @classmethod
    def rebuild(cls, frames, ents) -> "Record":
        """The record after these observations (frames and entity arrays, in game order)."""
        r = cls()
        for f, e in zip(frames, ents):
            r.update(e, int(f))
        return r

    @classmethod
    def from_file(cls, d, F0: int | None = None) -> "Record":
        """The record of an extracted seat file (bot/extract.py npz: ent, ent_n, frame) over its decisions before frame F0 (all: None)."""
        fr = np.asarray(d["frame"], np.int64)
        n = np.asarray(d["ent_n"], np.int64)
        off = np.concatenate([[0], np.cumsum(n)])
        ent = d["ent"]
        r = cls()
        for j in np.argsort(fr, kind="stable"):
            if F0 is not None and fr[j] >= int(F0):
                continue
            r.update(np.asarray(ent[off[j]:off[j + 1]]), int(fr[j]))
        return r

    def summary(self) -> dict:
        """What was seen (for a game's record line): {template id or "other_unit"/"other_struct": [max, first s, last s]}."""
        names = list(UNITS) + list(STRUCTS) + ["other_unit", "other_struct"]
        return {str(names[k]): [int(self.max[k]), round(float(self.first[k]), 1), round(float(self.last[k]), 1)]
                for k in range(NT) if self.max[k] > 0}


# ------------------------------------------------------------------------------------------------- the learner's side (no torch here)
def fit_encs(decs: list, width: int | None) -> int:
    """Make every decision's encoder input agree on "seen" before they are collated (gpu_learner._collate stacks the keys of the first,
    bot/graph_enc.py captures by key): width > 0 = the net reads the record: a tape without it gets zeros (flag 0: the record's path is
    shut, exactly as it was played); width 0 = the net has no record layer: the key is dropped; None = keep what the tapes have, zeros
    where one lacks it (the width of the others). A record of another width is refused (a layout change). Returns how many were filled."""
    if width is None:
        ws = {int(np.asarray(d["enc"]["seen"]).shape[-1]) for d in decs if "seen" in d["enc"]}
        if not ws:
            return 0
        if len(ws) > 1:
            raise ValueError(f"seen_mem: tapes with records of widths {sorted(ws)} in one batch")
        width = ws.pop()
    filled = 0
    for d in decs:
        e = d["enc"]
        if not width:
            e.pop("seen", None)
            continue
        s = e.get("seen")
        if s is None:
            e["seen"] = np.zeros(width, np.float32)
            filled += 1
        elif np.asarray(s).shape != (width,):
            raise ValueError(f"seen_mem: a tape's record has shape {np.asarray(s).shape}, the net reads {width}")
    return filled


def strip_seen(cfg: dict) -> dict:
    """The cfg without the record (the cfg the actors had before the switch: bot/impala.py accepts both during it)."""
    return {k: v for k, v in cfg.items() if k != "seen"}


def pad_opt_state(sd: dict, group: int, n_new: int) -> dict:
    """An optimizer state_dict saved before n_new parameters were appended to param group `group` (the record layer, added by surgery
    at the end of the net's parameters): the same dict with n_new fresh ids at the end of that group, so torch's positional
    load_state_dict maps every old moment to its old parameter and the new parameters start with no state (AdamW's fresh moments)."""
    groups = [dict(g) for g in sd["param_groups"]]
    used = [i for g in groups for i in g["params"]]
    nxt = (max(used) + 1) if used else 0
    groups[group]["params"] = list(groups[group]["params"]) + list(range(nxt, nxt + int(n_new)))
    return {"state": sd["state"], "param_groups": groups}
