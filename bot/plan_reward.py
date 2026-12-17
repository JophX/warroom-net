"""AlphaStar's z pseudo-rewards for RL, on the plan the bot is given (--plan: a top player's winning game, imitate.pick_plan).

Source: Vinyals et al. 2019, "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 575, 350-354.
  Methods, Reinforcement learning: "pseudo-rewards ... measure the edit distance between sampled and executed build orders, and the
  Hamming distance between sampled and executed cumulative statistics. Each type of pseudo-reward is active (that is, non-zero) with
  probability 25%, and separate value functions and losses are computed for each pseudo-reward."
  Supplementary Data, detailed-architecture.txt ("Build Order / Built Units / Upgrades / Effects Split VTrace Actor-Critic, TDLambda
  Loss"; read from the copy in liuruoze/mini-AlphaStar res/pseudcode/, docs/research/alphastar.md):
    - build order: the negative Levenshtein distance between the human build order and the agent's; "a reward is given whenever the
      agent's build order changes"; no time decay; relative weights 4.0 policy, 1.0 baseline;
    - built units / upgrades / effects: the Hamming distance between what the human replay holds and what the agent made; "after 8
      minutes the reward is multiplied by 0.5, after 16 minutes by an additional 0.5, after 24 minutes there are no more rewards";
      relative weights 6.0 policy, 1.0 baseline; no UPGO for any pseudo-reward (UPGO is the win-loss stream's only).
  The reward of a step is the change of the negative, normalised distance, as the open reimplementation computes it (opendilab
  DI-star, distar/agent/default/agent.py _update_fake_reward: reward = new - old of -distance / norm, norm = the target's length).

Streams (STREAMS), each a potential Phi over the bot's own plan so far; a step's reward is Phi after it minus Phi before it:
  build_order  Phi = -lev(z_bo, a_bo) / |z_bo|. z_bo: the plan's first 20 constructed units and buildings, in order (AlphaStar's
               build order is the first 20 constructed entities; upgrades are in the statistic: imitate.first_units_np, the z_rep
               "alphastar" rule). a_bo: the bot's own first |z_bo| units and buildings. Over a game the rewards sum to
               1 - lev(z_bo, a_bo at the end) / |z_bo|, in [0, 1]. Types only: AlphaStar's location-aware substitution cost (0.8 at
               "two gateways") has no measured counterpart here, so it is left out, as DI-star's bo_distance.
  built_units  Phi = -|z_u xor a_u| / |z_u|: the plan's cumulative statistic over templates (every unit and building the player
               made in the whole game, imitate.plan_of) against the bot's so far; a change at game time t is weighted by decay(t).
  upgrades     the same over upgrades. Capture Building, TOW and every other upgrade are rewarded only through the plan that holds them.
  AlphaStar's fourth stream, effects, has no counterpart: our z (plan_of) holds templates and upgrades only.

What "made" means is the plan's own rule, by construction. PlanTrack IS imitate.MadeCount (the counts behind the v7 policy's done
flags, the same in training and play), plus the ordered list of things made, net of cancels (a cancel takes back the newest made
instance of its thing: imitate.cancelled_rows' rule) and of orders the game refused (MadeCount.refused). Fed a pro's file through
imitate._made_orders, PlanTrack ends with exactly that file's own plan_v7 bo and cum, so a pro on its own plan reaches the maximum
(0) of every potential (tests/test_plan_reward.py on real pro files).

Timing in play: imitate.Policy calls refused() at a decision when the game refused the previous order, then order() for the order it
sends. Phi "before" a decision is read at that decision's order() call (pre_seq), so a refused order's change and its take-back both
land on the decision that sent it and cancel out (bot/segment.py: Segmenter.pseudo_*).
"""
from __future__ import annotations

import numpy as np

from bot.imitate import MadeCount, first_units_np, _made_orders

STREAMS = ("build_order", "built_units", "upgrades")
N_STREAMS = len(STREAMS)
N_BO_AS = 20                       # AlphaStar: the first 20 constructed entities
P_ACTIVE = 0.25                    # AlphaStar Methods: each pseudo-reward is active with probability 25%
# AlphaStar's relative policy weights 4 : 6 : 6 (win-loss 1), scaled by 1/16 so that a game won is always worth more than a game
# lost: every stream's return is at most 1, so all three active add at most 0.25 + 0.375 + 0.375 = 1.0, half the +1 / -1 swing
W_PG_ALPHASTAR = (4.0, 6.0, 6.0)
W_SCALE = 1.0 / 16.0
W_PG = tuple(w * W_SCALE for w in W_PG_ALPHASTAR)
DECAY_EDGES_S = (8 * 60.0, 16 * 60.0, 24 * 60.0)       # detailed-architecture.txt: x0.5 after 8 min, x0.25 after 16, 0 after 24


def decay(t_s: float) -> float:
    """AlphaStar's time factor of the cumulative-statistics rewards at game time t_s (seconds; frames / 60)."""
    a, b, c = DECAY_EDGES_S
    return 1.0 if t_s < a else 0.5 if t_s < b else 0.25 if t_s < c else 0.0


def levenshtein(a, b) -> int:
    """The edit distance (unit insert, delete and substitute costs) between two sequences."""
    a, b = list(a), list(b)
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


class Target:
    """The sampled plan's z: its build order (first 20 units and buildings, template indices in order) and its cumulative statistic
    split into templates and upgrades (sets of vocabulary indices). bo (N, 2) [kind, index] and cum (n_tmpl + n_upg,) as the plan
    libraries hold them (imitate.plan_of)."""

    def __init__(self, bo, cum, n_tmpl: int, n_upg: int, n_bo: int = N_BO_AS):
        f = first_units_np(np.asarray(bo), n_bo)
        self.bo = [int(i) for k, i in f if int(k) == 1]
        c = np.asarray(cum).astype(bool)
        if c.shape[0] != n_tmpl + n_upg:
            raise ValueError(f"cum has {c.shape[0]} entries, the vocabulary {n_tmpl} + {n_upg}")
        self.units = {int(i) for i in np.nonzero(c[:n_tmpl])[0]}
        self.upgs = {int(i) for i in np.nonzero(c[n_tmpl:])[0]}
        self.n_tmpl, self.n_upg = int(n_tmpl), int(n_upg)

    def sizes(self) -> tuple[int, int, int]:
        return len(self.bo), len(self.units), len(self.upgs)

    def has(self) -> np.ndarray:
        """Per stream: the plan has something to follow (an empty target gives no reward)."""
        return np.array([n > 0 for n in self.sizes()], bool)


def made_sets(seq, n_tmpl: int, n_upg: int):
    """A made list [(kind, index)] -> (its units and buildings in order, the template set, the upgrade set), as plan_of reads it."""
    units = [i for k, i in seq if k == 1]
    return units, {i for i in units if 0 <= i < n_tmpl}, {i for k, i in seq if k == 2 and 0 <= i < n_upg}


def potentials(seq, tg: Target) -> np.ndarray:
    """Phi per stream of a made list against a target: -distance / the target's size (0 for an empty target)."""
    units, su, sg = made_sets(seq, tg.n_tmpl, tg.n_upg)
    nb, nu, ng = tg.sizes()
    out = np.zeros(N_STREAMS, np.float64)
    if nb:
        out[0] = -levenshtein(units[:nb], tg.bo) / nb
    if nu:
        out[1] = -len(su ^ tg.units) / nu
    if ng:
        out[2] = -len(sg ^ tg.upgs) / ng
    return out


def step_reward(phi_before: np.ndarray, phi_after: np.ndarray, t_s: float) -> np.ndarray:
    """One step's pseudo-rewards: the change of each potential, the statistic streams weighted by decay at the step's time."""
    d = np.asarray(phi_after, np.float64) - np.asarray(phi_before, np.float64)
    d[1:] *= decay(t_s)
    return d


class PlanTrack(MadeCount):
    """imitate.MadeCount with the order of what was made: the counts (and so the v7 done flags) are MadeCount's own, unchanged.
    seq: the things made, in order, net of cancels (the newest instance goes) and of refused orders. pre_seq: seq as it was when the
    latest order() call began (after the previous order's refusal, if any, was taken back); calls counts order() calls. events: every
    count change as [kind, index, +1/-1, t] (t stamped by the caller, None until then); a refused change is removed."""

    def __init__(self, base: MadeCount | None = None):
        super().__init__()
        if base is not None:
            if any(v for v in base.n.values()):
                raise ValueError("PlanTrack starts from an empty MadeCount (its order is not known otherwise)")
        self.seq: list = []
        self.pre_seq: list = []
        self.calls = 0
        self._undo = None
        self.events: list = []

    def order(self, typ: int, tmpl):
        self.pre_seq = list(self.seq)
        self.calls += 1
        self._undo = None
        key = super().order(typ, tmpl)
        if key is None or self.last is None:
            return key
        _, d = self.last
        if d > 0:
            self.seq.append(key)
            self._undo = ("pop",)
        else:
            j = len(self.seq) - 1 - self.seq[::-1].index(key)      # MadeCount allowed the cancel, so an instance is there
            self.seq.pop(j)
            self._undo = ("insert", j, key)
        self.events.append([key[0], key[1], int(d), None])
        return key

    def refused(self):
        if self.last is not None and self._undo is not None:
            if self._undo[0] == "pop":
                self.seq.pop()
            else:
                self.seq.insert(self._undo[1], self._undo[2])
            if self.events:
                self.events.pop()
        self._undo = None
        super().refused()

    def stamp(self, t_s: float) -> None:
        for e in self.events:
            if e[3] is None:
                e[3] = float(t_s)

    def first_made(self) -> dict:
        """(kind, index) -> the game time it was first made (and still is at the end: things made and cancelled are left out)."""
        alive = set(self.seq)
        out = {}
        for k, i, d, t in self.events:
            if d > 0 and (k, i) in alive and (k, i) not in out:
                out[(k, i)] = t
        return out


def file_track(d) -> tuple[PlanTrack, list]:
    """A file's made orders through PlanTrack, exactly as the plan library reads them (imitate._made_orders over keep_rows with the
    upgrade clicks the game refused left out, cancels named by file_plan_inputs). -> (the track, [(row, pre_seq potential input,
    seq after)] per made-order row, for callers that score per decision)."""
    from bot.imitate import keep_rows, file_plan_inputs
    typ, tm = d["type"].astype(np.int64), d["tmpl"].astype(np.int64)
    keep, _ = keep_rows(d, typ, upgrades=True)
    uk, ui = file_plan_inputs(d, len(typ))
    tr = PlanTrack()
    fr = d["frame"].astype(np.int64)
    steps = []
    for r, t, th in _made_orders(typ, tm, keep, uk, ui):
        tr.order(t, th)
        tr.stamp(fr[r] / 60.0)
        steps.append(r)
    return tr, steps


def file_returns(d, tg: Target) -> dict:
    """The pseudo-returns a file's player earns against target tg, decision by decision as play would hand them out: Phi before
    each decision's order, the change landing on that decision with decay at its time. -> {"ret": [3] (decayed sums), "ret_raw": [3]
    (undecayed), "phi_end": [3], "phi0": [3], "events": n reward-carrying decisions, "r": (n_decisions, 3) per decision}."""
    from bot.imitate import keep_rows, file_plan_inputs
    typ, tm = d["type"].astype(np.int64), d["tmpl"].astype(np.int64)
    n = len(typ)
    keep, _ = keep_rows(d, typ, upgrades=True)
    uk, ui = file_plan_inputs(d, n)
    fr = d["frame"].astype(np.int64)
    by_row = {r: (t, th) for r, t, th in _made_orders(typ, tm, keep, uk, ui)}
    tr = PlanTrack()
    phi0 = potentials([], tg)
    r = np.zeros((n, N_STREAMS), np.float64)
    raw = np.zeros(N_STREAMS, np.float64)
    phi = phi0.copy()
    for i in range(n):
        if i in by_row:
            t, th = by_row[i]
            tr.order(t, th)
            tr.stamp(fr[i] / 60.0)
            new = potentials(tr.seq, tg)
            r[i] = step_reward(phi, new, fr[i] / 60.0)
            raw += new - phi
            phi = new
    return {"ret": r.sum(0), "ret_raw": raw, "phi_end": phi, "phi0": phi0, "events": int((np.abs(r) > 0).any(1).sum()), "r": r,
            "track": tr}


def active_streams(g: int, p: float = P_ACTIVE, seed: int = 77) -> np.ndarray:
    """Which pseudo-rewards a game has, each with probability p (AlphaStar Methods), drawn from the game number alone so a rerun of
    the game draws the same."""
    return np.random.default_rng([int(g), int(seed)]).random(N_STREAMS) < float(p)


def bound_check(w=W_PG) -> float:
    """The most a game's weighted pseudo-returns can add: sum(w) (1.0 with W_PG). Every stream's return is at most 1: Phi starts at
    -1 (nothing made: the distance is the target's whole size) and is at most 0; with decay too, as each thing of the target adds at
    most +1/|z| at its first making (decay never grows) and each later toggle of it alternates sign at a factor no larger.
    There is no lower bound by construction (the published distances are unclipped): every distinct thing made that the plan lacks
    costs 1/|z| at the time it is made. A won game is worth more than any lost one while the weighted returns' spread is under the
    win-loss swing (2): measured on 217 v7 games -0.31 .. 0.88 (tools/rl/pseudo_offline.py); the actors record each game's raw
    returns (rl_actor's pseudo_raw) so the spread is watched in every run."""
    return float(sum(w))
