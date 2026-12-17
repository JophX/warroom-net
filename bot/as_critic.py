"""AlphaStar's privileged value function ("Winloss Baseline") for system 3's learner: training only, never the policy's.

Source: Vinyals et al. 2019, "Grandmaster level in StarCraft II using multi-agent reinforcement learning", Nature 575, 350-354.
  Methods, "Value and policy updates": "To decrease variance of the value estimates, we also use the opponent's observations as input to
  the value functions (ablation in Fig. 3K). Note that these are only used during training, as value functions are unnecessary during
  evaluation." Fig. 3K: average win rate 82% with opponent info v 22% without.
  Supplementary Data, detailed-architecture.txt (Nature MOESM2), "Winloss Baseline": inputs prev_state, scalar_features,
  opponent_observations, cumulative_score, action_type, lstm_output. "The used observations are lstm_output, agent_statistics,
  unit_counts_bow, upgrades, beginning_build_order, and cumulative_statistics (excluding upgrades and spell effects) from
  scalar_features, processed (except for lstm_output which is used as is) the same way as in the Scalar Encoder. cumulative_score, as a
  1D tensor of values, is processed like agent_statistics. The baseline extracts those same observations from opponent_observations.
  These features are all concatenated together ..., passed through a linear of size 256, then passed through 16 ResBlocks with 256
  hidden units and layer normalization, passed through a ReLU, then passed through a linear with 1 hidden unit. This baseline value is
  transformed by ((2.0 / PI) * atan((PI / 2.0) * baseline))". Scalar Encoder: agent_statistics "log(agent_statistics + 1) and passing
  through a linear of size 64 and a ReLU"; unit_counts_bow "embedded by square rooting, passing through a linear layer, and passing
  through a ReLU" (size not stated: 128 here); upgrades "the boolean vector ... embedded through a linear of size 128 and a ReLU".
  The baseline is updated with TD(lambda), lambda 0.8, weight 10 (the policy with V-trace and UPGO, weight 1 each).

What ours reads (the engine's ground truth of BOTH sides, <session>.samples.jsonl every 30 game s: bot/adjudicate.py), per side:
  agent_statistics   log1p of cash, money spent, buildings, units, power made, power used, completed upgrades          (7)
  cumulative_score   log1p of money collected so far (cash + spent) and of what was collected in the last 120 s / 300 s (3)
  unit_counts_bow    sqrt of the count of every unit AND structure template (the engine's template index, the policy's n_tmpl)
  upgrades           1 per completed upgrade (the engine's upgrade index, the policy's n_upg)
and misc: game time / 2400, the sample's age min(tau - t, 60) / 30, a has-sample flag (zeros before the first sample).
No name is picked: every template and upgrade index is an input, the weights are learned. beginning_build_order and the
cumulative_statistics of AlphaStar are the bot's own plan z, which the policy's core (c, "lstm_output used as is") already reads; the
game AI has no z. Not available from the samples (an engine change): destroyed value, idle production and work time.

The v1 inputs of the RL worker's frozen segment format (bot/priv_critic.py, body["priv"], F = 109: the adjudication predictor's
standardised features, its logit / 10, a flag) go in as one group with the same network (SPEC_V1), so the published architecture can sit
behind impala's V_P(c, priv) call with either format.

Isolation: the module reads c.detach() and the privileged vector only; nothing here is imported by the play path (bot/imitate.py,
bot/online.play), and its parameters are never in the policy's optimizer group (tests/test_as_critic.py).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

STATS = ("cash", "spent", "buildings", "units", "power_made", "power_used")
N_STATS = len(STATS) + 1                       # + completed upgrades
N_SCORE = 3
SCORE_BACK_S = (120.0, 300.0)
T_NORM = 2400.0


def spec_v1(F: int = 109) -> dict:
    """The RL worker's segment vector (bot/priv_critic.py) as one group."""
    return {"v": 1, "groups": [["adj", int(F), 256]], "misc": 0}


def spec_v2(n_tmpl: int, n_upg: int) -> dict:
    """AlphaStar's per-side scalar features from the raw samples (featurize_v2); n_tmpl / n_upg from the policy's cfg."""
    g = []
    for s in ("own", "foe"):
        g += [[f"{s}_stats", N_STATS, 64], [f"{s}_score", N_SCORE, 64], [f"{s}_bow", int(n_tmpl), 128], [f"{s}_upg", int(n_upg), 128]]
    return {"v": 2, "groups": g, "misc": 3, "n_tmpl": int(n_tmpl), "n_upg": int(n_upg)}


def width(spec: dict) -> int:
    return sum(int(w) for _, w, _ in spec["groups"]) + int(spec.get("misc", 0))


# ------------------------------------------------------------------------------------------------------------------------ features
def _W(s: dict) -> float:
    return float(s.get("cash") or 0) + float(s.get("spent") or 0)


def _side_vec(trace: list, j: int, side: int, n_tmpl: int, n_upg: int, oov: list):
    s = trace[j][side]
    stats = [float(s.get(k) or 0) for k in STATS] + [float(len(s.get("upgrades") or []))]
    W = _W(s)
    score = [W]
    for back in SCORE_BACK_S:
        t0 = trace[j][0] - back
        i = j
        while i > 0 and trace[i][0] > t0 + 1e-6:
            i -= 1
        score.append(max(0.0, W - _W(trace[i][side])))
    bow = np.zeros(n_tmpl, np.float32)
    for key in ("unit_types", "structures"):
        for a, b in (s.get(key) or []):
            a = int(a)
            if 0 <= a < n_tmpl:
                bow[a] += float(b)
            else:
                oov[0] += 1
    upg = np.zeros(n_upg, np.float32)
    for u in (s.get("upgrades") or []):
        u = int(u)
        if 0 <= u < n_upg:
            upg[u] = 1.0
        else:
            oov[0] += 1
    return [np.log1p(np.maximum(np.asarray(stats, np.float64), 0.0)).astype(np.float32), np.log1p(np.asarray(score, np.float64)).astype(np.float32),
            np.sqrt(bow), upg]


def featurize_v2(trace: list, j: int, tau: float, spec: dict, oov=None) -> np.ndarray:
    """The v2 vector a decision at game time tau may see, from trace sample j (the latest one with t <= tau; -1 = none yet: zeros).
    trace: [(t, own, foe)] as bot/adjudicate.read_samples gives it. Only samples 0..j are read (no future state)."""
    oov = oov if oov is not None else [0]
    F = width(spec)
    if j < 0:
        out = np.zeros(F, np.float32)
        out[-3] = min(float(tau), T_NORM) / T_NORM
        return out
    assert trace[j][0] <= tau + 1e-6, "a privileged sample from after the decision"
    parts = []
    for side in (1, 2):
        parts += _side_vec(trace, j, side, spec["n_tmpl"], spec["n_upg"], oov)
    parts.append(np.asarray([min(float(tau), T_NORM) / T_NORM, min(float(tau) - float(trace[j][0]), 60.0) / 30.0, 1.0], np.float32))
    return np.concatenate(parts).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------------ network
class ResBlock(nn.Module):
    """A pre-norm residual MLP block of `w` units with layer normalization (detailed-architecture.txt: "16 ResBlocks with 256 hidden units
    and layer normalization"; the block's inner order is not stated there). The second linear starts at zero, so a block starts as the
    identity."""

    def __init__(self, w: int):
        super().__init__()
        self.n1, self.l1, self.n2, self.l2 = nn.LayerNorm(w), nn.Linear(w, w), nn.LayerNorm(w), nn.Linear(w, w)
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, x):
        return x + self.l2(torch.relu(self.n2(self.l1(torch.relu(self.n1(x))))))


class ASBaseline(nn.Module):
    """V(c, priv) in (-1, 1): AlphaStar's Winloss Baseline. c = the policy's core ("lstm_output used as is", detached by the caller or
    here), priv = [groups..., misc] (spec_v1 / spec_v2). Each group: Linear(w, e) + ReLU; concat with c and misc -> Linear(., 256) ->
    n_res ResBlocks (256, LayerNorm) -> ReLU -> Linear(256, 1) -> (2/pi) atan((pi/2) x). use_priv False: the same network on c alone
    (the "without opponent info" arm of Fig. 3K)."""

    def __init__(self, d: int, spec: dict, width_: int = 256, n_res: int = 16, use_priv: bool = True):
        super().__init__()
        self.spec, self.d, self.use_priv = dict(spec), int(d), bool(use_priv)
        self.sizes = [int(w) for _, w, _ in spec["groups"]]
        self.misc = int(spec.get("misc", 0))
        self.emb = nn.ModuleList([nn.Linear(w, e) for _, w, e in spec["groups"]]) if use_priv else nn.ModuleList()
        n_in = d + ((sum(int(e) for _, _, e in spec["groups"]) + self.misc) if use_priv else 0)
        self.inp = nn.Linear(n_in, width_)
        self.blocks = nn.Sequential(*[ResBlock(width_) for _ in range(int(n_res))])
        self.out = nn.Linear(width_, 1)

    def features(self, c: torch.Tensor, priv=None) -> torch.Tensor:
        x = [c.detach().float()]
        if self.use_priv:
            p = priv.detach().float()
            o = 0
            for w, lin in zip(self.sizes, self.emb):
                x.append(torch.relu(lin(p[..., o:o + w])))
                o += w
            if self.misc:
                x.append(p[..., o:o + self.misc])
        return torch.cat(x, -1)

    def forward(self, c: torch.Tensor, priv=None) -> torch.Tensor:
        h = torch.relu(self.blocks(self.inp(self.features(c, priv))))
        return (2.0 / math.pi) * torch.atan((math.pi / 2.0) * self.out(h).squeeze(-1))


def td_lambda_targets(rewards, discounts, lambdas, values, next_values, mask) -> torch.Tensor:
    """AlphaStar's value target: TD(lambda) with no off-policy correction (Methods: "the value estimates are updated using TD(lambda),
    which does not apply off-policy corrections"; lambda 0.8 per agent step in detailed-architecture.txt). bot/vtrace.vtrace's recursion
    with pi = mu (rho = 1, c_t = lambda_t): G_t = r_t + gamma_t ((1 - lambda_t) V_{t+1} + lambda_t G_{t+1}), bootstrapped from next_V at a
    segment's last step. lambdas [B, T]: the learner's semi-Markov lambda_t (vtrace.step_discounts) of the chosen lambda."""
    from bot import vtrace as VT
    z = torch.zeros_like(torch.as_tensor(rewards, dtype=torch.float32))
    out = VT.vtrace(z, z, rewards, discounts, lambdas, values, next_values, mask, rho_bar=1.0, c_bar=1.0, pg_rho_bar=1.0)
    return out["vs"]
