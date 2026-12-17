"""Wen et al. 2020's copycat fix on v7's architecture: the target-conditioned adversary (TCA).

Source: Chuan Wen, Jierui Lin, Trevor Darrell, Dinesh Jayaraman, Yang Gao, "Fighting Copycat Agents in Behavioral Cloning from
Observation Histories", NeurIPS 2020, arXiv:2010.14876 (read from the arXiv PDF, 5 Nov 2026). What is adopted, by section:

- Sec. 5, "Adversarial Nuisance Variable Prediction" and "Target-Conditioned Adversary (TCA)". The policy is F(E(o~_t)), with
  the embedding e_t = E(o~_t). An adversary D predicts the previous action a_{t-1} from e_t, "with the target a_t as an
  additional conditioning input", and E is trained to maximise H(a_{t-1} | e_t, a_t). So only the information about a_{t-1}
  that is not shared with a_t is removed: "no information about the target variable a_t is forcibly removed from the
  embedding".
- Sec. 5, the objective:
      min_{E,F} max_D V = E[L(F(e_t), a_t)] + lambda KL(p_E(e_t) || N(0, I)) - alpha L(D(mu_e, a_t), a_{t-1}),
  "where L is an appropriate regression loss, such as the mean squared error". Our actions are discrete, so L is the
  cross-entropy, the log-likelihood behaviour cloning already maximises (Sec. 3). F keeps v7's own losses unchanged.
- Appendix 10.2, Algorithm 1. For each minibatch: (1) update theta_E and theta_F by descending dV/dtheta (D fixed); (2) add
  noise eps ~ N(0, sigma^2 I) to e "in the computation graph"; (3) update theta_D by ascending dV/dtheta_D, which is
  descending D's own loss. E,F and D have separate learning rates (Sec. 5, "Implementation Details"; App. 10.5.2: lr_EF 2e-4,
  lr_D 2e-4 to 5e-4, alpha 2, lambda 1e-3; D's embedding noise std 1.5-2.0 in four environments, none in Hopper and Walker2d).
- Appendix 10.2, Fig. 8: D is a 2-layer MLP on [e_t, a_t] ("300 + action dim"). It predicts a_{t-1} only.
- (5 Nov, it12b) v7's action includes its timing: the delay head predicts the frames to the next kept order, and the "gap"
  input at t is the previous kept order's delay (bot.imitate PACE_KEPT: gap_t = delay_{t-1}). With prev="type+item+delay",
  a_{t-1} is the previous order's type, item and delay bin, and a_t, D's conditioning input, the current order's type, item
  and delay bin (bins: bot.imitate DELAY_BINS, the coarse delay head's 24). The rally audit (docs/BASE_MODEL_AUDIT.md sec. 9,
  branch rally audit) found v7's excess rally runs through gap x prev type: blanking either input removes it.

NOT adopted here: the information bottleneck (IB). The paper's own ablation "Ours w/o IB" (TCA alone, Table 2) is nearly as
good as the full method. Sec. 6.3, Q2: "the target-conditioned adversary is the most important component of our approach".
Table 3: TCA alone leaves a_{t-1} "no easier to predict than from a_t alone". In the implementation the IB is a second stage
on the TCA-trained encoder (App. 10.2, Fig. 9: IB-F). It would make e_t a sample, which changes what play and RL read. It is
the next step only if TCA alone fails for a reason the IB addresses.

Mapping onto v7 (bot/imitate.py Net):
- E is the trunk plus the memory core, Net.encode then Net.remember, giving h_t (B*T, d). Every head reads h_t: the type
  head directly, the others through ctx = h_t + type_emb(type) + ... D reads h_t. Without the IB, mu_e = e_t = h_t.
- F is every head, trained with v7's losses (bot.imitate.losses): the prediction loss stays.
- An action's discrete identity is its type plus its item (action_item). a_t is the label order's. a_{t-1} is the previous
  kept order's: the order the "prev" input holds (PACE_KEPT: the file's previous kept row, Data's prev_type_true and
  prev_item). With prev="type", D predicts the previous type only.
- alpha is in units of the type head's loss weight. Under --recipe the type head enters v7's loss as RECIPE_W["type"] /
  RECIPE_SUM x CE, so -alpha x w_type x CE_D is added, and alpha 1 weighs D's cross-entropy as much as the type head's. The
  paper's alpha 2 is for MSE on MuJoCo's continuous actions. docs/WEN_TCA.md derives the value used here from the pro data.
- D's parameters are separate from the Net. The checkpoint's "state" holds the same tensors as v7's, so play, RL, the tapes
  and the gates load it unchanged. D and its settings are kept under the checkpoint's top-level key "wen_tca".
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PREV_MODES = ("type", "type+item", "type+item+delay")
NOISE_SCALES = ("abs", "std")


def action_item(typ: torch.Tensor, tmpl: torch.Tensor, arg: torch.Tensor | None, n_tmpl: int, n_upg: int,
                template_types: torch.Tensor, upgrade_types: torch.Tensor) -> torch.Tensor:
    """(B,) the item of each order's discrete identity: 0 = none; 1 + template for a template order (queue_unit, construct,
    cancel_unit: the template head's rows, bot.imitate.losses is_t); 1 + n_tmpl + upgrade for queue_upgrade / cancel_upgrade
    (the upgrade head's rows: the batch keeps the upgrade in "tmpl"); 1 + n_tmpl + n_upg + arg for an arg row (power, science,
    weapon slot, a guard_arg model's guard mode)."""
    item = torch.zeros_like(typ)
    if arg is not None:
        item = torch.where(arg >= 0, 1 + n_tmpl + n_upg + arg, item)
    has = tmpl >= 0
    item = torch.where(torch.isin(typ, upgrade_types.to(typ.device)) & has, 1 + n_tmpl + tmpl, item)
    item = torch.where(torch.isin(typ, template_types.to(typ.device)) & has, 1 + tmpl, item)
    return item


class TCAdversary(nn.Module):
    """D(mu_e, a_t) -> a_{t-1} (Wen et al. 2020, App. 10.2, Fig. 8): a 2-layer MLP on the embedding concatenated with the
    current action (one-hot type, one-hot item), giving the previous type's logits (n_types + 1: the last class is "no
    previous order", a game's first decision) and, with items, the previous item's logits. The hidden layer has the type
    head's shape (bot.imitate.mlp: Linear, GELU, Linear, width d), so D can read what the type head can read."""

    def __init__(self, d: int, n_types: int, n_items: int, hidden: int, items: bool, n_delay: int = 0):
        super().__init__()
        self.n_types, self.n_items, self.items, self.n_delay = int(n_types), int(n_items), bool(items), int(n_delay)
        n_out = self.n_types + 1 + (self.n_items if self.items else 0) + self.n_delay
        self.mlp = nn.Sequential(nn.Linear(d + self.n_types + self.n_items + self.n_delay, hidden), nn.GELU(), nn.Linear(hidden, n_out))

    def forward(self, h: torch.Tensor, a_type: torch.Tensor, a_item: torch.Tensor, a_delay: torch.Tensor | None = None):
        """-> (previous type logits, previous item logits or None) and, with n_delay, the previous delay bin's logits too."""
        xs = [h, F.one_hot(a_type.long(), self.n_types).to(h.dtype), F.one_hot(a_item.long(), self.n_items).to(h.dtype)]
        if self.n_delay:
            xs.append(F.one_hot(a_delay.long(), self.n_delay).to(h.dtype))
        out = self.mlp(torch.cat(xs, -1))
        k = self.n_types + 1 + (self.n_items if self.items else 0)
        lt, li = out[:, :self.n_types + 1], (out[:, self.n_types + 1:k] if self.items else None)
        return (lt, li, out[:, k:]) if self.n_delay else (lt, li)


class WenTCA:
    """The adversary and its update (Algorithm 1), beside the trainer's Net and optimiser.

    Per micro-batch: loss_ef, logs = terms(h, b), with h the memory core's output of the kept rows. The trainer adds loss_ef to
    v7's loss and backpropagates it (step 1: E,F descend V with D fixed: D's parameters enter detached, so the gradient
    -alpha w dCE_D/dh reaches only the encoder). Then backward_d(accum) (step 3: D's own cross-entropy on h detached, plus
    N(0, noise^2) noise, step 2). At the optimiser step boundary, step()."""

    def __init__(self, d: int, n_types: int, n_items: int, alpha: float, lr_d: float = 4e-4, noise: float = 0.0,
                 prev: str = "type+item", hidden: int | None = None, w_type: float = 1.0, device="cpu",
                 template_types=(), upgrade_types=(), n_tmpl: int = 0, n_upg: int = 0, noise_scale: str = "abs",
                 delay_bins=None):
        if prev not in PREV_MODES:
            raise ValueError(f"prev {prev!r}: one of {PREV_MODES}")
        if noise_scale not in NOISE_SCALES:
            raise ValueError(f"noise_scale {noise_scale!r}: one of {NOISE_SCALES}")
        # noise_scale "std": D's input noise per dimension is noise x that dimension's std over the rows seen (an EMA of the
        # micro-batches' variance, momentum 0.99). The paper's 1.5-2.0 (Table 6) is in its own embedding's units, and h_t's
        # spread differs per dimension. "abs": noise is the std itself (the paper's literal form)
        self.noise_scale, self.h_var = noise_scale, None
        if not alpha >= 0.0:
            raise ValueError(f"alpha {alpha}: >= 0")
        self.alpha, self.lr_d, self.noise, self.prev, self.w_type = float(alpha), float(lr_d), float(noise), prev, float(w_type)
        self.n_types, self.n_items, self.n_tmpl, self.n_upg = int(n_types), int(n_items), int(n_tmpl), int(n_upg)
        self.template_types = torch.tensor(sorted(template_types), dtype=torch.long)
        self.upgrade_types = torch.tensor(sorted(upgrade_types), dtype=torch.long)
        # prev "type+item+delay": the bins of the delay (a_t) and the gap (a_{t-1}'s delay), in frames (bot.imitate DELAY_BINS)
        if prev == "type+item+delay" and delay_bins is None:
            raise ValueError("prev type+item+delay: needs delay_bins")
        self.delay_bins = torch.as_tensor(delay_bins, dtype=torch.long) if prev == "type+item+delay" else None
        self.n_delay = len(self.delay_bins) if self.delay_bins is not None else 0
        self.D = TCAdversary(d, n_types, n_items, hidden or d, items=prev != "type", n_delay=self.n_delay).to(device)
        self.opt = torch.optim.Adam(self.D.parameters(), lr=self.lr_d)
        self.pending = None
        # the base rate, online: counts of (current type, previous type) over the rows seen so far; their plug-in
        # -log P(prev type | current type) is what an adversary with a_t alone achieves (Wen et al. Table 3's "a_t" column).
        # Kept on the trainer's device: no host read-back per micro-batch
        self.pair = torch.ones(self.n_types, self.n_types + 1, dtype=torch.float64, device=device)       # add-one smoothing
        # and of (current delay bin, previous delay bin): -log P(prev bin | current bin), the delay part's base rate
        self.pair_g = torch.ones(self.n_delay, self.n_delay, dtype=torch.float64, device=device) if self.n_delay else None

    @classmethod
    def from_net(cls, net, alpha: float, **kw):
        from bot import imitate as I
        if kw.get("prev") == "type+item+delay":
            kw.setdefault("delay_bins", I.DELAY_BINS.tolist())
        return cls(net.d, I.T, alpha=alpha, **item_spec(net), **kw)

    def settings(self) -> dict:
        return {"alpha": self.alpha, "lr_d": self.lr_d, "noise": self.noise, "noise_scale": self.noise_scale, "prev": self.prev,
                "w_type": self.w_type, "delay_bins": None if self.delay_bins is None else self.delay_bins.tolist(),
                "n_types": self.n_types, "n_items": self.n_items, "source": "Wen et al. 2020 TCA (bot/wen_tca.py)"}

    def items_of(self, b: dict) -> torch.Tensor:
        return action_item(b["type"], b["tmpl"], b.get("arg"), self.n_tmpl, self.n_upg, self.template_types, self.upgrade_types)

    def delay_bin(self, frames: torch.Tensor) -> torch.Tensor:
        """Frames -> bin (bot.imitate.delay_bin's rule: the last edge <= frames, frames clamped to 0-600)."""
        e = self.delay_bins.to(frames.device)
        return (torch.bucketize(frames.clamp(0, 600), e, right=True) - 1).clamp(0, len(e) - 1)

    def _ce(self, lt, li, pt, pi):
        ce_t = F.cross_entropy(lt, pt.long())
        ce_i = F.cross_entropy(li, pi.long()) if li is not None else torch.zeros_like(ce_t)
        return ce_t, ce_i

    def terms(self, h: torch.Tensor, b: dict):
        """-> (loss_ef, logs). h (n, d): the encoder's output of the n kept rows; b: those rows' batch (type, tmpl, arg,
        prev_type_true, prev_item). loss_ef = -alpha w_type CE_D(D(h, a_t), a_{t-1}) with D's parameters detached."""
        at, ai = b["type"].long(), self.items_of(b)
        pt, pi = b["prev_type_true"].long(), b["prev_item"].long()
        ad = pg = None
        if self.n_delay:      # a_t's delay bin; a_{t-1}'s delay bin is the gap's (the true one: a blanked input never changes it)
            ad, pg = self.delay_bin(b["delay"]), self.delay_bin(b.get("gap_true", b["gap"]).round().long())
        with torch.autocast(device_type=h.device.type, enabled=False):
            hf = h.float()
            fixed = {k: v.detach() for k, v in self.D.named_parameters()}
            o1 = torch.func.functional_call(self.D, fixed, (hf, at, ai, ad))
            ce_t, ce_i = self._ce(o1[0], o1[1], pt, pi)
            ce_g = F.cross_entropy(o1[2], pg) if self.n_delay else torch.zeros_like(ce_t)
            lt = o1[0]
            adv = ce_t + ce_i + ce_g
            loss_ef = -(self.alpha * self.w_type) * adv
            o2 = self.D(self.noisy(hf.detach()), at, ai, ad)
            d_t, d_i = self._ce(o2[0], o2[1], pt, pi)
            loss_d = d_t + d_i + (F.cross_entropy(o2[2], pg) if self.n_delay else 0.0)
        self.pending = loss_d if self.pending is None else self.pending + loss_d
        with torch.no_grad():
            P = self.pair / self.pair.sum(1, keepdim=True)
            base = -torch.log(P[at, pt]).mean().float()
            self.pair.index_put_((at, pt), torch.ones(len(at), dtype=torch.float64, device=self.pair.device), accumulate=True)
            acc = (lt.argmax(1) == pt).float().mean()
            if self.n_delay:
                Pg = self.pair_g / self.pair_g.sum(1, keepdim=True)
                base_g = -torch.log(Pg[ad, pg]).mean().float()
                self.pair_g.index_put_((ad, pg), torch.ones(len(ad), dtype=torch.float64, device=self.pair_g.device), accumulate=True)
            else:
                base_g = torch.zeros_like(base)
        logs = {"tca_ce_t": ce_t.detach(), "tca_ce_i": ce_i.detach(), "tca_base_t": base, "tca_acc_t": acc, "tca_d": loss_d.detach(),
                "tca_ce_g": ce_g.detach(), "tca_base_g": base_g}
        return loss_ef, logs

    def noisy(self, hd: torch.Tensor) -> torch.Tensor:
        """Algorithm 1 step 2: D's training input, hd plus N(0, sigma^2) noise (sigma = noise, or noise x the dimension's std)."""
        if self.noise <= 0:
            return hd
        if self.noise_scale == "abs":
            return hd + self.noise * torch.randn_like(hd)
        with torch.no_grad():
            v = hd.var(0, unbiased=False) if len(hd) > 1 else torch.zeros_like(hd[0])
            self.h_var = v if self.h_var is None else 0.99 * self.h_var + 0.01 * v
        return hd + self.noise * self.h_var.sqrt() * torch.randn_like(hd)

    def backward_d(self, scale: float = 1.0) -> None:
        """D's gradient for this micro-batch (Algorithm 1 step 3): its own cross-entropy, on the encoder's output detached."""
        if self.pending is not None:
            (self.pending / scale).backward()
            self.pending = None

    def step(self) -> None:
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)

    def state_dict(self) -> dict:
        return {"settings": self.settings(), "D": self.D.state_dict(), "opt": self.opt.state_dict(), "pair": self.pair.clone(),
                "h_var": None if self.h_var is None else self.h_var.clone(),
                "pair_g": None if self.pair_g is None else self.pair_g.clone()}

    def load_state_dict(self, sd: dict) -> None:
        self.D.load_state_dict(sd["D"])
        if sd.get("opt"):
            self.opt.load_state_dict(sd["opt"])
        if sd.get("pair") is not None:
            self.pair = sd["pair"].clone().to(self.pair.device)
        if sd.get("h_var") is not None:
            self.h_var = sd["h_var"].clone().to(self.pair.device)
        if sd.get("pair_g") is not None and self.pair_g is not None:
            self.pair_g = sd["pair_g"].clone().to(self.pair.device)


def item_spec(net) -> dict:
    """A Net's action-item layout: n_items and action_item's other arguments (the template head's order types, the upgrade
    head's, and the template / upgrade counts)."""
    from bot import imitate as I
    return dict(n_items=1 + net.n_tmpl + net.n_upg + I.net_n_arg(net), n_tmpl=net.n_tmpl, n_upg=net.n_upg,
                template_types=sorted(I.TEMPLATE | {I.OT["cancel_unit"]}),
                upgrade_types=[I.OT["queue_upgrade"], I.OT["cancel_upgrade"]])


def items_of(spec: dict, b: dict) -> torch.Tensor:
    """(B,) each row's label item under item_spec(net)'s layout."""
    return action_item(b["type"], b["tmpl"], b.get("arg"), spec["n_tmpl"], spec["n_upg"],
                       torch.tensor(spec["template_types"], dtype=torch.long), torch.tensor(spec["upgrade_types"], dtype=torch.long))


def prev_rows(file_rows: list, n: int) -> torch.Tensor:
    """(n,) for each row, the row of its file's previous kept row (-1 for a file's first kept row and for rows not kept).
    file_rows: Data.file_rows, each file's kept rows in order (the order Streams walks a game, and "prev" is over)."""
    out = torch.full((n,), -1, dtype=torch.long)
    rows = [r.cpu().long() for r in file_rows if len(r)]
    if not rows:
        return out
    cat = torch.cat(rows)
    before = torch.cat([torch.full((1,), -1, dtype=torch.long), cat[:-1]])
    first = torch.zeros(len(cat), dtype=torch.bool)
    first[torch.cumsum(torch.tensor([0] + [len(r) for r in rows[:-1]]), 0)] = True
    before[first] = -1
    out[cat] = before
    return out


def base_rate_accuracy(a_t: torch.Tensor, prev: torch.Tensor, n_a: int, n_prev: int) -> float:
    """The best accuracy of predicting prev from a_t alone (the plug-in argmax of P(prev | a_t) over the given pairs): what a
    target-conditioned adversary reaches when the embedding holds no excess information about prev (Wen et al. Table 3)."""
    tab = torch.zeros(n_a, n_prev)
    tab.index_put_((a_t.long(), prev.long()), torch.ones(len(a_t)), accumulate=True)
    return float(tab.max(1).values.sum() / max(1, len(a_t)))


__all__ = ["PREV_MODES", "NOISE_SCALES", "action_item", "TCAdversary", "WenTCA", "item_spec", "items_of", "prev_rows", "base_rate_accuracy"]
