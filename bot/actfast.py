"""actfast-1011: a cheaper policy forward on the actors' CPU (the design review of 11 Nov, the review notes 8.4 step 4,
8.8 item 10). Off unless bot.rl_actor is given --int8.

int8: the actor's own copy of each net it plays with (the main bot's, and a past league member's) gets dynamic int8 quantization of
its Linear and LSTM layers (torch.ao.quantization.quantize_dynamic: int8 weights per tensor, activations quantized per call, int32
accumulation). The convolutions, embeddings, attention input projections and norms stay float32. The learner, the published weights
and every checkpoint stay float32: only the actor's play changes.

V-trace: online.Scored adds the log-probability of every draw from the very logits it drew from (Scored._sample, Scored._decode), so
the 'played' log-probability mu a segment carries is the int8 policy's own, exactly. The learner's rho = pi / mu (pi: the float32
policy it trains) then corrects for the rounding as for any other behaviour-policy difference (fp16 publishing, policy lag). The tape
(segment.SegRecorder) records the draws through its stub net and is unaffected.

The float32 master is kept here, never on the Policy (online.snapshot pickles the Policy's __dict__). A hot swap (rl_actor.Swapper)
loads the new weights into the master and quantizes again.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

QUANT_TYPES = {nn.Linear, nn.LSTM}


def _strip(net) -> None:
    """Scored.attach's attributes off the net (its forward hook and unit_decode bound to the Policy), so a deepcopy copies the net only."""
    h = net.__dict__.pop("_wr_hook", None)
    if h is not None:
        h.remove()
    net.__dict__.pop("_decode0", None)
    net.__dict__.pop("unit_decode", None)


def quantize(net: nn.Module) -> nn.Module:
    """A dynamic-int8 copy of a float net (eval mode); the net itself is not changed."""
    q = copy.deepcopy(net).eval()
    torch.ao.quantization.quantize_dynamic(q, QUANT_TYPES, dtype=torch.qint8, inplace=True)
    return q


def fastpath_off() -> None:
    """The transformer layers' fused inference path (torch's TransformerEncoderLayer fast path) reads linear1.weight as a tensor; a
    quantized linear1 has none, so that path is turned off for this process (the plain path computes the same layer)."""
    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except AttributeError:
        pass


class Int8:
    """One Policy's int8 play: install() once after the Policy is built, load() for a hot swap."""

    def __init__(self):
        self.master = None
        self.quantized = 0

    def install(self, pol) -> None:
        """A failure leaves the Policy playing its float32 net as before (and raises)."""
        fastpath_off()
        master = pol.net
        _strip(master)
        try:
            self._put(pol, master)
        except Exception:
            if hasattr(pol, "attach"):
                pol.attach(master)
            raise
        self.master = master

    def _put(self, pol, master) -> None:
        q = quantize(master)
        if hasattr(pol, "attach"):          # online.Scored: its hook and unit pointer go onto the int8 copy
            pol.attach(q)
        else:
            pol.net = q
        self.quantized += 1

    def load(self, pol, state: dict) -> None:
        self.master.load_state_dict(state)
        self._put(pol, self.master)


class Header:
    """A Segmenter emit wrapper (as explore.Header): every segment of an int8 game leaves with "int8": 1 in its JSON header; the body,
    its checksum and the file name are untouched."""

    def __init__(self, emit):
        self.emit = emit

    def __call__(self, header: dict, blob: bytes):
        from bot import segment as S
        return self.emit(dict(header, int8=1), S.header_extra(blob, {"int8": 1}))
