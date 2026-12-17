"""bot/graph_enc.py: the RL learner's encoder (Net.encode: entity embedding, map stem, transformer, core) as CUDA graphs.

(5 Nov, perf) The learner step was launch-bound: 24k GPU ops per 15-segment step, the GPU idle between them ("the 2 hours is
unacceptable when GPU utilization is at 55"). Net.encode already has static shapes for a given batch shape (the imitation trainer's
FastStep made it so), so one micro-batch's encode is one forward graph replay, and its backward one backward graph replay, instead of
about a thousand launches each. The same pattern as bot/imitate.py FastStep:
  * fixed shapes: the micro-batch is built with N decisions padded to a multiple of N_BUCKET (copies of its first decision: rows are
    independent, the padded outputs are never read and get zero gradient) and entity rows padded to a multiple of E_BUCKET (zeros, as
    gpu_learner._collate pads to a group's largest anyway; masked by `valid`);
  * one graph per (N, entity rows) shape, captured the first time the shape comes, in a pool shared by all of them (replays go one at a
    time: forward, then that same micro-batch's backward);
  * the warm-up on a side stream, once, before the first capture;
  * no host syncs.
Two kinds: the policy net (autograd: forward graph + backward graph; the parameter gradients are added into .grad by the backward
function, the backward graph's own outputs are static buffers) and the reference net (no gradient: forward graph only).
Only a micro-batch with ONE encode group uses a graph (a graph's saved activations belong to its last forward, so a second group of the
same shape in one micro-batch would break its backward); anything else, or a capture that fails, runs Net.encode eagerly (said once).
The values are Net.encode's: the same kernels on the same inputs."""
from __future__ import annotations

import os
import time

import torch
from torch.nn.utils.stateless import _reparametrize_module as _reparam

N_BUCKET = 8
E_BUCKET = 64
MAX_ROWS = 256         # a group with more entity rows runs eagerly (a graph's pool grows with the rows; the cap is 3.5 GB)
PRE_MB = float(os.environ.get("WARROOM_ENC_POOL_MB", "1"))
GROUP_N = int(os.environ.get("WARROOM_ENC_GROUP_N", "200"))           # decisions per encode group when graphs are on (groups are cut by entity rows, so padding stays small)


def bucket(n: int, b: int) -> int:
    return max(b, -(-int(n) // b) * b)


class _Fn(torch.autograd.Function):
    """forward: replay the (gradient-free) forward graph on this batch; backward: replay the backward graph, which recomputes the whole
    encoder with gradients from the same batch and backpropagates the output gradients, and add its parameter gradients to .grad."""

    @staticmethod
    def forward(ctx, anchor, eg, ent, batch):
        ctx.eg, ctx.ent, ctx.batch = eg, ent, batch
        for k, t in batch.items():
            ent["in"][k].copy_(t)
        ent["fwd"].replay()
        outs = tuple(o.clone() for o in ent["out"])
        ctx.mark_non_differentiable(*[o for o, r in zip(outs, ent["req"]) if not r])
        return outs

    @staticmethod
    def backward(ctx, *gouts):
        ent = ctx.ent
        for k, t in ctx.batch.items():
            ent["in_b"][k].copy_(t)
        for sg, g in zip(ent["go"], [g for g, r in zip(gouts, ent["req"]) if r]):
            sg.copy_(g)
        ent["bwd"].replay()
        ps, gs = ctx.eg.params, ent["pg"]
        add_p, add_g, new = [], [], []
        for p, g in zip(ps, gs):
            if g is None:
                continue
            if p.grad is None:
                new.append((p, g))
            else:
                add_p.append(p.grad)
                add_g.append(g)
        for p, g in new:
            p.grad = g.clone()
        if add_p:
            torch._foreach_add_(add_p, add_g)
        ctx.batch = None
        return (None, None, None, None)


class EncGraphs:
    """The graphs of one net. Memory: NO graph keeps activations between its replays (the policy's forward graph is gradient-free, and its
    backward graph recomputes the encoder, so the encoder runs twice in the step, as it already does layer by layer under --recompute): every
    graph of every shape, forward, backward and the reference's, shares ONE pool (its size is the biggest graph's transient peak), which is
    what lets several groups per micro-batch and several shapes fit the 3.5 GB cap. `pool` is that shared handle (the reference's
    EncGraphs is given the policy's)."""

    def __init__(self, net, dev, grad: bool, log=print, share=None):
        self.net, self.dev, self.grad, self.log = net, torch.device(dev), grad, log
        self.share = share
        named = [(n, p) for n, p in net.named_parameters() if p.requires_grad] if grad else []
        self.names, self.params = [n for n, _ in named], [p for _, p in named]
        self.ents: dict = {}
        self.pool = None
        self.side = None
        self.failed = None
        self.warm = False
        self.anchor = torch.zeros((), device=self.dev, requires_grad=True) if grad else None
        self.n_cap = 0
        self.t_cap = 0.0

    def _enc(self, b: dict):
        return self.net.encode(b)

    def _capture(self, sig, batch: dict) -> dict:
        t0 = time.time()
        dev = self.dev
        keys = sorted(batch)
        sin = {k: torch.empty_like(batch[k]) for k in keys}
        for k in keys:
            sin[k].copy_(batch[k])
        root = self.share or self
        if root.pool is None:
            root.pool = torch.cuda.graph_pool_handle()
            # the pool is sized once, before any capture: a capture that must grow it with a new cudaMalloc from the autograd thread fails
            # (cudaErrorStreamCaptureImplicit), so a blank graph takes PRE_MB and gives it back to the pool, where every later capture splits it
            g0 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g0, pool=root.pool, capture_error_mode="relaxed"):
                blank = torch.empty(int(PRE_MB) * 2 ** 20, dtype=torch.uint8, device=dev)
                del blank
            root.g0 = g0
        self.pool = root.pool
        sin_b = {k: torch.empty_like(batch[k]) for k in keys} if self.grad else None
        if sin_b is not None:
            for k in keys:
                sin_b[k].copy_(batch[k])
        if True:         # what cannot be captured (cuBLAS handles, cuDNN plans, lazily loaded kernels, the kept constants): before every capture, a new shape needs them too
            if self.side is None:
                self.side = torch.cuda.Stream(dev)
            self.side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(self.side):
                for _ in range(2):
                    with torch.no_grad():
                        self._enc(sin)
                    if self.grad:
                        outs = self._enc(sin)
                        rq = [o for o in outs if o.requires_grad]
                        torch.autograd.grad(rq, self.params, [torch.ones_like(o) for o in rq], allow_unused=True)
                        del outs
            torch.cuda.current_stream(dev).wait_stream(self.side)
            torch.cuda.synchronize(dev)
            self.warm = True
            torch.cuda.empty_cache()           # the warm-up's blocks back to the device (the pool's are kept: root.g0 holds it)
        ent = {"in": sin, "in_b": sin_b}
        fwd = torch.cuda.CUDAGraph()
        # The policy's forward runs with grad enabled and its autograd graph is dropped after: under no_grad an eval-mode TransformerEncoderLayer
        # takes the fused inference fast path, whose values differ from the training path (about 1e-3 relative) that the eager learner runs.
        with torch.set_grad_enabled(self.grad):
            with torch.cuda.graph(fwd, pool=self.pool, capture_error_mode="relaxed"):
                raw = self._enc(sin)
                req = [bool(o.requires_grad) for o in raw]
                outs = [o.detach() for o in raw]
                del raw
        ent["fwd"], ent["out"], ent["req"] = fwd, outs, req
        if self.grad:
            # the seeds are made OUTSIDE the capture (a zeros_like inside would be a fill kernel the graph re-runs on every replay)
            ent["go"] = [torch.zeros_like(o) for o, r in zip(outs, req) if r]
            bwd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bwd, pool=self.pool, capture_error_mode="relaxed"):
                # fresh leaves sharing the parameters' storage: their AccumulateGrad nodes are made now, on the capture stream (a parameter's
                # own node keeps the stream of the first graph that used it, and the engine then makes that stream wait on the capture)
                leaves = [p.detach().requires_grad_() for p in self.params]
                with _reparam(self.net, dict(zip(self.names, leaves))):
                    outs_b = self._enc(sin_b)
                    rq = [o for o in outs_b if o.requires_grad]
                    assert [bool(o.requires_grad) for o in outs_b] == req
                    # inside the reparametrization: the checkpointed layers recompute in this backward, and must see the leaves too
                    gs = torch.autograd.grad(rq, leaves, ent["go"], allow_unused=True)
            ent["bwd"], ent["pg"] = bwd, gs
            del outs_b
        torch.cuda.synchronize(dev)
        self.ents[sig] = ent
        self.n_cap += 1
        self.t_cap += time.time() - t0
        self.log(f"[graph_enc] captured {'policy' if self.grad else 'reference'} encoder graph {self.n_cap}: N {sig[0]}, entity rows {sig[1]} "
                 f"({time.time() - t0:.1f} s, reserved {torch.cuda.memory_reserved(dev) / 2 ** 20:.0f} MB)")
        return ent

    def usable(self, b: dict) -> bool:
        if self.failed or self.dev.type != "cuda" or os.environ.get("WARROOM_ENC_GRAPHS", "1") == "0":
            return False
        if self.grad and not torch.is_grad_enabled():
            return False
        N, n = b["valid"].shape[:2]
        return N % N_BUCKET == 0 and n % E_BUCKET == 0 and n <= MAX_ROWS

    def __call__(self, b: dict, slot: int = 0):
        sig = (int(b["valid"].shape[0]), int(b["valid"].shape[1]))
        ent = self.ents.get(sig)
        try:
            if ent is None:
                ent = self._capture(sig, b)
            if not self.grad:
                for k, t in b.items():
                    ent["in"][k].copy_(t)
                ent["fwd"].replay()
                return tuple(o.clone() for o in ent["out"])
            return _Fn.apply(self.anchor, self, ent, b)
        except Exception as e:
            if ent is not None and sig in self.ents:
                raise
            import traceback
            self.failed = f"{type(e).__name__}: {e}"
            self.log(f"[graph_enc] NOTE: capture failed ({self.failed}); eager encode from here\n" + "".join(traceback.format_exception(e)[-8:]))
            torch.cuda.synchronize(self.dev)
            return self.net.encode(b)
