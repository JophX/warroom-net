"""regress3nov (3 Nov 2026): does WARROOM_STYLE_GAMES reach the model? For each seed, the plan refusal_count would pick, whether
r3_trace.TracePolicy set the style input, and the size of the style vector the model adds (StyleEncoder output; zeros when k = 0).
Run from a tree (PYTHONPATH=tree, WARROOM_PLANS set) with WARROOM_STYLE_GAMES set. CPU only, no game.
usage: python style_check.py MODEL SEED.."""
import sys

import numpy as np
import torch

import r3_trace as R
from bot import imitate as I
from bot.refusal_count import pick_plan


def main():
    model, seeds = sys.argv[1], [int(x) for x in sys.argv[2:]]
    for g in seeds:
        plan = pick_plan("!1v1 cxn 3 oils", "USA", "USA", rng=np.random.default_rng(g), general="USA")
        R.T.pop("style", None)
        pol = R.TracePolicy(model, device="cpu", plan=plan, seed=g, map_name="!1v1 cxn 3 oils")
        ex = pol.extra
        norm = None
        if "style_tok_u" in ex:
            with torch.no_grad():
                v = pol.net.style_enc(ex["style_tok_u"].long(), ex["style_k_u"])
            norm = round(float(v.float().norm()), 3)
        print(g, plan.get("gid"), plan.get("name"), "style", R.T.get("style"), "on", R.T.get("style_on"), "|v|", norm, flush=True)


if __name__ == "__main__":
    main()
