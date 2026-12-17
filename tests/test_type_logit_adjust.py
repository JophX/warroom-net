"""(4 Nov, fix 1) Logit adjustment for the training type weights: a head trained with weighted CE learns p_w ~ w * p."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I


def test_uniform_truth_is_recovered():
    w = torch.tensor([0.2, 0.25, 5.48, 1.0, 4.0, 1.37])
    # true distribution uniform -> the weighted-CE optimum has probabilities proportional to w
    learned_logits = torch.log(w / w.sum())
    assert not torch.allclose(torch.softmax(learned_logits, -1), torch.full((6,), 1 / 6), atol=1e-3)
    p = torch.softmax(I.unweight_type_logits(learned_logits, w.tolist()), -1)
    assert torch.allclose(p, torch.full((6,), 1 / 6), atol=1e-6)


def test_general_distribution_and_none():
    w = torch.tensor([0.2, 1.0, 7.0, 0.25])
    p = torch.tensor([0.1, 0.4, 0.05, 0.45])
    pw = p * w / (p * w).sum()
    assert torch.allclose(torch.softmax(I.unweight_type_logits(torch.log(pw), w), -1), p, atol=1e-6)
    x = torch.randn(4)
    assert I.unweight_type_logits(x, None) is x


def test_policy_uses_models_own_weights():
    path = os.environ.get("WARROOM_MODEL", r"C:\WarRoomBot\models\v6_s3w\last.pt")
    if not os.path.isfile(path):
        import pytest
        pytest.skip("model not present")
    cfg = torch.load(path, map_location="cpu", weights_only=False)["cfg"]
    pol = I.Policy(path, device="cpu", map_name="!1v1 cxn 3 oils", plan=None, type_adjust=True)      # default is OFF since b8ab336
    assert pol.type_w == cfg["type_w"]
    assert I.Policy(path, device="cpu", map_name="!1v1 cxn 3 oils", plan=None, type_adjust=False).type_w is None
