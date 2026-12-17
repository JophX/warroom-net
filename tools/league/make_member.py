"""Make a league pool member (bot/league.py): the policy's cfg + state in fp16 (about half the size; Policy.load_state_dict casts back
to float32), no value head. Writes <outdir>/<name>.pt and prints its pool line.
    python tools/league/make_member.py C:\WarRoomBot\rl\rlnp0\rlnp0_s13200_policy.pt s13200 <outdir>
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bot import league as LG  # noqa: E402

src, name, out = sys.argv[1:4]
ck = torch.load(src, map_location="cpu", weights_only=False)
st = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["state"].items()}
os.makedirs(out, exist_ok=True)
dst = os.path.join(out, f"{name}.pt")
torch.save({"cfg": ck["cfg"], "state": st}, dst)
print(json.dumps({"name": name, "path": f"league/{name}.pt", "md5": LG.member_md5(dst), "bytes": os.path.getsize(dst)}))
