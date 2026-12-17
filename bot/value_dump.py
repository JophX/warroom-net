"""--dump-values N (impala): per learned decision of the first N segments the learner scores in this run, the critics' values and a few
own-state counts read from the observation, so 'how does V / V_P react to losing the last dozer / a loaded Humvee / units near a defence'
can be answered without replays (tools/value_dump_analysis.py).  Diagnostics only: nothing here is a reward or a rule, and it never
touches training.  File: <run>/value_dump/vd_<pid>.jsonl, one line per segment.
Template indices are rows of Trainer/UserData/WarRoom/templates.json (the same as the observation's etmpl and the samples' ids)."""
import json
import os

import numpy as np

DOZER, HUMVEE, DEFENCES = 258, 261, (213, 239)      # AmericaVehicleDozer, AmericaVehicleHumvee; AmericaFireBase, AmericaPatriotBattery
NEAR = 0.12                                          # map units (0..1): "near" an enemy defence


def obs_counts(enc: dict) -> list:
    """[own dozers, own humvees, units inside own humvees, own non-structure units, own structures, enemy defences seen (not ghosts),
    own non-worker units within NEAR of an enemy defence, unit-lost events in the observation]."""
    ent, t, ok = enc["ent"], enc["etmpl"], enc["valid"].astype(bool)
    own = ok & (ent[:, 1] == 0) & (ent[:, 10] == 0)
    unit = own & (ent[:, 19] == 0)
    hum = own & (t == HUMVEE)
    dfn = ok & (ent[:, 1] == 2) & (ent[:, 10] == 0) & np.isin(t, DEFENCES)
    near = 0
    if dfn.any():
        army = unit & (ent[:, 23] == 0)
        if army.any():
            d = np.hypot(ent[army, 2][:, None] - ent[dfn, 2][None], ent[army, 3][:, None] - ent[dfn, 3][None]).min(1)
            near = int((d < NEAR).sum())
    ev = enc.get("events")
    return [int((own & (t == DOZER)).sum()), int(hum.sum()), int(ent[hum, 15].sum()), int(unit.sum()), int((own & (ent[:, 19] == 1)).sum()),
            int(dfn.sum()), near, int((ev[:, 0] == 6).sum()) if ev is not None else 0]


class Dump:
    def __init__(self, run: str, n: int):
        self.left, self.dir = int(n), os.path.join(run, "value_dump")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, f"vd_{os.getpid()}.jsonl")

    def add(self, sg, tau, vals: dict) -> None:
        if self.left <= 0:
            return
        self.left -= 1
        n = sg.n
        res = sg.h.get("result") or {}
        row = {"ep": sg.h["ep"], "k": sg.h.get("k"), "level": sg.h.get("level"), "done": sg.done, "cut": sg.cut, "won": res.get("won"),
               "f": [int(x) for x in np.asarray(sg.body["f"])[:n]], "tau": [round(float(x), 2) for x in tau[:n]],
               "reward": [round(float(x), 4) for x in np.asarray(sg.body["reward"])[:n]],
               "cnt": [obs_counts(d["enc"]) for d in sg.body["decs"][:n]],
               "cnt_names": ["dozer", "humvee", "inside_humvee", "units", "structures", "enemy_def", "army_near_def", "ev_unit_lost"]}
        for k, v in vals.items():
            row[k] = [round(float(x), 4) for x in v[:n]]
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
