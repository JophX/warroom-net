"""The button-state input, one parser for training (bot.extract) and play (bot.bridge).

Source: the engine's own per-frame button list (docs/BUTTON_STATE_FIELD.md, WARROOM_BUTTON_STATE=1, exe e1w): one item per
template / upgrade that an own finished producer lists, with its state (available, no_money, queue_full, ...).
`parse_line` reads one engine line, `encode` makes the fixed-size arrays the model reads, `dense` expands them to one code
per vocabulary index. Training stores `encode`'s arrays per decision (npz keys btn_*); play calls `encode` on the same
items, so both feed the net identical numbers.
"""
from __future__ import annotations

import json
import os

import numpy as np

# 0 = no button (hidden / not listed by any own producer); the order is the engine's own priority (BUTTON_STATE_FIELD.md)
STATES = ["absent", "available", "queue_full", "builder_busy", "factory_disabled", "no_money", "limit_reached",
          "parking_full", "producer_disabled", "locked_prerequisite", "owned_or_in_progress", "not_applicable"]
CODE = {s: i for i, s in enumerate(STATES)}
KINDS = {"thing": 0, "upgrade": 1}
MAX_BUTTONS = 96            # a USA player lists about 60 at most; a row past this is cut (counted by `n_cut`)
FIELDS = {"btn_idx": (np.int16, -1), "btn_kind": (np.uint8, 0), "btn_state": (np.uint8, 0), "btn_navail": (np.uint8, 0),
          "btn_nlist": (np.uint8, 0), "btn_cost": (np.float16, 0)}


def parse_line(text: str) -> tuple[int, dict]:
    """One line of PATH.<slot>.buttons.jsonl -> (frame, {"money": int, "items": [...], "mismatch": int})."""
    d = json.loads(text)
    return int(d["frame"]), d


def load(path: str) -> dict[int, dict]:
    """A whole sidecar -> {frame: line}. {} if the file is missing (the exe was not asked for the field)."""
    out = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    fr, d = parse_line(ln)
                    out[fr] = d
    return out


def encode(items: list[dict] | None) -> dict[str, np.ndarray]:
    """Items of one frame -> fixed arrays (padded with idx -1). Items outside the vocabulary (idx -1) are left out."""
    a = {k: np.full(MAX_BUTTONS, fill, dt) for k, (dt, fill) in FIELDS.items()}
    n = 0
    for it in items or []:
        if it["idx"] < 0:
            continue
        if n >= MAX_BUTTONS:
            break
        a["btn_idx"][n], a["btn_kind"][n] = it["idx"], KINDS[it["kind"]]
        a["btn_state"][n] = CODE.get(it["state"], 0)
        a["btn_navail"][n], a["btn_nlist"][n] = min(255, it.get("n_available", 0)), min(255, it.get("n_listing", 0))
        a["btn_cost"][n] = it.get("cost", 0)
        n += 1
    return a


def dense(row: dict[str, np.ndarray], n_templates: int, n_upgrades: int) -> tuple[np.ndarray, np.ndarray]:
    """One decision's encoded arrays -> (state code per template index, state code per upgrade index)."""
    t, u = np.zeros(n_templates, np.uint8), np.zeros(n_upgrades, np.uint8)
    for i, k, s in zip(row["btn_idx"], row["btn_kind"], row["btn_state"]):
        if i >= 0:
            (u if k else t)[i] = s
    return t, u


def state_of(items: list[dict] | None, kind: str, idx: int) -> str:
    """The engine's state for one template / upgrade ("absent" if no own producer lists it)."""
    for it in items or []:
        if it["kind"] == kind and it["idx"] == idx:
            return it["state"]
    return "absent"


def missing_tmpl(items: list[dict] | None, kind: str, idx: int) -> list:
    """(e1x) the internal template names of the unsatisfied prerequisites of a locked button, [] if none or an older exe.
    Passed through as data, not in the encode() arrays (variable-length text); the sidecar copy keeps it per frame."""
    for it in items or []:
        if it["kind"] == kind and it["idx"] == idx:
            return it.get("missing_tmpl") or []
    return []
