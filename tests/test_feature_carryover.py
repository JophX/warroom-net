"""(4 Nov) Feature carry-over guard: a model's saved cfg and the play path must have every feature the project adopted.

Why: v6 was trained with --fixed-z --plan-rule net, which switched plan_next (the done flags + next pointer, 30 Oct night) off as
a side effect, and nobody noticed. This test loads a model's cfg and FAILS for every required feature that is off.

The required list is REQUIRED below, ONE place, a reason (and date / source) per entry. To accept a loss on purpose, add the key to
DECIDED_OFF with the decision's citation (file + date + who decided); a decided-off entry is printed as NOTE, never silently dropped.
Adding a new adopted feature = adding one line to REQUIRED.

Run:  python tests/test_feature_carryover.py [model.pt ...]       (default: C:\\WarRoomBot\\models\\v6_s3w\\last.pt; exit 1 on any failure)
      pytest tests/test_feature_carryover.py                        (WARROOM_MODEL=path overrides the default model)
"""
import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DEFAULT_MODEL = os.environ.get("WARROOM_MODEL", r"C:\WarRoomBot\models\v6_s3w\last.pt")


def _n_states():
    from bot import buttons
    return len(buttons.STATES)


# key -> (check(value, cfg) -> bool, reason). Value = cfg.get(key) (None when the model does not record it).
REQUIRED = {
    # --- architecture / input blocks (28-30 Oct) ---
    "v2": (lambda v, c: v is True, "28 Oct: every order type players use, powers/sciences, arg head"),
    "v3": (lambda v, c: v is True, "29 Oct: full screen, map, start money, plan (z) inputs"),
    "history": (lambda v, c: v is True, "own recent orders (counts/since/ltype); without it the bot repeats itself"),
    "memory": (lambda v, c: v is True, "29 Oct: LSTM memory core, trained on whole games in order"),
    "events": (lambda v, c: v is True, "29 Oct, view v4: announcer/radar events a player is told"),
    "pointer": (lambda v, c: v is True, "28 Oct: pointer unit head (the old per-unit yes/no head is legacy)"),
    "coord": (lambda v, c: v is True, "30 Oct (review G-8): CoordConv planes, so fogged places are told apart"),
    "offset": (lambda v, c: v is True, "30 Oct: offset heads (angle residual, in-cell sub position)"),
    "delay_fine": (lambda v, c: v is True, "28-29 Oct: fine delay bins"),
    "angle_bins": (lambda v, c: v == 16, "28 Oct: building rotation in 22.5 degree bins (players' -45/-135 fall on bins)"),
    "loc_margin": (lambda v, c: v == 0.05, "28 Oct evening: click grid reaches 5% past the map edge"),
    "cont": (lambda v, c: v is not None and len(v) >= 45, "29 Oct: entity fields incl. building/build_progress/has_builder/supply (CONT, not CONT_V1)"),
    "n_bo": (lambda v, c: (v or 0) >= 100, "30 Oct night / 3 Nov user: build-order plan length 100 (20 ends at 118 s)"),
    "plan_next": (lambda v, c: v is True, "30 Oct night: z_done flags + z_next pointer = the model's position in the build order "
                                           "(v6 --fixed-z switched it off; --plan-rule net cannot coexist with it, check_plan_rule)"),
    "players_or_style": (lambda v, c: bool(c.get("style")) or len(c.get("players") or []) >= 2,
                         "30 Oct: play-like conditioning (player vectors, v8 style encoder); pass_18 had style=True, 1 player = 'anyone' only"),
    # --- 3 Nov parity / label definitions (DESIGN_NOTES 3 Nov ~16:45, PARITY_3NOV) ---
    "hist": (lambda v, c: v == "kept", "3 Nov parity item 1: History over the label set, as the bot's own History in play"),
    "plan_rule": (lambda v, c: v == "net", "3 Nov: one z function for training and the plan library (cancelled builds / refused upgrades out)"),
    "refused_upgrades": (lambda v, c: v is True, "3 Nov DATA_AUDIT 1.5: upgrade clicks the game refused are not labels"),
    "view_mask": (lambda v, c: v is True, "3 Nov: the player's view (no fogged mobile enemy memory rows), shared by training and play"),
    "btn": (lambda v, c: v == _n_states(), "3 Nov R7: engine button state as input (greyed = visible); must equal len(buttons.STATES)"),
    "noop": (lambda v, c: v == "engine", "3 Nov: play offers the wait exactly as training's mask (noop_open)"),
    "z_keep": (lambda v, c: list(v or []) == [0.8, 0.5], "3 Nov: DI-star SL config, BO kept 0.8 and cumulative stats 0.5 independently"),
    "manifest": (lambda v, c: v is True, "3 Nov: split/scope/weights from DATA_MANIFEST (CRC-checked games only)"),
    "type_w": (lambda v, c: v is not None, "Plan v2 P2 --recipe: per-order-type loss weights recorded (None = recipe off)"),
    "maps": (lambda v, c: v is not None and "!1v1 cxn 3 oils" in v, "scope map (USA v USA on 3 oils) must be in the model's map vocabulary"),
    # --- 4 Nov ---
    "angle_loc": (lambda v, c: v is True, "4 Nov (DESIGN_NOTES 4 Nov, rotation): a construct's rotation drawn after its click and reading it "
                                          "(AlphaStar autoregressive order); without it the rotation never saw which base it was in (rotated "
                                          "mass the same in both bases, live War Factories faced away from the enemy). bot/angle_tune.py adds it"),
}

# key -> citation of a user/Opus decision that accepts the loss. Empty on purpose: add an entry only with file + date + decider.
DECIDED_OFF = {
    "type_logit_adjust": "4 Nov, main thread on hostb evidence (fix1 worker, e50e5fe): full 1/w correction gave move 98->596 per 10 min "
                         "(pros 145) and 9/11 time-outs; off until the retrain removes the type weights (docs/the fix list.md 4 Nov)",
}

# Play-path checks (the code the gate games, watch.py and the roll run). name -> (callable returning (ok, detail), reason)


def _play_roll_flags(cfg, path):
    from bot.policy_flags import roll_flags
    f = roll_flags(True)
    ok = all(f.get(k) is True for k in ("upgrade_mask", "button_rules", "legal_menu"))
    return ok, f"roll_flags={f}"


def _play_callers_use_roll_flags(cfg, path):
    miss = []
    for fn in ("bot/watch.py", "bot/refusal_count.py", "bot/online.py"):
        with open(os.path.join(ROOT, fn), encoding="utf-8") as f:
            if "roll_flags(" not in f.read():
                miss.append(fn)
    return not miss, f"callers without roll_flags: {miss}"


def _play_obs_env(cfg, path):
    from bot import imitate as I
    env = I.obs_env(path)
    ok = env.get("WARROOM_LEGAL") == "1" and (not cfg.get("btn") or env.get("WARROOM_BUTTON_STATE") == "1")
    return ok, f"obs_env={env}"


def _play_watch_uses_obs_env_and_net_plans(cfg, path):
    with open(os.path.join(ROOT, "bot/watch.py"), encoding="utf-8") as f:
        s = f.read()
    ok = "obs_env(model)" in s and "PLANS_NET" in s and "roll_flags(" in s
    return ok, "watch.py must call obs_env(model), pick_plan(path=PLANS_NET) for a net model, roll_flags"


def _play_label_constants(cfg, path):
    from bot import imitate as I
    return (I.COLLAPSE_REPEATS is True and I.PACE_KEPT is True), (
        f"COLLAPSE_REPEATS={I.COLLAPSE_REPEATS} PACE_KEPT={I.PACE_KEPT} (module constants, NOT recorded in the model's cfg: "
        "a Modal run's code state cannot be proven from the checkpoint)")


def _play_policy_loads_books(cfg, path):
    from bot import imitate as I
    p = I.Policy(path, device="cpu", map_name="!1v1 cxn 3 oils", plan=None, **__import__("bot.policy_flags", fromlist=["x"]).roll_flags(True))
    ok = (p.books_kept == (cfg.get("hist") == "kept")) and I.noop_rule_of(p.net) == cfg.get("noop", "first_look") \
        and bool(getattr(p.net, "btn", 0)) == bool(cfg.get("btn")) and bool(p.net.view_mask) == bool(cfg.get("view_mask"))
    return ok, f"books_kept={p.books_kept} noop={I.noop_rule_of(p.net)} btn={p.net.btn} view_mask={p.net.view_mask}"


def _play_plan_is_read(cfg, path):
    """The play path hands the model a plan every game; the model must actually read position-in-plan, else the follow-the-plan
    input is only a fixed vector (that is what plan_next False means)."""
    return bool(cfg.get("plan_next")), "Net.plan_next False: z_done/z_next are not inputs, PlanState only logs (watch.py's 'PLAN next' panel is display only)"


def _play_type_logit_adjust(cfg, path):
    """A model trained with per-type loss weights (cfg type_w) must have them divided out of the type logits at play time."""
    from bot import imitate as I
    p = I.Policy(path, device="cpu", map_name="!1v1 cxn 3 oils", plan=None, **__import__("bot.policy_flags", fromlist=["x"]).roll_flags(True))
    want = cfg.get("type_w") is not None
    return (p.type_w is not None) == want, f"cfg type_w present={want}, Policy.type_w active={p.type_w is not None}"


def _play_angle_loc(cfg, path):
    """The play path draws the rotation as the model learned it (cfg angle_loc: after the click, reading it), and the learner's
    replay keeps the click the rotation read (online.Scored._angle_point), so other weights read it where it was played."""
    from bot import imitate as I, online as O
    p = I.Policy(path, device="cpu", map_name="!1v1 cxn 3 oils", plan=None, **__import__("bot.policy_flags", fromlist=["x"]).roll_flags(True))
    want = bool(cfg.get("angle_loc"))
    got, emb = bool(getattr(p.net, "angle_loc", False)), hasattr(p.net, "angle_loc_in")
    traced = O.Scored._angle_point is not I.Policy._angle_point
    return got == want and emb == want and traced, f"cfg angle_loc={want}, net angle_loc={got}, angle_loc_in={emb}, Scored traces the point={traced}"


PLAY = {
    "angle_loc_play": (_play_angle_loc, "4 Nov: the rotation is drawn in play as trained (after the click) and replayed at the traced click"),
    "type_logit_adjust": (_play_type_logit_adjust, "4 Nov fix 1 (Menon 2021): weighted CE learns w_c*p(c); play subtracts log(type_w) or move/noop/cancel/enter rates are off (move 65 v 121, enter 24 v 13 per probe)"),
    "roll_flags_on": (_play_roll_flags, "31 Oct / 2 Nov: a caller that forgets a mask plays moves the game drops (66 vs 2 refusals/game)"),
    "callers_use_roll_flags": (_play_callers_use_roll_flags, "2 Nov Opus: gate, watch and roll build Policy args from ONE function"),
    "obs_env": (_play_obs_env, "3 Nov: engine legal block and (btn model) button-state line must be on in the trainer process"),
    "watch_path": (_play_watch_uses_obs_env_and_net_plans, "4 Nov: watch.py plays as the v6 gate games"),
    "label_constants": (_play_label_constants, "30 Oct night: repeat collapse and pace over kept orders (v5 spammed 93% re-clicks without)"),
    "policy_books_match_cfg": (_play_policy_loads_books, "3 Nov parity: Policy honours the cfg (hist kept, noop rule, btn, view_mask)"),
    "plan_position_is_input": (_play_plan_is_read, "30 Oct night: the model sees where it is in the plan"),
}


def check_model(path):
    """-> (failures, notes, passes): lists of strings."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    fails, notes, passes = [], [], []
    for key, (pred, why) in REQUIRED.items():
        v = cfg.get(key)
        try:
            ok = bool(pred(v, cfg))
        except Exception as e:
            ok = False
            why += f" [check error {e!r}]"
        shown = v if not isinstance(v, (list, dict)) else f"{type(v).__name__}[{len(v)}]"
        line = f"{key} = {shown!r}: {why}"
        if ok:
            passes.append(line)
        elif key in DECIDED_OFF:
            notes.append(f"DECIDED OFF {line}  <- {DECIDED_OFF[key]}")
        else:
            fails.append(f"OFF {line}")
    for name, (fn, why) in PLAY.items():
        try:
            ok, detail = fn(cfg, path)
        except Exception as e:
            ok, detail = False, f"check error {e!r}"
        line = f"play:{name}: {why} | {detail}"
        if ok:
            passes.append(line)
        elif name in DECIDED_OFF:
            notes.append(f"DECIDED OFF {line}  <- {DECIDED_OFF[name]}")
        else:
            fails.append(f"OFF {line}")
    return fails, notes, passes


def test_default_model_carries_every_feature():
    if not os.path.isfile(DEFAULT_MODEL):
        import pytest
        pytest.skip(f"{DEFAULT_MODEL} not present")
    fails, notes, _ = check_model(DEFAULT_MODEL)
    assert not fails, f"{len(fails)} required feature(s) off in {DEFAULT_MODEL}:\n" + "\n".join(fails)


def test_required_list_names_real_cfg_keys():
    """The guard itself: every REQUIRED key is either a cfg key the trainer writes (imitate.py train_stream cfg) or a derived one."""
    with open(os.path.join(ROOT, "bot", "imitate.py"), encoding="utf-8") as f:
        src = f.read()
    for k in REQUIRED:
        if k == "players_or_style":
            continue
        assert re.search(r'"%s"\s*:' % re.escape(k), src), f"{k} is not written into cfg by bot/imitate.py"


def main(argv):
    paths = argv[1:] or [DEFAULT_MODEL]
    bad = 0
    for p in paths:
        fails, notes, passes = check_model(p)
        print(f"== {p}: {len(passes)} ok, {len(notes)} decided-off, {len(fails)} FAIL")
        for s in notes:
            print("  NOTE", s)
        for s in fails:
            print("  FAIL", s)
        bad += len(fails)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
