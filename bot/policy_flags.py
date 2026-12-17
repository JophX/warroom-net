"""The Policy flags the training roll plays with, from ONE place (2 Nov, Opus: the gate left upgrade_mask / button_rules off and
saw 66 refusals per game against 2.0 in the roll). bot/online.py (roll, learner replay, tape builder) and bot/refusal_count.py
(gates, --roll-flags) both build their Policy arguments from roll_flags(), so they cannot drift apart.

power_lock is not passed by the roll: imitate.Policy loads the power rules whenever power_lock OR button_rules OR legal_menu is set
(imitate.py, __init__), so with button_rules on it is already in force. It is therefore not part of the dict (the tape header
hashes pol_args, so adding a key would invalidate shipped tapes).
"""


def roll_flags(legal_menu: bool = True) -> dict:
    """Keyword arguments of imitate.Policy / online.Scored that the roll uses (without device, temperature, map_name, plan, seed)."""
    return dict(upgrade_mask=True, button_rules=True, legal_menu=bool(legal_menu))
