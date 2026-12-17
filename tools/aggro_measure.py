"""Per-game measurement of hard_aggro / oil-fix games from the Trainer's session JSON (bot.refusal_count --work dir).

    python tools/aggro_measure.py WORKDIR_OR_SESSION.json [...] [--cfg bot/aggro_config.json]

Per game: result, length; pushes (aggro_events: launch time, army units/$, retreat time, army $ left); the AI's bank (30 s samples)
by phase against bot/aggro_config.json bank_cap (early 2-4 min, mid 4-10 min, late after 10 min); oil assist events
(oil_events: orders and Ranger queues at neutral oils, at enemy-held oils never its own, retakes, repeats at an enemy-held oil).
The AI side is the one that has no 'ghost'/bot samples: slot with the aggro/oil events; samples come from sides[] in order, the
last side is the AI (slot 2 in the drill). Every number is read from the file, none computed from a model."""
import glob, json, os, sys
FPS = 60      # the Trainer runs the logic at 60 frames per second (LOGICFRAMES_PER_SECOND); frame/60 = game seconds


def game(path, cfg):
    s = json.load(open(path))
    out = {"file": os.path.basename(path), "length_s": None}
    ai = s["sides"][-1] if s.get("sides") else {}
    smp = ai.get("samples", [])
    out["bank_30s"] = [(round(x[0]), x[3]) for x in smp]
    cap = cfg["bank_cap"]
    phases = {"early_2_4min": (120, 240, cap["early_2_4min"]), "mid_4_10min": (240, 600, cap["mid_4_10min"]), "late_after_10min": (600, 1e9, cap["late_4_10min_p99"])}
    out["bank"] = {}
    for k, (a, b, c) in phases.items():
        v = sorted(x[3] for x in smp if a <= x[0] < b)
        out["bank"][k] = {"n": len(v), "median": v[len(v) // 2] if v else None, "max": v[-1] if v else None, "cap": c, "over_cap": sum(1 for x in v if x > c)}
    ev = s.get("aggro_events", [])
    out["pushes"] = [{"t_s": round(e["frame"] / FPS), "wave": e["wave"], "units": e["units"], "value": e["value"], "bank": e["bank"]} for e in ev if e["kind"] == "launch"]
    out["spend_queues"] = sum(1 for e in ev if e["kind"] == "spend")
    out["retreats"] = [{"t_s": round(e["frame"] / FPS), "wave": e["wave"], "alive_value": e["alive_value"]} for e in ev if e["kind"] == "retreat"]
    oe = s.get("oil_events", [])
    out["oil"] = {"capture_orders": sum(1 for e in oe if e["kind"] == "order"), "ranger_queues": sum(1 for e in oe if e["kind"] == "queue"),
                  "orders_at_enemy_held_never_own": sum(1 for e in oe if e["kind"] == "order" and e["holder"] == "enemy"),
                  "queues_for_enemy_held_never_own": sum(1 for e in oe if e["kind"] == "queue" and e["holder"] == "enemy"),
                  "repeat_at_enemy_held": sum(1 for e in oe if e["repeat"]), "retakes": sum(1 for e in oe if e["holder"] == "enemy_retake")}
    out["money_cheat_events"] = len(s.get("money_cheat", []))
    return out


def waves(path):
    """v2 per-wave rows: start s, committed units/$, army units/$ at launch, end s, end reason, alive $ at end, gap from the previous start."""
    s = json.load(open(path))
    ev = [e for e in s.get("aggro_events", []) if e["kind"] != "spend"]
    rows, prev = [], None
    for e in ev:
        if e["kind"] == "launch":
            rows.append({"wave": e["wave"], "start_s": round(e["frame"] / FPS), "units": e["units"], "value": e["value"],
                         "army_units": e.get("army_units"), "army_value": e.get("army_value"), "gap_s": round(e["frame"] / FPS - prev) if prev is not None else None})
            prev = e["frame"] / FPS
        elif rows:
            rows[-1].update({"end_s": round(e["frame"] / FPS), "end_reason": e.get("reason"), "alive_value": e["alive_value"]})
    return rows


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = json.load(open(os.path.join(here, "bot", "aggro_config.json")))
    files = []
    for a in sys.argv[1:]:
        files += sorted(glob.glob(os.path.join(a, "*.session.json"))) if os.path.isdir(a) else [a]
    for f in files:
        print(json.dumps(game(f, cfg)))
        if os.environ.get("WAVES"):
            for w in waves(f):
                print("  wave", json.dumps(w))
