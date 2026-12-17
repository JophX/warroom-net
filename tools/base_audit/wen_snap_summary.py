"""it12b (5 Nov): one line per checkpoint of a running TCA fine-tune, from its offline gate (gate_wen.py --json) and its
Table 3 probes (tca_probe.py on the pro and own sets): the numbers main asked for at each snapshot.

  TV        type-distribution TV vs v7, pro / own states (A1 limit 0.06)
  NLL       pro type NLL (v7 0.7714; A5 limit 0.8015)
  rep       own-state P(t | prev t) for guard, attack_move, attack_object, rally, and its ratio to the pros' label rate on pro
            states (the B1 reading against the label; v7's own value beside it)
  MD        first Barracks choice on the a6 own states: MD share, the paired change vs v7 and its 95% CI (B2)
  cap       capture share of the Barracks choices on own states (B3; v7's beside it) and at the first Barracks choice
  probe     excess nats of the previous type in h_t over a_t alone, pro / own (v7 0.949 / 1.605)
  R1        the rally audit's check: P(rally | prev rally, gap < 48 frames), own / pro states (v7 2.29x; limit 1.3x)
usage: python wen_snap_summary.py TAG GATE.json PROBE_PRO.json PROBE_OWN.json [--jsonl OUT]"""
import json
import sys

REP = ("guard_position", "attack_move", "attack_object", "rally_point")
SHORT = {"guard_position": "guard", "attack_move": "am", "attack_object": "ao", "rally_point": "rally"}


def excess(path):
    try:
        j = json.load(open(path))
    except (OSError, ValueError):
        return None
    v = next(iter(j["files"].values()))
    return round(float(v["excess_t_nats"]), 3)


def main():
    tag, gate, pp, po = sys.argv[1:5]
    out = sys.argv[sys.argv.index("--jsonl") + 1] if "--jsonl" in sys.argv else None
    g = json.load(open(gate))
    xp, xo = g["stats"]["x"]
    rp, ro = g["stats"]["ref"]
    r = {"tag": tag, "gate": g["gate"], "tv_pro": round(g["pro_tv"], 3), "tv_own": round(g["own_tv"], 3),
         "pro_nll": round(xp["type_nll"], 4), "fails": g["fails"]}
    for k in REP:
        lab = xp["ptt"][k][2]
        r[f"own_{SHORT[k]}"] = round(xo["ptt"][k][0], 3)
        r[f"own_{SHORT[k]}_x_label"] = round(xo["ptt"][k][0] / lab, 2) if lab else None
        r[f"v7_own_{SHORT[k]}"] = round(ro["ptt"][k][0], 3)
        r[f"label_{SHORT[k]}"] = round(lab, 3)
    b2 = g["b2"]
    r["md_first"], r["md_first_v7"] = round(b2["x"][1], 3), round(b2["v7"][1], 3)
    r["md_change"], r["md_ci"] = round(b2["md_change"], 3), [round(c, 3) for c in b2["ci"]]
    r["cap_own"], r["cap_own_v7"] = round(xo["barracks"]["model"][2], 3), round(ro["barracks"]["model"][2], 3)
    r["cap_first"], r["cap_first_v7"] = round(b2["x"][2], 3), round(b2["v7"][2], 3)
    r["probe_pro"], r["probe_own"] = excess(pp), excess(po)
    r1 = g.get("r1") or {}
    r["r1"] = round(r1["x"]["ratio"], 2) if "x" in r1 else None
    r["r1_v7"] = round(r1["v7"]["ratio"], 2) if "v7" in r1 else None
    line = (f"{tag}: {r['gate']}; TV {r['tv_pro']:.3f}/{r['tv_own']:.3f}; pro NLL {r['pro_nll']:.4f}; own rep "
            + ", ".join(f"{SHORT[k]} {r[f'own_{SHORT[k]}']:.3f} ({r[f'own_{SHORT[k]}_x_label']}x label; v7 {r[f'v7_own_{SHORT[k]}']:.3f})" for k in REP)
            + f"; MD-first {r['md_first']:.3f} (v7 {r['md_first_v7']:.3f}, {r['md_change']:+.3f} [{r['md_ci'][0]:+.3f}, {r['md_ci'][1]:+.3f}])"
            + f"; capture own {r['cap_own']:.3f} (v7 {r['cap_own_v7']:.3f}), first {r['cap_first']:.3f} (v7 {r['cap_first_v7']:.3f})"
            + f"; probe {r['probe_pro']}/{r['probe_own']} (v7 0.949/1.605)"
            + f"; R1 rally burst {r['r1']}x (v7 {r['r1_v7']}x)")
    print(line, flush=True)
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
