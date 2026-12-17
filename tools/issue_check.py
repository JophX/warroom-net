"""Automatic play-issue tracker: measures every reported behaviour issue on a gate result and flags regressions.

    python tools/issue_check.py DIR [DIR ...] --model-name NAME [--level hard] [--n 24] [--no-fail]

DIR is a gate result dir of one level (res.jsonl + work/*.rep + *.rep.wr.json), either 'host:/scratch/.../hard_nocheat_oil' (the replays are
re-simulated headless on that host: tools/rs_extract_sidecar.py -> tools/bot_replay_audit.py bot -> tools/issue_host.py extras, nice 19,
/scratch only) or a local dir that already holds facts.jsonl + extras.jsonl (a cached earlier re-simulation). `--facts F --extras F
[--src v6]` use audit files directly. Registry: tools/issues.json (drives this), docs/BEHAVIOUR_ISSUES.md (regenerated from it).
Per metric: value, pro value (same function on the pros' games), threshold, previous best run of the same level (tools/issue_history.jsonl);
verdict PASS / FAIL / REGRESSED (previous best passed, now fails) / IMPROVED. Exit 1 if any REGRESSED (unless --no-fail).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "base_audit"))
TREE = os.environ.get("WARROOM_TREE", "C:/Users/you/WarRoom_v7_retrain")
if os.path.isdir(TREE):
    sys.path.insert(0, TREE)   # bot.obs_spec / bot.imitate for the fixed-window metrics
NPZ_PRO = os.environ.get("ISSUE_NPZ_PRO", "C:/WarRoomBot/base_audit/pro_val_paths.txt")   # the held-out pro npz files
REF = os.environ.get("ISSUE_REF", r"C:\WarRoomBot\gate\issue_ref")
CACHE = os.environ.get("ISSUE_CACHE", r"C:\WarRoomBot\gate\issue_facts")
TEMPLATES_LOCAL = os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")
SSH = ["ssh", "-x", "-o", "BatchMode=yes"]
USER = "user"
ROT_TYPES = ["PowerPlant", "Barracks", "SupplyCenter", "PatriotBattery", "FireBase", "StrategyCenter", "SupplyDropZone"]
TIMEOUT_S = 2390


# ----------------------------------------------------------------- metrics (rows -> value, detail)
def med(a):
    a = [v for v in a if v is not None and v == v]
    return float(np.median(a)) if a else None


def mean(a):
    a = [v for v in a if v is not None and v == v]
    return float(np.mean(a)) if a else None


def share(a):
    a = list(a)
    return float(np.mean(a)) if a else None


def wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def mode_of(angs):
    b = np.round(((np.asarray(angs, float) % 360) / 22.5)).astype(int) % 16
    return float((int(np.argmax(np.bincount(b, minlength=16))) * 22.5 + 180) % 360 - 180)


class Data:
    """Facts rows F (bot_replay_audit), extras rows E (issue_host), keyed by gid_slot."""

    def __init__(self, F, E, modes=None, Z=None):
        self.Z = Z          # extracted npz games (one per seed) for the fixed-window metrics, or None
        self.F = F
        self.E = {f"{e['gid']}_{e['slot']}": e for e in E}
        self.modes = modes

    def pairs(self):
        return [(f, self.E.get(f"{f['gid']}_{f['slot']}")) for f in self.F]

    def ex(self):
        return [e for f, e in self.pairs() if e]


def dur(f):
    return max(float(f.get("dur") or 0), 1.0)


def done(f, kind):
    return (f["bld"].get(kind) or {}).get("done", 0)


def m_low_power(d):
    return med(100 * f["low_power_share"] for f in d.F), {}


def m_rot(d, which):
    far = []; per = {}; ratios = []
    for t in ROT_TYPES:
        a = [(c["ang"], f.get("spawn", 0)) for f in d.F for c in f["construct"] if c["k"] == t]
        if not a:
            continue
        dev = []
        for ang, sp in a:
            md = d.modes.get((t, sp))
            if md is not None:
                dev.append(abs(float(wrap(ang - md))))
        if not dev:
            continue
        dev = np.array(dev)
        per[t] = dict(n=len(dev), far=float((dev > 45).mean()), rms=float(np.sqrt((dev ** 2).mean())),
                      modal=float(np.mean([abs(float(wrap(a_ - d.modes[(t, sp)]))) < 11.25 for a_, sp in a if (t, sp) in d.modes])))
        far += list(dev > 45)
    if which == "far":
        return share(far), per
    return None, per


def m_rot_far(d):
    return m_rot(d, "far")


def m_rot_rms_ratio(d, pro=None):
    return None, {}


def m_unfinished(d):
    return mean(len(f["unfinished"]) for f in d.F), {}


def m_fb_unfinished(d):
    return mean(sum(1 for u in f["unfinished"] if u["k"] == "FireBase") for f in d.F), {}


def m_derricks3(d):
    return share(f["n_derricks_own"] >= 3 for f in d.F), {}


def m_sc_near_oil(d):
    return share(v < 8 for f in d.F for v in f["sc_min_to_any_derrick"]), {}


def m_patriot_rate(d):
    return mean(done(f, "PatriotBattery") / (dur(f) / 60) * 10 for f in d.F), {}


def m_defence_rate(d):
    return mean((done(f, "PatriotBattery") + done(f, "FireBase")) / (dur(f) / 60) * 10 for f in d.F), {}


def m_patriot_dcc(d):
    return med(p["dcc"] for f in d.F for p in (f["bld"].get("PatriotBattery") or {}).get("pts", [])), {}


def m_ranger_mid(d):
    return med(med(f["ranger"][4:21]) for f in d.F if len(f["ranger"]) > 8), {}


def m_dozer_gt4(d):
    return share(f["dozer_peak"] > 4 for f in d.F), {}


def m_first_push(d):
    return med(f["pushes"][0]["start"] for f in d.F if f["pushes"]), {}


def m_pushes_rate(d):
    return med(len(f["pushes"]) / (dur(f) / 60) * 10 for f in d.F), {}


def m_committed(d):
    v = [f["pushes"][0]["grp"] / max(f["pushes"][0]["army"], 1) for f in d.F if f["pushes"]]
    return med(v), {"n": len(v), "ci": _bootci(v)}


def m_enter_rate(d):
    """enter orders per 10 game-minutes (a per-game count grows with game length and the played-out games are outcome-selected: base-model audit 5 Nov)"""
    return med(f["n_enter"] / (dur(f) / 60) * 10 for f in d.F), {"n": len(d.F)}


def m_rally_rate(d):
    return med(e["orders"].get("rally_point", 0) / (max(e["dur"], 1) / 60) * 10 for e in d.ex()), {"n": len(d.ex())}


def _bootci(a, n=2000):
    a = np.asarray([x for x in a if x is not None and x == x], float)
    if len(a) < 3:
        return None
    r = np.random.default_rng(0)
    m = np.median(a[r.integers(0, len(a), (n, len(a)))], 1)
    return [float(x) for x in np.percentile(m, [2.5, 97.5])]


def _window_counts(d, kind, lo, hi):
    """median over the npz games that lasted to minute `hi` of the `kind` orders in minutes lo..hi (fixed window: a longer game cannot add orders); (value, n games)"""
    if not d.Z:
        return None, {}
    from bot import obs_spec as S
    t = S.ORDERS.index(kind)
    got = [z for z in d.Z if z["frame"].max() >= hi * 3600]
    if not got:
        return None, {"n": 0}
    return med(int(np.sum((z["type"] == t) & (z["frame"] >= lo * 3600) & (z["frame"] < hi * 3600))) for z in got), {"n": len(got), "window": f"{lo}-{hi} min"}


def m_enter_w10(d):
    return _window_counts(d, "enter", 0, 10)


def m_enter_w20(d):
    return _window_counts(d, "enter", 10, 20)


def m_rally_w10(d):
    return _window_counts(d, "rally_point", 0, 10)


def m_rally_w20(d):
    return _window_counts(d, "rally_point", 10, 20)


def m_carrier_w10(d):
    """peak units inside own Humvees/Chinooks in view during the first 10 minutes (tools/base_audit/game_metrics.carrier_peaks)"""
    if not d.Z:
        return None, {}
    import game_metrics as GM
    pk = GM.carrier_peaks(d.Z)
    v = [p(10) for z, p in zip(d.Z, pk) if z["frame"].max() >= 10 * 3600]
    return (med(v) if v else None), {"n": len(v), "window": "0-10 min"}


def m_enter(d):
    return med(f["n_enter"] for f in d.F), {}


def m_carrier_peak(d):
    return med(f["max_cont"] for f in d.F), {}


def m_bank_float(d):
    return share(b > 4000 for f in d.F for b in f["bank"][8:] if b is not None), {}


def m_zero_income(d):
    return share(e["money_gain"] < 5000 for e in d.ex() if e["dur"] > 300), {}


def m_timeout(d):
    return share((f.get("adjudicated") == "stalemate") or (f["dur"] >= TIMEOUT_S and not f.get("won")) for f in d.F), {}      # a stalemate row (bot/adjudicate.py) is a time-out scored early; a decided row counts as its result


def m_win(d):
    return share(bool(f.get("won")) for f in d.F), {}


def m_replay_short(d):
    return share(f["rep_s"] < f["dur"] - 60 for f in d.F), {}


def m_move_share(d):
    return med(e["orders"].get("move", 0) / max(e["n_orders"], 1) for e in d.ex()), {}


def _upo(d, name):
    u = [e["units_per_order"].get(name) for e in d.ex()]
    u = [x for x in u if x]
    return (sum(x[0] for x in u) / sum(x[1] for x in u)) if u else None


def m_upm(d):
    return _upo(d, "move"), {}


def m_upa(d):
    return _upo(d, "attack_object"), {}


def m_guard(d):
    return med(e["orders"].get("guard_position", 0) / (max(e["dur"], 1) / 60) for e in d.ex()), {}


def m_orders_min(d):
    return med(e["n_orders"] / (max(e["dur"], 1) / 60) for e in d.ex()), {}


def m_rally_n(d):
    return med(e["orders"].get("rally_point", 0) for e in d.ex()), {}


def m_rally_far(d):
    return share(v > 40 for e in d.ex() for v in e["rally_d"]), {}


def m_chinook_move(d):
    a = sum(e["move_picks_chinook"] for e in d.ex()); b = sum(e["move_picks"] for e in d.ex())
    return (a / b) if b else None, {}


def m_sd_games(d):
    return share(e["plan_search_ever"] for e in d.ex()), {}


def m_plan_games(d):
    return share(e["plan_any_ever"] for e in d.ex()), {}


FUNCS = {k[2:]: v for k, v in globals().items() if k.startswith("m_") and k not in ("m_rot", "m_rot_rms_ratio")}
FUNCS["rot_far_frac"] = m_rot_far
FUNCS.pop("rot_far", None)


def rot_rms_ratio(bot_detail, pro_detail):
    r = [bot_detail[t]["rms"] / max(pro_detail[t]["rms"], 1e-6) for t in bot_detail if t in pro_detail and bot_detail[t]["n"] >= 8
         and pro_detail[t]["n"] >= 8]
    return float(np.mean(r)) if r else None


# ----------------------------------------------------------------- data loading
def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def load_pro(pro_facts, pro_extras):
    import bot_replay_audit as BA
    F = jl(pro_facts)
    sp = BA.spawns_of(pro_facts)
    for r in F:
        r["spawn"] = BA.spawn_of(r, sp)
    modes = {}
    for t in ROT_TYPES:
        for s in (0, 1):
            a = [c["ang"] for f in F if f["spawn"] == s for c in f["construct"] if c["k"] == t]
            if len(a) >= 5:
                modes[(t, s)] = mode_of(a)
    return Data(F, jl(pro_extras) if os.path.exists(pro_extras) else [], modes)


def ssh(host, script, timeout=600):
    p = subprocess.run(SSH + [f"{USER}@{host}.example.org", "bash -s"], input=script.encode(), capture_output=True, timeout=timeout)
    return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")


def scp_from(host, remote, local):
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{USER}@{host}.example.org:{remote}", local], check=True, stdin=subprocess.DEVNULL)


def scp_to(host, files, remote):
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *files, f"{USER}@{host}.example.org:{remote}"], check=True, stdin=subprocess.DEVNULL)


def resim(hostpath, model, level, n, par, force, wait_min):
    """Re-simulate the first n valid games of a gate result dir on its host; returns (facts, extras) rows (cached)."""
    host, path = hostpath.split(":", 1)
    tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{model}_{host}_{os.path.basename(path.rstrip('/'))}")
    cd = os.path.join(CACHE, model); os.makedirs(cd, exist_ok=True)
    fp, ep = os.path.join(cd, tag + ".facts.jsonl"), os.path.join(cd, tag + ".extras.jsonl")
    if not force and os.path.exists(fp) and os.path.exists(ep):
        return jl(fp), jl(ep)
    rc, out, err = ssh(host, f"cat {path}/res.jsonl; echo ===; ls {path}/work/*.rep")
    if rc:
        raise SystemExit(f"ssh {host}: {err[:300]}")
    resp, reps = out.split("===\n")
    res = {}
    for l in resp.splitlines():
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("length_s", 0) >= 60 and r.get("sent", 1) > 0:
            res.setdefault(r["game"], r)
    rep_of = {}
    for p in reps.split():
        m = re.search(r"rchon(\d+)_", os.path.basename(p))
        if m and int(m.group(1)) in res:
            rep_of[int(m.group(1))] = p
    games = sorted(rep_of)[:n]
    if not games:
        raise SystemExit(f"{hostpath}: no valid game with a replay")
    man = {}
    args = []
    for g in games:
        lab = f"{model}_{level}_{g}"
        r = res[g]
        man[lab] = dict(model=model, level=level, res={k: r.get(k) for k in ("won", "length_s", "adjudicated", "adj_t", "adj_p", "units_lost", "units_destroyed",
                                                                          "buildings_lost", "buildings_destroyed")})
        args.append(f"{lab}={rep_of[g]}")
    W = f"/scratch/user/issue/{tag}"
    side = rep_of[games[0]] + ".wr.json"
    script = f"""set -e
mkdir -p /scratch/user/issue/tools {W}; rm -rf {W}/rs {W}/done {W}/failed
cat > {W}/manifest.json <<'EOF'
{json.dumps(man)}
EOF
cat > {W}/run.sh <<'EOF'
set -e
trap 'touch {W}/failed' ERR
test -s /scratch/user/audit/templates.json && test -s /scratch/user/audit/pro_facts.jsonl
cd /scratch/user/gate; . tools/rs_env.sh
export WARROOM_TEMPLATES=/scratch/user/audit/templates.json SIDECAR={side}
I=/scratch/user/issue/tools; cd /scratch/user/angplay2/tree
nice -n 19 $PY $I/rs_extract_sidecar.py {W}/rs {par} {' '.join(args)}
nice -n 19 $PY $I/bot_replay_audit.py bot --npz {W}/rs/npz --manifest {W}/manifest.json --spawns /scratch/user/audit/pro_facts.jsonl --out {W}/facts.jsonl --workers 6
nice -n 19 $PY $I/issue_host.py extras --npz {W}/rs/npz --out {W}/extras.jsonl
touch {W}/done
EOF
nohup nice -n 19 bash {W}/run.sh > {W}/run.out 2>&1 < /dev/null &
"""
    scp_to(host, [os.path.join(HERE, f) for f in ("issue_host.py", "bot_replay_audit.py", "pro_push_stats.py", "rs_extract_sidecar.py")],
           "/scratch/user/issue/tools/") if ssh(host, "mkdir -p /scratch/user/issue/tools")[0] == 0 else None
    # (4 Nov) the audit references must be on the host: hostb had no /scratch/user/audit, so bot_replay_audit died at import, run.sh
    # still touched `done` and the scp of facts.jsonl failed.  Push whichever is missing; run.sh now fails loudly (set -e, `failed` marker).
    refs = {"templates.json": TEMPLATES_LOCAL, "pro_facts.jsonl": os.path.join(REF, "pro_facts.jsonl")}
    rc, out, _ = ssh(host, "mkdir -p /scratch/user/audit; cd /scratch/user/audit; for f in " + " ".join(refs) + "; do test -s $f || echo $f; done")
    missing = [refs[f] for f in out.split() if f in refs]
    if missing:
        print(f"{host}: pushing audit references {[os.path.basename(m) for m in missing]}", flush=True)
        scp_to(host, missing, "/scratch/user/audit/")
    rc, out, err = ssh(host, script)
    if rc:
        raise SystemExit(f"launch on {host}: {err[:300]}")
    t0 = time.time()
    while time.time() - t0 < wait_min * 60:
        time.sleep(30)
        rc, out, _ = ssh(host, f"test -f {W}/done && echo DONE; test -f {W}/failed && echo FAILED; ls {W}/rs/npz 2>/dev/null | grep -c npz$")
        print(f"[{time.time() - t0:.0f}s] {host}: {' '.join(out.split())}", flush=True)
        if "FAILED" in out:
            _, tail, _ = ssh(host, f"grep -v Warning {W}/run.out | tail -5")
            raise SystemExit(f"{host}: re-simulation failed ({W}/run.out):\n{tail}")
        if "DONE" in out:
            break
    else:
        raise SystemExit(f"{host}: re-simulation not finished after {wait_min} min ({W})")
    scp_from(host, f"{W}/facts.jsonl", fp); scp_from(host, f"{W}/extras.jsonl", ep)
    return jl(fp), jl(ep)


def gather(a, sc=None):
    """sc: a tools/score_tag.py score; when given, a host dir keeps only the games whose seed that host owns (one row per seed by HOST_RANK)."""
    F, E = [], []
    if a.facts:
        f = [r for r in jl(a.facts) if (not a.src or r["src"] == a.src) and (not a.level or r["level"] == a.level)]
        keep = {(r["gid"], r["slot"]) for r in f}
        F += f
        E += [e for e in jl(a.extras) if (e["gid"], e["slot"]) in keep]
    for d in a.dirs:
        if re.match(r"^[A-Za-z0-9_-]{2,}:/", d):
            f, e = resim(d, a.model_name, a.level, a.n, a.par, a.force, a.wait)
            if sc is not None:
                host = d.split(":", 1)[0]
                gm = lambda r: int(str(r["gid"]).rsplit("_", 1)[1])
                own = sc["owner"]
                f = [r for r in f if own.get(gm(r)) == host]
                e = [r for r in e if own.get(gm(r)) == host]
        else:
            f, e = jl(os.path.join(d, "facts.jsonl")), jl(os.path.join(d, "extras.jsonl"))
        F += f; E += e
    return F, E


# ----------------------------------------------------------------- registry, thresholds, verdicts
def thr_of(cfg, proval):
    t = cfg.get("thr")
    if isinstance(t, dict):
        if proval is None:
            return cfg["thr_static"]
        if "pro_plus" in t:
            return proval + t["pro_plus"]
        if "pro_x" in t:
            return proval * t["pro_x"]
    return t


def margin(cfg, thr, v):
    k = cfg["kind"]
    if k == "le":
        return thr - v
    if k == "ge":
        return v - thr
    return min(v - thr[0], thr[1] - v)


def tol_of(cfg, thr):
    if "tol" in cfg:
        return cfg["tol"]
    ref = (thr[1] - thr[0]) if isinstance(thr, list) else abs(thr)
    return max(0.1 * ref, 1e-6)


def verdict(cfg, thr, v, hist_vals):
    if v is None:
        return "N/A", None
    m = margin(cfg, thr, v)
    best = None
    for hv, ht in hist_vals:
        if hv is None:
            continue
        hm = margin(cfg, ht, hv)
        if best is None or hm > best[0]:
            best = (hm, hv)
    tol = tol_of(cfg, thr)
    if best is not None and best[0] >= 0 and m < 0 and best[0] - m > tol:
        return "REGRESSED", best[1]
    if best is not None and m - best[0] > tol:
        return "IMPROVED", best[1]
    return ("PASS" if m >= 0 else "FAIL"), (best[1] if best else None)


def adjust_verdict(cfg, thr, v, detail, verd, best, base_ci=None):
    """info metrics (per-game counts that grow with game length: base-model audit 5 Nov) give no verdict; a REGRESSED metric with a bootstrap CI that still contains the earlier best value is no measurable change"""
    if v is None:
        return verd
    if cfg.get("info"):
        return "INFO"
    ci = (detail or {}).get("ci")
    if verd == "REGRESSED" and ci and best is not None and (ci[0] <= best <= ci[1] or (base_ci and ci[0] <= base_ci[1] and base_ci[0] <= ci[1])):
        return "PASS" if margin(cfg, thr, v) >= 0 else "FAIL"
    return verd


def fmt(v, cfg=None):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    u = (cfg or {}).get("unit", "")
    return (f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}") + u


def thr_text(cfg, thr):
    if isinstance(thr, list):
        return f"{fmt(thr[0])}..{fmt(thr[1])}{cfg.get('unit', '')}"
    return ("<= " if cfg["kind"] == "le" else ">= ") + fmt(thr, cfg)


# ----------------------------------------------------------------- docs
def render_md(issues, hist):
    models = []
    last = {}
    for h in hist:
        if h["model"] not in models:
            models.append(h["model"])
        last[(h["model"], h["level"])] = h
    cur = {m: next((last[(m, lv)] for lv in ("hard", "medium", "easy") if (m, lv) in last), None) for m in models}
    L = ["# Behaviour issues registry", "",
         "Generated by `tools/issue_check.py` from `tools/issues.json` and `tools/issue_history.jsonl`; edit `tools/issues.json`, not this file. "
         "Run `python tools/issue_check.py <gate result dir(s)> --model-name X` after every test run; it exits nonzero when a previously "
         "passing issue regresses. The user watches replays only for new behaviour.", "",
         "Statuses: open, fixed, recurred (was fixed, fails again), unconfirmed, not reproduced. Source: user / audit / diagnosis / gate / infra. Per-run ledger: docs/ITERATIONS.md. Verdicts per model (Hard, nocheat+oil unless noted): ok = metric passes, "
         "FAIL = it does not, `-` = not measured. Values are medians/shares over the sampled games (24 per model for the replay metrics).", ""]
    L += ["## Summary", "", "| id | issue | reported | status | " + " | ".join(models) + " |", "|---|---|---|---|" + "---|" * len(models)]
    for i in issues["issues"]:
        cells = []
        for m in models:
            h = cur[m]
            if not h or not i.get("metrics"):
                cells.append("-"); continue
            vs = [h["verdicts"].get(k) for k in i["metrics"] if k in h["verdicts"]]
            vs = [v for v in vs if v and v != "N/A"]
            if not vs:
                cells.append("-")
            else:
                bad = [v for v in vs if v in ("FAIL", "REGRESSED")]
                cells.append(("FAIL" if "FAIL" in vs or "REGRESSED" in vs else "ok") + (f" ({len(bad)}/{len(vs)})" if bad and len(vs) > 1 else ""))
        L.append(f"| {i['id']} | {i['title']} | {i['reported']} | **{i['status']}** | " + " | ".join(cells) + " |")
    L += ["", "## Metrics (current value per model; pro = same measure on the pros' games)", "",
          "| metric | what | pro | pass | " + " | ".join(models) + " |", "|---|---|---|---|" + "---|" * len(models)]
    for mid, cfg in issues["metrics"].items():
        row = []
        pro = None
        for m in models:
            h = cur[m]
            if h and mid in h["values"]:
                row.append(fmt(h["values"][mid], cfg) + (" " + h["verdicts"][mid] if h["verdicts"].get(mid) in ("FAIL", "REGRESSED") else ""))
                pro = h["pro"].get(mid, pro); thr = h["thr"].get(mid)
            else:
                row.append("-")
        thr = next((cur[m]["thr"].get(mid) for m in models if cur[m] and mid in cur[m]["thr"]), cfg.get("thr_static", cfg.get("thr")))
        L.append(f"| `{mid}` | {cfg['desc']} | {fmt(pro if pro is not None else cfg.get('pro_doc'), cfg)} | "
                 f"{thr_text(cfg, thr) if thr is not None else '-'} | " + " | ".join(row) + " |")
    L += ["", "## Issues", ""]
    for i in issues["issues"]:
        L += [f"### {i['id']}. {i['title']}  [{i['status']}]", "",
              f"- Source: {i.get('source', 'user')}" + (f"; user: \"{i['user']}\"" if i['user'] else "") + f" (reported {i['reported']}).",
              f"- Metric: {i['metric_text']}", f"- Pro target: {i['pro_target']}", f"- Pass threshold: {i['pass_text']}"]
        if i.get("current"):
            L.append(f"- Current: {i['current']}")
        if i.get("notes"):
            L.append(f"- Notes: {i['notes']}")
        if i.get("history"):
            L.append("- History: " + "; ".join(f"{h['date']} {h['status']}" + (f" [{h['run']}]" if h.get("run") else "") + f": {h['note']}" for h in i["history"]))
        L.append("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------- iteration ledger
def hrow(hist, ref):
    """Latest history row for {model, level}."""
    if not ref:
        return None
    rows = [h for h in hist if h["model"] == ref["model"] and h["level"] == ref["level"]]
    return rows[-1] if rows else None


def aim_verdict(cfg, thr_b, thr_a, vb, va):
    mb, ma = margin(cfg, thr_b, vb), margin(cfg, thr_a, va)
    tol = tol_of(cfg, thr_a)
    if ma >= 0:
        return "achieved"
    if ma - mb > tol:
        return "partial"
    if mb - ma > tol:
        return "made worse"
    return "not achieved"


def fill_iteration(it, issues, hist, a_row=None):
    """Fill results and side effects of iteration `it` from issue_history rows (base_run -> result_run). Returns True if filled."""
    b, r = hrow(hist, it.get("base_run")), a_row or hrow(hist, it.get("result_run"))
    if not b or not r:
        return False
    M = issues["metrics"]

    def ok(m):
        return m in M and m in r["values"] and m in b["values"] and r["values"][m] is not None and b["values"][m] is not None
    done = set()
    for am in it["aims"]:
        m = am.get("metric")
        if am.get("manual"):          # a hand-written verdict (e.g. a gate SPRT overrides the played-out win share) is never regenerated
            done.add(m)
            continue
        if not m or not ok(m):
            continue
        cfg = M[m]
        # (4 Nov) an aim's own pre-registered pass line ("thr") wins over the metric's generic one: it08's win aim (> 0.53) was marked
        # "achieved" at 0.15 because the generic win line is >= 0.00.
        tb, ta = (am["thr"], am["thr"]) if "thr" in am else (b["thr"][m], r["thr"][m])
        am["before"] = fmt(b["values"][m], cfg) + f" (pro {fmt(b['pro'].get(m), cfg)})"
        am["after"] = fmt(r["values"][m], cfg) + f" (pass {thr_text(cfg, ta)})"
        am["verdict"] = aim_verdict(cfg, tb, ta, b["values"][m], r["values"][m])
        am["auto"] = True
        done.add(m)
    side = []
    for m, cfg in M.items():
        if m in done or not ok(m):
            continue
        v = aim_verdict(cfg, b["thr"][m], r["thr"][m], b["values"][m], r["values"][m])
        pb, pa = margin(cfg, b["thr"][m], b["values"][m]) >= 0, margin(cfg, r["thr"][m], r["values"][m]) >= 0
        if (pb and not pa) or (v == "made worse" and not pa):
            side.append(f"WORSE {m}: {fmt(b['values'][m], cfg)} -> {fmt(r['values'][m], cfg)} (pass {thr_text(cfg, r['thr'][m])})")
        elif (pa and not pb) or v == "partial":
            side.append(f"BETTER {m}: {fmt(b['values'][m], cfg)} -> {fmt(r['values'][m], cfg)}")
    it["auto_side_effects"] = side
    it["result"] = dict(model=r["model"], level=r["level"], n=r["n"], wins=r["wins"], base=b["model"],
                        regressed=[m for m, v in r["verdicts"].items() if v == "REGRESSED"],
                        fails=sum(1 for v in r["verdicts"].values() if v in ("FAIL", "REGRESSED")), of=sum(1 for v in r["verdicts"].values() if v != "N/A"))
    if r.get("score"):          # W/L/T of the whole tag from tools/score_tag.py (the audited n/wins above are only the played-out games with a replay)
        sc = r["score"]
        it["result"].update(W=sc["W"], L=sc["L"], T=sc["T"], seeds=sc["n"], wilson95=sc["wilson95"], protocol=sc["protocol"], sprt_seed_order=sc["sprt_seed_order"])
    return True


def gap_rank(issues, hist, cb):
    """Failing metrics of the current best row, ranked by relative distance from the pro value."""
    r = hrow(hist, cb)
    if not r:
        return []
    out = []
    owner = {}
    for i in issues["issues"]:
        for m in i.get("metrics", []):
            owner.setdefault(m, i)
    for m, cfg in issues["metrics"].items():
        v = r["values"].get(m)
        if v is None or r["verdicts"].get(m) not in ("FAIL", "REGRESSED"):
            continue
        pv = r["pro"].get(m)
        thr = r["thr"][m]
        mg = margin(cfg, thr, v)
        scale = abs(pv) if pv else (abs(thr[1] - thr[0]) if isinstance(thr, list) else (abs(thr) or 1.0))
        gap = abs(v - pv) / scale if pv is not None else abs(mg) / scale
        i = owner.get(m)
        out.append((gap, m, i["id"] if i else "-", fmt(v, cfg), fmt(pv, cfg), thr_text(cfg, thr)))
    return sorted(out, reverse=True)


def render_iter(its, issues, hist):
    ids = {i["id"]: i for i in issues["issues"]}
    cb = its["current_best"]
    L = ["# Iteration ledger", "",
         "Generated by `tools/issue_check.py` from `tools/iterations.json`, `tools/issues.json` and `tools/issue_history.jsonl`; edit the json, not this file. "
         "One block per run: which problems it carried in, what it aimed at, what was changed, what happened. "
         "`python tools/issue_check.py <dirs> --model-name X --iteration itNN` fills results and side effects from the replay metrics. "
         "Issue ids refer to docs/BEHAVIOUR_ISSUES.md. W/L/T = wins/losses/time-outs against Hard.", "",
         "## Now", "", f"- **Current best:** {cb['config']} (iteration {cb['iteration']}).",
         f"- **Failing metrics, ranked by gap from the pros** ({cb['model']}, {cb['level']}; gap = |value - pro| / pro):", ""]
    rk = gap_rank(issues, hist, cb)
    L += ["| # | issue | metric | value | pro | pass |", "|---|---|---|---|---|---|"]
    for n, (g, m, iid, v, pv, th) in enumerate(rk[:10], 1):
        L.append(f"| {n} | {iid} {ids[iid]['title'] if iid in ids else ''} | `{m}` | {v} | {pv} | {th} |")
    nm = [i for i in issues["issues"] if i["status"] in ("open", "recurred") and not i.get("metrics")]
    if nm:
        L += ["", "Open without a gate metric yet: " + "; ".join(f"{i['id']} {i['title']}" for i in nm) + "."]
    nr = its["next_run"]
    L += ["", "- **Next run aims at:** " + ", ".join(f"{k} ({ids[k]['title']})" for k in nr["aims"] if k in ids) + f". {nr['text']}", ""]
    rec = [i for i in issues["issues"] if i["status"] == "recurred" or any(h["status"].startswith("recurred") for h in i.get("history", []))]
    L += ["## Fixed, then recurred", ""]
    if rec:
        for i in rec:
            L.append(f"- {i['id']} {i['title']} [{i['status']}]: " + "; ".join(f"{h['date']} {h['status']} [{h['run']}] {h['note']}" for h in i["history"] if h["status"] != "open"))
    else:
        L.append("- none")
    L += ["", "## Runs", "", "| id | date | run | aims | result | verdicts |", "|---|---|---|---|---|---|"]
    for it in its["iterations"]:
        res = it.get("result")
        rs = (f"{res['model']}: {res['fails']}/{res['of']} metrics fail, {res['wins']}/{res['n']} audited games won"
              + (f"; score_tag W/L/T {res['W']}/{res['L']}/{res['T']} of {res['seeds']}, Wilson95 {res['wilson95'][0]:.3f}-{res['wilson95'][1]:.3f}, {res['protocol']}" if res.get("W") is not None else "")) if res else "-"
        L.append(f"| {it['id']} | {it['date']} | {it['title']} | {', '.join(sorted({a['issue'] for a in it['aims']}))} | {rs} | "
                 + ", ".join(f"{a['issue']}: {a['verdict']}" for a in it["aims"]) + " |")
    L.append("")
    for it in its["iterations"]:
        b = it["base"]
        L += [f"## {it['id']} {it['title']} ({it['date']})", "",
              f"- Base: {b['model']} (md5 {b['md5']}); {b['flags']}.",
              "- Carried in: " + "; ".join(f"{c['issue']} {c['value']}" for c in it["carried"]) + ".",
              "- Changed: " + "; ".join(it["changes"]) + ".", "", "| issue | metric | hypothesis | target | before | after | verdict |", "|---|---|---|---|---|---|---|"]
        for a in it["aims"]:
            L.append(f"| {a['issue']} | {a.get('metric') or '-'} | {a['hypothesis']} | {a['target']} | {a['before']} | {a['after']} | **{a['verdict']}**{' (auto)' if a.get('auto') else ''} |")
        se = it.get("side_effects", []) + it.get("auto_side_effects", [])
        L += ["", "- Side effects: " + ("; ".join(se) if se else "none recorded") + ".",
              "- New problems: " + (", ".join(f"{k} {ids[k]['title']}" for k in it["new_problems"] if k in ids) or "none") + ".",
              "- Next aims: " + (", ".join(it["next_aims"]) or "none") + ".", f"- Notes: {it['notes']}"] + [f"- Stage {x['stage']} arm {x['arm']}: **{x['verdict']}** - {x['values']}" for x in it.get("stage_results", [])] + [""]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------- main
def load_npz(path):
    import glob
    if path and os.path.isfile(path) and path.endswith(".txt"):
        fs = [l.strip() for l in open(path) if l.strip()]
    elif path and os.path.isdir(path):
        fs = sorted(glob.glob(os.path.join(path, "*.npz")))
    else:
        return None, 0
    return [np.load(f) for f in fs], len(fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*"); ap.add_argument("--model-name")
    ap.add_argument("--iteration"); ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--iterations", default=os.path.join(HERE, "iterations.json"))
    ap.add_argument("--iter-doc", default=os.path.join(ROOT, "docs", "ITERATIONS.md"))
    ap.add_argument("--level", default=None); ap.add_argument("--n", type=int, default=24); ap.add_argument("--par", type=int, default=12)
    ap.add_argument("--facts"); ap.add_argument("--extras"); ap.add_argument("--src")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--wait", type=int, default=45)
    ap.add_argument("--no-fail", action="store_true"); ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--score-tag", help="gate tag of these dirs: keep one row per seed (HOST_RANK) and record W/L/T from tools/score_tag.py, the one scorer")
    ap.add_argument("--no-gaps", action="store_true", help="skip the pro-universal gaps (tools/pro_gaps.py), which run automatically with --score-tag")
    ap.add_argument("--protocol", default="unverified")
    ap.add_argument("--expect", type=int, default=None, help="with --score-tag: protocol cap (seeds 0..expect-1)")
    ap.add_argument("--base-model", help="compare with the latest earlier row of this model name (e.g. v7ab139_c) instead of the best of all earlier runs")
    ap.add_argument("--npz", help="dir of extracted npz games of this model (one per game) for the fixed-window metrics; without it they are N/A")
    ap.add_argument("--pro-npz", help="dir or .txt list of the pro npz files (default: the held-out list C:/WarRoomBot/base_audit/pro_val_paths.txt)")
    ap.add_argument("--issues", default=os.path.join(HERE, "issues.json"))
    ap.add_argument("--history", default=os.path.join(HERE, "issue_history.jsonl"))
    ap.add_argument("--doc", default=os.path.join(ROOT, "docs", "BEHAVIOUR_ISSUES.md"))
    ap.add_argument("--pro-facts", default=os.path.join(REF, "pro_facts.jsonl"))
    ap.add_argument("--pro-extras", default=os.path.join(REF, "pro_extras.jsonl"))
    a = ap.parse_args()
    if a.render_only:
        issues = json.load(open(a.issues, encoding="utf-8")); hist = jl(a.history)
        its = json.load(open(a.iterations, encoding="utf-8"))
        for it in its["iterations"]:
            fill_iteration(it, issues, hist)
        json.dump(its, open(a.iterations, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        open(a.doc, "w", encoding="utf-8", newline="\n").write(render_md(issues, hist))
        open(a.iter_doc, "w", encoding="utf-8", newline="\n").write(render_iter(its, issues, hist))
        return
    if not a.model_name:
        ap.error("--model-name is required")
    if not a.level:
        m = re.search(r"(easy|medium|hard)", " ".join(a.dirs) + " " + (a.src or ""))
        a.level = m.group(1) if m else "hard"
    issues = json.load(open(a.issues, encoding="utf-8"))
    hist = jl(a.history) if os.path.exists(a.history) else []
    sc = None
    if a.score_tag:
        import score_tag as ST
        lvl_dir = os.path.basename(a.dirs[0].rstrip("/")) if a.dirs else "hard_nocheat_oil"
        sc = ST.score_tag(a.score_tag, lvl_dir, a.protocol, expect=a.expect)
        print(f"score_tag {a.score_tag}: W/L/T {sc['W']}/{sc['L']}/{sc['T']} of {sc['n']}, Wilson95 {sc['wilson95']}, missing seeds {sorted(sc['missing'])}, post-gap not scored {sc['post_gap']}")
    gaps, gaps_new = {}, False
    if a.score_tag and not a.no_gaps:
        import pro_gaps as PG
        known = {m for m, c in issues["metrics"].items() if c.get("gap_key")}
        gaps = PG.issue_gaps(a.score_tag, lvl_dir, a.protocol, a.expect, known)
        for mid, g in gaps.items():                    # each flagged gap / near miss becomes a metric + an issue (docs/PRO_UNIVERSAL_GAPS.md)
            if mid in issues["metrics"]:
                continue
            issues["metrics"][mid] = dict(desc=g["desc"], kind="ge", thr=PG.PRO_MIN, unit="", gap_key=g["key"], no_pro=True)
            n = 1 + max([int(i["id"][1:]) for i in issues["issues"] if i["id"][1:].isdigit()] or [0])
            issues["issues"].append(dict(id=f"I{n:02d}", title=f"Pro-universal gap: {g['key']}", user="(automatic) pros do this in >= 90% of games, the bot does not",
                                         reported=datetime.date.today().isoformat(), status="open", metrics=[mid],
                                         metric_text=f"{mid}: {g['desc']}", pro_target=f"Pros: {g['pro']:.0%} of games (top players {g['top']:.0%}).",
                                         pass_text=f"bot share >= {PG.PRO_MIN:.0%} of eligible games", current="", source="audit",
                                         notes="Opened by tools/pro_gaps.py via issue_check; detail in docs/PRO_UNIVERSAL_GAPS.md. Fixed automatically when the metric passes; REGRESSED -> recurred when it fails again.",
                                         history=[dict(date=datetime.date.today().isoformat(), status="open", run=a.model_name, note="opened by pro_gaps")]))
            gaps_new = True
    F, E = gather(a, sc)
    if not F:
        raise SystemExit("no games")
    pro = load_pro(a.pro_facts, a.pro_extras) if os.path.exists(a.pro_facts) else None
    bot = Data(F, E, pro.modes if pro else {})
    bot.Z, nz_bot = load_npz(a.npz)
    if pro is not None and bot.Z:
        pro.Z, _ = load_npz(a.pro_npz or NPZ_PRO)
    prior = [h for h in hist if h["level"] == a.level]
    if a.base_model:        # compare with one named earlier run (the latest row of that model), not the best of all earlier models
        prior = [h for h in prior if h["model"] == a.base_model][-1:]
        if not prior:
            raise SystemExit(f"no earlier {a.level} run of model {a.base_model} in {a.history}")
    vals, pros, thrs, verd, det, base = {}, {}, {}, {}, {}, {}
    pro_det = {}
    for mid, cfg in issues["metrics"].items():
        if cfg.get("gap_key"):
            g = gaps.get(mid)
            vals[mid], pros[mid], det[mid] = (g["bot"] if g else None), (g["pro"] if g else None), ({"n": g["n"], "dwin": g["dwin"]} if g else {})
            thrs[mid] = thr_of(cfg, None)
            verd[mid], base[mid] = verdict(cfg, thrs[mid], vals[mid], [(h["values"].get(mid), h["thr"].get(mid, thrs[mid])) for h in prior])
            continue
        fn = FUNCS[cfg.get("fn", mid)]
        v, d = fn(bot)
        pv = None
        if pro is not None and not cfg.get("no_pro"):
            pv, pd = fn(pro)
            pro_det[mid] = pd
        if mid == "rot_rms_ratio":
            v = rot_rms_ratio(det.get("rot_far_frac", {}), pro_det.get("rot_far_frac", {}))
            pv = 1.0
        vals[mid], pros[mid], det[mid] = v, pv, d
        if pv is None:
            pv = cfg.get("pro_doc")
        thrs[mid] = thr_of(cfg, pros[mid] if pros[mid] is not None else None)
        verd[mid], base[mid] = verdict(cfg, thrs[mid], v, [(h["values"].get(mid), h["thr"].get(mid, thrs[mid])) for h in prior])
        verd[mid] = adjust_verdict(cfg, thrs[mid], v, d, verd[mid], base[mid], (prior[-1].get("detail", {}).get(mid, {}).get("ci") if prior else None))
    # print
    print(f"issue_check {a.model_name} [{a.level}] n={len(F)} games, {len(prior)} earlier runs of this level")
    w = max(len(m) for m in vals)
    print(f"{'metric'.ljust(w)}  {'value':>9} {'pro':>8} {'pass':>14} {'prev best':>9}  verdict")
    for mid, cfg in issues["metrics"].items():
        print(f"{mid.ljust(w)}  {fmt(vals[mid], cfg):>9} {fmt(pros[mid], cfg):>8} {thr_text(cfg, thrs[mid]):>14} {fmt(base[mid], cfg):>9}  {verd[mid]}")
    reg = [m for m, v in verd.items() if v == "REGRESSED"]
    cnt = {k: sum(1 for v in verd.values() if v == k) for k in ("PASS", "FAIL", "REGRESSED", "IMPROVED", "INFO", "N/A")}
    for mid, dd in det.items():
        if dd.get("n") is not None and dd.get("window"):
            print(f"  window {mid}: {dd['window']}, n = {dd['n']} games lasting it")
    print("summary:", cnt, "| REGRESSED:", reg or "none")
    row = dict(ts=datetime.datetime.now().isoformat(timespec="seconds"), model=a.model_name, level=a.level, n=len(F),
               wins=int(sum(bool(f.get("won")) for f in F)), values=vals, pro=pros, thr=thrs, verdicts=verd,
               detail={k: v for k, v in det.items() if v})
    if sc is not None:
        row["score"] = {k: sc[k] for k in ("W", "L", "T", "n", "wilson95", "protocol", "sprt_seed_order")}
        row["score"]["missing"] = sorted(sc["missing"])
    if not a.no_write:
        with open(a.history, "a", encoding="utf-8") as fo:
            fo.write(json.dumps(row) + "\n")
        hist.append(row)
        changed = bool(gaps)
        for i in issues["issues"]:
            if i["status"] == "open" and i["source"] == "audit" and any(issues["metrics"][m].get("gap_key") and verd.get(m) in ("PASS", "IMPROVED") for m in i.get("metrics", [])):
                i["status"] = "fixed"; changed = True
                i.setdefault("history", []).append(dict(date=row["ts"][:10], status="fixed", run=a.model_name, note="gap closed: metric passes"))
            if i["status"] == "fixed" and any(verd.get(m) == "REGRESSED" for m in i.get("metrics", [])):
                i["status"] = "recurred"; changed = True
                i.setdefault("history", []).append(dict(date=row["ts"][:10], status="recurred", run=a.model_name,
                                                        note=", ".join(f"{m} {fmt(vals[m], issues['metrics'][m])}" for m in i["metrics"] if verd.get(m) == "REGRESSED")))
        if changed:
            json.dump(issues, open(a.issues, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        open(a.doc, "w", encoding="utf-8", newline="\n").write(render_md(issues, hist))
        if os.path.exists(a.iterations):
            its = json.load(open(a.iterations, encoding="utf-8"))
            if a.iteration:
                it = next((x for x in its["iterations"] if x["id"] == a.iteration), None)
                if it is None:
                    raise SystemExit(f"no iteration {a.iteration} in {a.iterations}")
                if not it.get("base_run"):
                    raise SystemExit(f"iteration {a.iteration} has no base_run (model+level of the previous run)")
                it["result_run"] = dict(model=a.model_name, level=a.level)
                fill_iteration(it, issues, hist, row)
                print(f"iteration {a.iteration}:", *[f"{x['issue']} {x.get('metric') or ''} {x['verdict']}" for x in it["aims"]], sep="\n  ")
                print("  side effects:", it["auto_side_effects"] or "none")
            json.dump(its, open(a.iterations, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            open(a.iter_doc, "w", encoding="utf-8", newline="\n").write(render_iter(its, issues, hist))
    sys.exit(1 if reg and not a.no_fail else 0)


if __name__ == "__main__":
    main()
