"""The post step's verdict (host_gate.sh post, 4 Nov). post.done says "post-done" only when rs_score.py exited 0 with a whole
re-score, every replay has its edge trace and every game its engine re-simulation; else "post-failed: <host>: <why>" (v7_gate stops
on it, or with --partial-post scores the games that have all three and says k of n).
usage: python -I post_verdict.py DIR RC
  DIR: the rung's folder: work/*.rep, trace/bot_<replay>.json, rs/npz/g<game>_<slot>.npz, rs/scored.jsonl, rs/scored.count.json
  RC: rs_score.py's exit code
  writes DIR/post.done (whole or not at all) and a line to DIR/post.log; exits 0 on post-done, 1 on post-failed.
A whole re-score: rs/scored.count.json (rs_score.py writes it after its own check that every kept decision of every game has its
row) names every npz of rs/npz, as scored or as left out (no RES row: a game the gate does not score), and rs/scored.jsonl has that
many rows of each scored one.
(4 Nov: the step wrote post-done whatever happened. On the v6_tost re-post rs_score.py exited 1 on hosta and hostb, wrote no
rows, and post.done said post-done.) The standard library only."""
import glob
import json
import os
import re
import socket
import sys
import time

COUNT = "scored.count.json"          # rs_score.count_path of rs/scored.jsonl


def game_label(rep):
    """rc<level letters><game>_<hash>.rep -> g<game>, the name of the game's npz (host_gate.sh gives rs_extract.py g<game>=<replay>)."""
    m = re.match(r"^rc[a-z]*(\d+)_", os.path.basename(rep))
    return f"g{m.group(1)}" if m else None


def tail(path, n=3, width=300):
    try:
        with open(path, errors="replace") as f:
            lines = [x.strip() for x in f if x.strip()]
    except OSError:
        return f"(no {path})"
    return " | ".join(lines[-n:])[:width]


def rescore_problems(d, npz):
    """(what is wrong with rs/scored.jsonl against rs/scored.count.json, the counts)."""
    cp, sp = os.path.join(d, "rs", COUNT), os.path.join(d, "rs", "scored.jsonl")
    try:
        with open(cp) as f:
            count = json.load(f)
        files, left = dict(count["files"]), list(count.get("left_out") or [])
    except OSError:
        return [f"rs_score exited 0 without writing {cp}"], {}
    except (ValueError, KeyError, TypeError) as e:
        return [f"{cp} unreadable: {e!r}"], {}
    out = []
    missed = sorted(npz - set(files) - set(left))
    if missed:
        out.append(f"{len(missed)} npz neither scored nor left out by rs_score: {missed[:4]}")
    got, broken = {}, 0
    if os.path.isfile(sp):
        with open(sp, errors="replace") as f:
            for x in f:
                try:
                    k = json.loads(x)["file"]
                    got[k] = got.get(k, 0) + 1
                except (ValueError, KeyError, TypeError):
                    broken += 1
    else:
        out.append(f"no {sp}")
    short = [(k, got.get(k, 0), n) for k, n in sorted(files.items()) if got.get(k, 0) != n]
    if os.path.isfile(sp) and (short or broken):
        out.append(f"rs/scored.jsonl: {len(short)} of {len(files)} files with other rows than rs_score counted (file, rows, counted): "
                   f"{short[:4]}; {broken} unreadable lines")
    return out, {"rows": sum(got.values()), "left_out": len(left), "rs_score_md5": count.get("rs_score_md5"),
                 "model_md5": count.get("model_md5"), "rs_score_s": count.get("seconds")}


def problems(d, rc):
    """(what is wrong, the counts)."""
    reps = sorted(glob.glob(os.path.join(d, "work", "*.rep")))
    n = {"replays": len(reps)}
    if not reps:
        return [f"no replays in {d}/work"], n
    out = []
    if rc != 0:
        out.append(f"rs_score rc={rc}: {tail(os.path.join(d, 'rs', 'score.log'))}")
    names = [os.path.basename(r)[:-4] for r in reps]
    no_trace = [b for b in names if not os.path.isfile(os.path.join(d, "trace", f"bot_{b}.json"))]
    if no_trace:
        out.append(f"{len(no_trace)} of {len(reps)} replays without their edge trace ({d}/trace/log.txt): {no_trace[:4]}")
    games = sorted({game_label(r) for r in reps} - {None})
    npz = {os.path.basename(p) for p in glob.glob(os.path.join(d, "rs", "npz", "*.npz"))}
    no_npz = [g for g in games if not any(f.startswith(g + "_") for f in npz)]
    n.update(games=len(games), traces=len(names) - len(no_trace), npz=len(npz))
    if no_npz:
        out.append(f"{len(no_npz)} of {len(games)} games without their engine re-simulation ({d}/rs/extract.log): {no_npz[:6]}")
    if rc == 0:                              # (an rs_score that failed is said above; its rows are not read)
        bad, c = rescore_problems(d, npz)
        out += bad
        n.update(c)
    return out, n


def main(argv):
    d, rc = argv[0], int(argv[1])
    host = socket.gethostname().split(".")[0]
    bad, n = problems(d, rc)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    counts = ", ".join(f"{k} {v}" for k, v in n.items() if not k.endswith("md5"))
    verdict = f"post-failed: {host}: " + "; ".join(bad)[:1500] if bad else "post-done"
    with open(os.path.join(d, "post.log"), "a") as f:
        f.write(f"{stamp} verdict ({counts}, rs_score rc={rc}): {verdict}\n")
    pf = os.path.join(d, "post.done")
    with open(pf + ".tmp", "w") as f:
        f.write(verdict + "\n" + ("" if bad else json.dumps(dict(n, host=host, time=stamp)) + "\n"))
    os.replace(pf + ".tmp", pf)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
