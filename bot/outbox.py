"""Per-game trace outbox (remote2). Two roles, both stdlib + numpy, no ssh inside:

  python -m bot.outbox watch --work <run>/work/itNNNN [--out <work>/outbox] [--procs 2] [--keep]
      on hosta next to `bot.online play`: packs every finished g<k>.pkl as soon as it is complete (bot/pack.py, lossless, ~13x smaller),
      writes outbox/g<k>.wrp atomically, deletes the pkl (disk is 91% full; --keep: not), and when PLAYED is there and all
      games are packed writes outbox/results.json and outbox/DONE.
  python -m bot.outbox serve --out <dir> [--have g1.wrp,g2.wrp] [--timeout 14400]
      run through ssh by the PC: streams the outbox files as they appear, framed as one JSON header line + the bytes
      ({"name","size","sha256"}), results.json last, then {"end": [...]}. --have: files the PC already has (resume).
  rolling actors (remote10, 1 Nov): `watch --roll` has no iteration and no end. A game is finished when the slot runner has written
      work/g<g>.done.json (after its pickle); the watcher packs g<g>.pkl to outbox/g<g>.wrp, then copies the done-marker to outbox/g<g>.json
      (so the json is there only when the wrp is complete), and deletes the pickle, the marker and the game's ol*_<g>.* files.
      `serve --roll` streams g<g>.wrp then g<g>.json for every game, for as long as it runs (the learner deletes what it has learned).
  remote tapes (2 Nov, --tape-procs N > 0): the watcher also builds the tape (transport.build_tape_file, nice 19, same code as the PC) of the
      oldest --tape-head complete games of each level that have none, into outbox/g<g>.tape.z; serve streams it when it appears (wrp, tape, json order
      when it is there already); the PC checks it (format, game, wrp md5, model md5, pol_args, code md5) and falls back to its own tape on any doubt.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor

PKL = re.compile(r"^g(\d+)\.pkl$")


def _die_with_parent() -> None:
    """Pool worker initializer (Linux): the worker gets SIGKILL when the watcher dies, whatever way (no orphan pool workers)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, 9)      # PR_SET_PDEATHSIG, SIGKILL
        if os.getppid() == 1:
            os._exit(0)
    except Exception:
        pass


def _pack_one(args):
    src, dst, how = args
    from bot import pack
    blob = pack.pack_game(src, how)
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, dst)
    return src, os.path.getsize(src), len(blob)


DONE = re.compile(r"^g(\d+)\.done\.json$")


def _atomic_copy(src: str, dst: str) -> None:
    with open(src, "rb") as f:
        data = f.read()
    with open(dst + ".tmp", "wb") as f:
        f.write(data)
    os.replace(dst + ".tmp", dst)


def watch_roll(a) -> int:
    """remote10: the rolling watcher (see the module docstring). Runs until killed, a STOP_WATCH file in --work, or --timeout."""
    work, out = a.work, a.out or os.path.join(a.work, "outbox")
    os.makedirs(out, exist_ok=True)
    pending, handled = {}, set()
    t_end = time.time() + a.timeout
    log = open(os.path.join(out, "watch.log"), "a", encoding="utf-8")
    pool = ProcessPoolExecutor(a.procs, initializer=_die_with_parent)
    tpool, tjobs, tmeta, tfail = None, {}, {}, {}      # tape pool; g -> (future, t0); g -> (mtime, level) of every complete game; g -> time of a failed build
    if getattr(a, "tape_procs", 0) > 0:
        import multiprocessing as mp
        from bot import transport
        tpool = ProcessPoolExecutor(a.tape_procs, mp_context=mp.get_context("spawn"), initializer=_die_with_parent)
        if not a.tape_model:
            raise SystemExit("--tape-procs > 0 needs --tape-model (the learner's --model, shipped by bot/roll.py ship_tape_model)")
    last_tape = 0.0
    tm = {"sig": None, "md5": None, "pol": None, "said": None}      # (3 Nov) the tape model and pol follow the files the learner ships, re-read when they change

    def tape_model_now():
        """(model md5, pol args) of the current --tape-model / --tape-pol-file, None while the model file is not there yet (no tape is built then)."""
        try:
            sig = (os.stat(a.tape_model).st_mtime_ns, os.path.getsize(a.tape_model),
                   os.stat(a.tape_pol_file).st_mtime_ns if a.tape_pol_file else None)
        except OSError:
            if tm["said"] != "missing":
                tm["said"] = "missing"
                print(time.strftime("%H:%M:%S"), f"tape builder: waiting for {a.tape_model}" + (f" and {a.tape_pol_file}" if a.tape_pol_file else ""), file=log, flush=True)
            return None
        if sig != tm["sig"]:
            tm["md5"] = transport._md5_path(a.tape_model)
            tm["pol"] = json.load(open(a.tape_pol_file, encoding="utf-8")) if a.tape_pol_file else json.loads(a.tape_pol)
            tm["sig"], tm["said"] = sig, "ok"
            print(time.strftime("%H:%M:%S"), f"tape builder: {a.tape_procs} procs, model {a.tape_model} md5 {tm['md5']}, pol {json.dumps(tm['pol'], sort_keys=True)}, "
                  f"head {a.tape_head} per level, code {transport.tape_code_md5()}", file=log, flush=True)
        return tm["md5"], tm["pol"]

    def tape_step() -> None:
        """Builds the tapes of the oldest --tape-head complete games of each level (the learner takes the oldest first); never more than 2 x procs in flight."""
        nonlocal last_tape
        now = time.time()
        if now - last_tape < 2:
            return
        last_tape = now
        for g, (fut, t0) in list(tjobs.items()):
            if fut.done():
                del tjobs[g]
                try:
                    _, s, nb = fut.result()
                    print(time.strftime("%H:%M:%S"), f"g{g} tape {nb} bytes, {s:.1f}s", file=log, flush=True)
                except Exception as e:
                    tfail[g] = now
                    print(time.strftime("%H:%M:%S"), f"g{g} tape failed:", repr(e)[:200], file=log, flush=True)
        try:
            names = os.listdir(out)
        except OSError:
            return
        have = set(names)
        for n in names:
            m = re.match(r"^g(\d+)\.json$", n)
            if m and m.group(1) not in tmeta:
                try:
                    with open(os.path.join(out, n), "rb") as f:
                        lv = json.loads(f.read()).get("level")
                    tmeta[m.group(1)] = (os.path.getmtime(os.path.join(out, n)), lv)
                except (OSError, ValueError):
                    pass
        for g in [g for g in tmeta if f"g{g}.json" not in have]:
            del tmeta[g]
            tfail.pop(g, None)
        by: dict = {}
        for g, (mt, lv) in tmeta.items():
            by.setdefault(lv, []).append((mt, int(g), g))
        want = []
        for lv, xs in by.items():
            want += [g for _, _, g in sorted(xs)[:a.tape_head]]
        want.sort(key=lambda g: (tmeta[g][0], int(g)))
        cur = tape_model_now()
        if cur is None:
            return
        tmd5, tpol = cur
        for g in want:
            if len(tjobs) >= 2 * a.tape_procs:
                break
            if g in tjobs or f"g{g}.tape.z" in have or f"g{g}.wrp" not in have or now - tfail.get(g, -1e9) < 300:
                continue
            tjobs[g] = (tpool.submit(transport.build_tape_file, (os.path.join(out, f"g{g}.wrp"), os.path.join(out, f"g{g}.tape.z"), g, a.tape_model, tpol, tmd5)), now)

    def finish(g: str) -> None:
        _atomic_copy(os.path.join(work, f"g{g}.done.json"), os.path.join(out, f"g{g}.json"))      # after the wrp: json present = game complete
        if not a.keep:
            mine = re.compile(rf"^(g{g}\.(pkl|done\.json)|ol\d+_{g}\..*)$")
            for n in os.listdir(work):
                if mine.match(n):
                    try:
                        os.remove(os.path.join(work, n))
                    except OSError:
                        pass
        handled.add(g)

    import signal
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))      # a plain `kill` ends the watcher at once; the pool workers die with it (PDEATHSIG); files are renamed into place whole
    while time.time() < t_end:
        stopping = os.path.exists(os.path.join(work, "STOP_WATCH"))      # one last sweep, then out when nothing is being packed
        names = os.listdir(work) if os.path.isdir(work) else []
        for n in names:
            m = DONE.match(n)
            if not m or m.group(1) in pending or m.group(1) in handled:
                continue
            g = m.group(1)
            pkl, dst = os.path.join(work, f"g{g}.pkl"), os.path.join(out, f"g{g}.wrp")
            if os.path.exists(pkl) and not os.path.exists(dst):      # a wrp that exists was renamed into place whole
                pending[g] = (pool.submit(_pack_one, (pkl, dst, a.how)), time.time())
            else:
                finish(g)
                print(time.strftime("%H:%M:%S"), f"g{g} done (no pickle to pack)" if not os.path.exists(dst) else f"g{g} already packed", file=log, flush=True)
        for g, (fut, t0) in list(pending.items()):
            if not fut.done():
                continue
            del pending[g]
            try:
                src, n0, n1 = fut.result()
            except Exception as e:      # a full disk: try again at the next poll
                print(time.strftime("%H:%M:%S"), f"g{g} pack failed, will retry:", repr(e)[:200], file=log, flush=True)
                continue
            finish(g)
            print(time.strftime("%H:%M:%S"), f"g{g} {n0} -> {n1} bytes, {time.time() - t0:.1f}s", file=log, flush=True)
        if tpool is not None:
            tape_step()
        if stopping and not pending:
            break
        time.sleep(a.poll)
    if tpool is not None:
        tpool.shutdown(wait=False, cancel_futures=True)
    print("roll watch ended", file=log, flush=True)
    return 0


def watch(a) -> int:
    if getattr(a, "roll", False):
        return watch_roll(a)
    work, out = a.work, a.out or os.path.join(a.work, "outbox")
    os.makedirs(out, exist_ok=True)
    seen, pending, packed = {}, {}, {}
    t_end = time.time() + a.timeout
    log = open(os.path.join(out, "watch.log"), "a", encoding="utf-8")
    pool = ProcessPoolExecutor(a.procs)
    while time.time() < t_end:
        names = os.listdir(work) if os.path.isdir(work) else []
        played = "PLAYED" in names
        for n in names:
            m = PKL.match(n)
            if not m or n in pending or n in packed:
                continue
            p = os.path.join(work, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            key = (st.st_size, st.st_mtime)
            stable = seen.get(n) == key and time.time() - st.st_mtime >= a.settle
            seen[n] = key
            if stable or (played and time.time() - st.st_mtime >= 1):
                dst = os.path.join(out, f"g{m.group(1)}.wrp")
                if os.path.exists(dst):       # resumed watcher: already packed
                    packed[n] = 0
                    continue
                pending[n] = (pool.submit(_pack_one, (p, dst, a.how)), time.time())
        for n, (fut, t0) in list(pending.items()):
            if not fut.done():
                continue
            del pending[n]
            try:
                src, n0, n1 = fut.result()
            except Exception as e:      # a half-written pickle or a full disk: try again at the next poll
                print(time.strftime("%H:%M:%S"), n, "pack failed, will retry:", repr(e)[:200], file=log, flush=True)
                seen.pop(n, None)
                continue
            packed[n] = n1
            print(time.strftime("%H:%M:%S"), n, f"{n0} -> {n1} bytes, {time.time() - t0:.1f}s", file=log, flush=True)
            if not a.keep:
                try:
                    os.remove(os.path.join(work, n))
                except OSError:
                    pass
        left = [n for n in os.listdir(work) if PKL.match(n)] if os.path.isdir(work) else []
        if played and not pending and not left:
            res = os.path.join(work, "results.json")
            if os.path.exists(res):
                with open(res, "rb") as f:
                    data = f.read()
                with open(os.path.join(out, "results.json.tmp"), "wb") as f:
                    f.write(data)
                os.replace(os.path.join(out, "results.json.tmp"), os.path.join(out, "results.json"))
                with open(os.path.join(out, "DONE.tmp"), "w") as f:
                    f.write(json.dumps(sorted(n for n in os.listdir(out) if n.endswith(".wrp"))))
                os.replace(os.path.join(out, "DONE.tmp"), os.path.join(out, "DONE"))
                print(time.strftime("%H:%M:%S"), "DONE", len(packed), "games", file=log, flush=True)
                return 0
        time.sleep(a.poll)
    print("watch timed out", file=log, flush=True)
    return 3


def _frame(path: str, name: str) -> bytes:
    with open(path, "rb") as f:
        data = f.read()
    h = json.dumps({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}).encode() + b"\n"
    return h + data


def serve_roll(a) -> int:
    """remote10: for every g<g>.json in the outbox (complete game), its g<g>.wrp if there is one, then the json; never ends by itself."""
    out = a.out
    sent = set(x for x in (a.have or "").split(",") if x)
    w = sys.stdout.buffer
    t_end = time.time() + a.timeout
    ppid = os.getppid()
    while time.time() < t_end:
        if os.getppid() != ppid:      # the ssh session that started this is gone (a learner that died): no ghost serve process
            return 0
        if getattr(a, "stdin_guard", False):      # the learner keeps the ssh stdin open; EOF there = the learner (or its ssh) is gone
            import select
            if select.select([0], [], [], 0)[0] and not os.read(0, 4096):
                return 0
        if not os.path.isdir(out):
            time.sleep(a.poll)
            continue
        sent_now = 0
        for j in sorted(n for n in os.listdir(out) if re.match(r"^g\d+\.json$", n)):
            for n in (j[:-5] + ".wrp", j[:-5] + ".tape.z", j):
                if n not in sent and os.path.exists(os.path.join(out, n)):
                    w.write(_frame(os.path.join(out, n), n)); w.flush(); sent.add(n); sent_now += 1
        if not sent_now:
            time.sleep(a.poll)
    return 3


def serve(a) -> int:
    if getattr(a, "roll", False):
        return serve_roll(a)
    out = a.out
    have = set(x for x in (a.have or "").split(",") if x)
    sent = set(have)
    w = sys.stdout.buffer
    t_end = time.time() + a.timeout
    while time.time() < t_end:
        if not os.path.isdir(out):
            time.sleep(a.poll); continue
        done = os.path.exists(os.path.join(out, "DONE"))
        names = sorted(n for n in os.listdir(out) if n.endswith(".wrp") and n not in sent)
        for n in names:
            w.write(_frame(os.path.join(out, n), n)); w.flush(); sent.add(n)
        if done and not names:
            for n in ("results.json",):
                if n not in have:
                    w.write(_frame(os.path.join(out, n), n))
            w.write(json.dumps({"end": sorted(x for x in sent if x.endswith(".wrp"))}).encode() + b"\n"); w.flush()
            return 0
        if not names:
            time.sleep(a.poll)
    return 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.outbox")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch"); w.add_argument("--work", required=True); w.add_argument("--out"); w.add_argument("--procs", type=int, default=2)
    w.add_argument("--how", default="xz"); w.add_argument("--keep", action="store_true"); w.add_argument("--poll", type=float, default=3)
    w.add_argument("--settle", type=float, default=4); w.add_argument("--timeout", type=float, default=4 * 3600)
    w.add_argument("--roll", action="store_true", help="remote10: rolling actors, see the module docstring")
    w.add_argument("--tape-procs", type=int, default=0, help="--roll: processes that build the tapes of the oldest games here (0: the PC builds them)")
    w.add_argument("--tape-head", type=int, default=30, help="--tape-procs: tapes are built for the oldest N complete games of each level")
    # (3 Nov) no default: a hard-coded pass_18 here made every host tape of a v6 run a model mismatch. start_roll*.sh pass <run>/roll/tape_model.pt,
    # which the learner ships from its own --model (bot/roll.py ship_tape_model), with its pol args in <run>/roll/tape_pol.json.
    w.add_argument("--tape-model", default=None)
    w.add_argument("--tape-pol-file", default=None, help="JSON pol args (the learner's), read instead of --tape-pol; re-read when it changes")
    w.add_argument("--tape-pol", default='{"device": "cpu", "temperature": 0.8, "map_name": "!1v1 cxn 3 oils", "upgrade_mask": true, "button_rules": true, "legal_menu": true}')
    s = sub.add_parser("serve"); s.add_argument("--roll", action="store_true"); s.add_argument("--stdin-guard", action="store_true"); s.add_argument("--out", required=True); s.add_argument("--have", default=""); s.add_argument("--poll", type=float, default=1)
    s.add_argument("--timeout", type=float, default=4 * 3600)
    a = ap.parse_args(argv)
    return watch(a) if a.cmd == "watch" else serve(a)


if __name__ == "__main__":
    sys.exit(main())
