#!/usr/bin/env python3
"""Pull the run's logs from every remote host to the PC after each RL iteration (3 Nov 2026), append-only.

Copies log.jsonl, supervisor.log, progress.json, play_*.log, per-iteration json (it*.json, work/it*/results.json) and gate results (gate*.json,
gate*/*.json) from <remote_run> on each host to  C:\\WarRoomBot\\gpu_run_<name>\\remote_logs\\<host>\\  (same relative layout).
Never deletes a local file. A local file that is a prefix of the remote one (a growing log) is replaced by the longer one; a remote file that
differs otherwise is kept as a second copy  <name>.<size>.<md5-8>  instead of overwriting. Only files whose size changed are transferred.
Transport: ssh -x -o BatchMode=yes HOST ... < /dev/null (find, then tar of the changed files); remote paths must be under /scratch.

CLI:   pull_logs.py REMOTE_RUN [--name k3] [--hosts hosta,hostb,hostc,hostd] [--user user] [--dest DIR]
       pull_logs.py --local-src DIR --name test [--dest DIR]      (test mode: DIR plays the role of the remote run dir, host "local")
API:   from bot.pull_logs import pull_all; pull_all(remote_run, name, hosts=HOSTS)   -> {host: [files copied] or error string}; never raises
       (one dead host must not stop the learner); call once per iteration.
"""
import argparse, fnmatch, hashlib, os, shlex, shutil, subprocess, sys, tempfile

HOSTS = ("hosta", "hostb", "hostc", "hostd")
USER = "user"
SSH = ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
PATTERNS = ("log.jsonl", "supervisor.log", "progress.json", "play_*.log", "it*.json", "work/it*/results.json",
            "gate*.json", "gate*/*.json", "*/gate*.json", "gates/*.json")
MAXDEPTH = 4


def wanted(rel):
    r = rel.lower()
    return any(fnmatch.fnmatch(r, p) for p in PATTERNS)


def dest_root(name):
    return os.path.join(r"C:\WarRoomBot" if os.name == "nt" else "/mnt/c/WarRoomBot", f"gpu_run_{name}", "remote_logs")


def _check_remote(path):
    p = path.replace("\\", "/")
    for pre in ("C:/Program Files/Git", "C:/Program Files (x86)/Git"):   # Git Bash rewrites /scratch/... when it starts python.exe
        if p.startswith(pre + "/"):
            p = p[len(pre):]
    if not p.startswith("/scratch/") or ".." in p.split("/") or any(c in p for c in "\n\r\0"):
        raise ValueError(f"remote run dir must be under /scratch and without '..': {path!r}")
    return p.rstrip("/")


def _run(cmd, **kw):
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def list_remote(host, run):
    cmd = SSH + [host, f"find {shlex.quote(run)} -maxdepth {MAXDEPTH} -type f -printf '%P\\t%s\\n'"]
    r = _run(cmd, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"ssh find on {host} failed rc={r.returncode}: {r.stderr.decode(errors='replace')[-300:]}")
    out = {}
    for line in r.stdout.decode(errors="replace").splitlines():
        rel, _, size = line.rpartition("\t")
        if rel and wanted(rel):
            out[rel] = int(size)
    return out


def list_local(src):
    out = {}
    for d, _, files in os.walk(src):
        rel_d = os.path.relpath(d, src).replace(os.sep, "/")
        if rel_d.count("/") >= MAXDEPTH:
            continue
        for fn in files:
            rel = fn if rel_d == "." else f"{rel_d}/{fn}"
            if wanted(rel):
                out[rel] = os.path.getsize(os.path.join(d, fn))
    return out


def fetch_remote(host, run, rels, tmp):
    """tar the files over ssh into tmp (names on the command line, in chunks)."""
    import tarfile
    for i in range(0, len(rels), 40):
        chunk = rels[i:i + 40]
        cmd = SSH + [host, f"tar cf - -C {shlex.quote(run)} " + " ".join(shlex.quote(r) for r in chunk)]
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode="r|") as tar:
            for m in tar:
                if m.isfile() and not os.path.isabs(m.name) and ".." not in m.name.split("/"):
                    tar.extract(m, tmp)
        p.stdout.read()
        err = p.stderr.read().decode(errors="replace")
        if p.wait(timeout=600) != 0:
            raise RuntimeError(f"ssh tar on {host} failed: {err[-300:]}")


def merge(tmp_file, local_file):
    """append-only merge of one fetched file; returns the path written or None when nothing changed."""
    os.makedirs(os.path.dirname(local_file), exist_ok=True)
    data = open(tmp_file, "rb").read()
    if not os.path.exists(local_file):
        shutil.copyfile(tmp_file, local_file)
        return local_file
    old = open(local_file, "rb").read()
    if old == data:
        return None
    if data.startswith(old):                      # growing log: the remote one is the longer version of ours
        shutil.copyfile(tmp_file, local_file)
        return local_file
    if old.startswith(data):                      # remote is shorter (restarted/truncated): keep ours
        return None
    alt = f"{local_file}.{len(data)}.{hashlib.md5(data).hexdigest()[:8]}"
    if os.path.exists(alt):
        return None
    shutil.copyfile(tmp_file, alt)
    return alt


def pull_host(host, run, droot, local_src=None):
    """host label, remote run dir (or local dir) -> list of local files written."""
    ddir = os.path.join(droot, host)
    os.makedirs(ddir, exist_ok=True)
    have = list_local(run) if local_src else list_remote(host, run)
    todo = []
    for rel, size in sorted(have.items()):
        lp = os.path.join(ddir, *rel.split("/"))
        if not (os.path.exists(lp) and os.path.getsize(lp) == size):
            todo.append(rel)
    if not todo:
        return []
    written = []
    with tempfile.TemporaryDirectory(prefix="pull_logs_") as tmp:
        if local_src:
            for rel in todo:
                os.makedirs(os.path.dirname(os.path.join(tmp, *rel.split("/"))), exist_ok=True)
                shutil.copyfile(os.path.join(run, *rel.split("/")), os.path.join(tmp, *rel.split("/")))
        else:
            fetch_remote(host, run, todo, tmp)
        for rel in todo:
            tf = os.path.join(tmp, *rel.split("/"))
            if os.path.isfile(tf):
                w = merge(tf, os.path.join(ddir, *rel.split("/")))
                if w:
                    written.append(w)
    return written


def pull_all(remote_run, name, hosts=HOSTS, user=USER, dest=None, local_src=None):
    """Once per iteration. Returns {host: [files written] | 'ERROR ...'}; never raises."""
    droot = dest or dest_root(name)
    res = {}
    if local_src:
        try:
            res["local"] = pull_host("local", local_src, droot, local_src=True)
        except Exception as e:
            res["local"] = f"ERROR {e}"
        return res
    try:
        run = _check_remote(remote_run)
    except ValueError as e:
        return {h: f"ERROR {e}" for h in hosts}
    for h in hosts:
        target = h if "@" in h else f"{user}@{h}"
        try:
            res[h] = _pull_named(target, h, run, droot)
        except Exception as e:
            res[h] = f"ERROR {e}"
    return res


def _pull_named(target, label, run, droot):
    # ssh to user@host, store under <label>
    ddir = os.path.join(droot, label)
    os.makedirs(ddir, exist_ok=True)
    have = list_remote(target, run)
    todo = [rel for rel, size in sorted(have.items())
            if not (os.path.exists(os.path.join(ddir, *rel.split("/"))) and os.path.getsize(os.path.join(ddir, *rel.split("/"))) == size)]
    written = []
    if todo:
        with tempfile.TemporaryDirectory(prefix="pull_logs_") as tmp:
            fetch_remote(target, run, todo, tmp)
            for rel in todo:
                tf = os.path.join(tmp, *rel.split("/"))
                if os.path.isfile(tf):
                    w = merge(tf, os.path.join(ddir, *rel.split("/")))
                    if w:
                        written.append(w)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("remote_run", nargs="?", default="", help="run dir on the hosts, under /scratch (e.g. /scratch/user/rl/gpu_w/run_k3)")
    ap.add_argument("--name", help="run name -> C:\\WarRoomBot\\gpu_run_<name>\\remote_logs (default: basename of the run dir minus 'run_')")
    ap.add_argument("--hosts", default=",".join(HOSTS))
    ap.add_argument("--user", default=USER)
    ap.add_argument("--dest", help="override the remote_logs root (tests)")
    ap.add_argument("--local-src", help="test mode: a local directory plays the remote run dir")
    a = ap.parse_args()
    name = a.name or os.path.basename((a.remote_run or a.local_src or "").rstrip("/\\")).removeprefix("run_")
    if not name:
        ap.error("need REMOTE_RUN or --name")
    if not a.local_src and not a.remote_run:
        ap.error("need REMOTE_RUN (or --local-src)")
    res = pull_all(a.remote_run, name, tuple(x for x in a.hosts.split(",") if x), a.user, a.dest, a.local_src)
    bad = 0
    for h, r in res.items():
        if isinstance(r, str):
            bad += 1
            print(f"FAIL {h}: {r}")
        else:
            print(f"PASS {h}: {len(r)} file(s) new/updated")
            for f in r:
                print("   ", f)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
