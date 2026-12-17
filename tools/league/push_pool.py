"""Push the league pool (bot/league.py) to the hosts' run root ONCE: <run root>/league/<member>.pt (fp16, ~18 MB each) and LEAGUE_POOL.json.

    python tools/league/push_pool.py --pool C:\WarRoomBot\rl\league_pool [--name rlnp0] [--hosts hostc,hostd,hosta,hostb] [--dry-run]

The pool folder holds LEAGUE_POOL.json and league/*.pt (tools/league/make_member.py). The PC is on a capped home line: this REFUSES
(exit 3, no host traffic) unless netutil.mode() == "home". A file whose md5 is already on the host is not sent again, so a second run (or
adding one member later) sends only what is new; LEAGUE_POOL.json is a few hundred bytes. /scratch only, ssh -x -o BatchMode=yes, nice 19,
subprocesses without a console window (autopilot/nowin via netutil). Prints the bytes sent.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, r"C:\WarRoomBot\rl\autopilot")
import netutil  # noqa: E402  (imports nowin: CREATE_NO_WINDOW for every subprocess)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bot import league as LG  # noqa: E402

USER, DOM, HOME = "user", ".example.org", "/scratch/user/rl"
SSH = ["ssh", "-x", "-o", "BatchMode=yes"]


def ssh(h, cmd, timeout=600):
    r = subprocess.run(SSH + [f"{USER}@{h}{DOM}", cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"ssh {h} {cmd[:80]}: {r.stderr[-300:]}")
    return r.stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--name", default="rlnp0", help="the run's folder name under /scratch/user/rl")
    ap.add_argument("--hosts", default="hostc,hostd,hosta,hostb")
    ap.add_argument("--dry-run", action="store_true", help="say what would be sent; no host traffic")
    a = ap.parse_args(argv)
    members = json.load(open(os.path.join(a.pool, LG.POOL), encoding="utf-8"))["members"]
    files = [(m["path"], os.path.join(a.pool, m["path"]), m["md5"]) for m in members if not LG.is_scripted(m)]   # a scripted member has no file
    for rel, p, md5 in files:
        if LG.member_md5(p) != md5:
            print(f"{p}: md5 differs from {LG.POOL}")
            return 2
    mode = netutil.mode()
    if mode != "home":
        print(f"network mode is {mode!r}, not 'home': nothing pushed (no host traffic)")
        return 3
    if a.dry_run:
        print("dry run:", [(rel, os.path.getsize(p)) for rel, p, _ in files], "to", a.hosts)
        return 0
    sent = 0
    for h in a.hosts.split(","):
        dst = f"{HOME}/{a.name}"
        ssh(h, f"mkdir -p {dst}/league")
        have = dict(reversed(ln.split()) for ln in ssh(h, f"cd {dst} && md5sum league/*.pt 2>/dev/null; true").splitlines() if len(ln.split()) == 2)
        for rel, p, md5 in files:
            if have.get(rel) == md5:
                print(f"{h}: {rel} already there")
                continue
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", p, f"{USER}@{h}{DOM}:{dst}/{rel}.part"], stdin=subprocess.DEVNULL, check=True)
            ssh(h, f"cd {dst} && mv {rel}.part {rel}")
            sent += os.path.getsize(p)
            print(f"{h}: {rel} sent ({os.path.getsize(p)} bytes)")
        # verify, then the pool file last: an actor never sees a member whose file is missing
        got = dict(reversed(ln.split()) for ln in ssh(h, f"cd {dst} && md5sum league/*.pt").splitlines())
        bad = [rel for rel, _, md5 in files if got.get(rel) != md5]
        if bad:
            raise RuntimeError(f"{h}: md5 mismatch after the push: {bad}")
        pj = os.path.join(a.pool, LG.POOL)
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", pj, f"{USER}@{h}{DOM}:{dst}/{LG.POOL}.part"], stdin=subprocess.DEVNULL, check=True)
        ssh(h, f"mv {dst}/{LG.POOL}.part {dst}/{LG.POOL}")
        sent += os.path.getsize(pj)
    print(f"sent {sent} bytes ({sent / 2**20:.1f} MB) to {a.hosts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
