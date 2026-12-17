"""regress3nov host side (3 Nov 2026): take the last N pending jobs (in queue, not done, not running) out of this host's queue, so another
host can play them. The queue is rewritten beside and renamed (the runner re-reads it every tick; running games are not in it).
The jobs taken are printed as JSON lines to OUT, for the PC to queue elsewhere (coord_r3.py). Games replay identically on every host.
usage: python move_pending.py N OUT.jsonl"""
import glob
import json
import os
import sys

ROOT = "/scratch/user/regress3nov"


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    q = [json.loads(ln) for ln in open(f"{ROOT}/queue.jsonl") if ln.strip()]
    done = set()
    for p in glob.glob(f"{ROOT}/*/results.jsonl"):
        item = os.path.basename(os.path.dirname(p))
        done |= {(item, json.loads(ln)["game"]) for ln in open(p) if ln.strip()}
    st = json.load(open(f"{ROOT}/status.json"))
    running = {(r[0], r[1]) for r in st.get("running", [])}
    pend = [j for j in q if (j["item"], j["g"]) not in done and (j["item"], j["g"]) not in running]
    take = pend[-n:] if n > 0 else []
    keys = {(j["item"], j["g"]) for j in take}
    keep = [j for j in q if (j["item"], j["g"]) not in keys]
    with open(f"{ROOT}/queue.jsonl.new", "w") as f:
        for j in keep:
            f.write(json.dumps(j) + "\n")
    os.replace(f"{ROOT}/queue.jsonl.new", f"{ROOT}/queue.jsonl")
    with open(out, "w") as f:
        for j in take:
            f.write(json.dumps(j) + "\n")
    print(f"pending {len(pend)} taken {len(take)} queue {len(q)} -> {len(keep)}")


if __name__ == "__main__":
    main()
