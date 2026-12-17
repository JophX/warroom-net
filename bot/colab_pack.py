"""Pack the dataset, the training code and the vocabularies for Colab (28 Oct).

    python -m bot.colab_pack [--to C:\\WarRoomBot\\colab]

Few big files sync to Google Drive far faster than ~9,000 small ones, and Colab copies them to its local disk in
one go: data_NNN.tar (~500 MB each, by game, uncompressed: the .npz inside already are), code.tar, vocab.tar.
A second run only rewrites shards whose games changed (the PC replacing cut games with full-length ones).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import tarfile

SRC = r"C:\WarRoomBot\data\all_maps_v2"
VOCAB = r"C:\WarRoomBot\Trainer\UserData\WarRoom"
CODE = r"C:\Users\you\WarRoom"
SHARD_BYTES = 500 * 1024 * 1024


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", default=r"C:\WarRoomBot\colab")
    a = ap.parse_args(argv)
    os.makedirs(a.to, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "*.npz")))
    # shards by game: both players of a game in one shard; stable boundaries so unchanged shards stay unchanged
    by_game = {}
    for f in files:
        by_game.setdefault(os.path.basename(f).split("_")[0], []).append(f)
    shards, cur, size = [], [], 0
    for g in sorted(by_game):
        cur += by_game[g]
        size += sum(os.path.getsize(f) for f in by_game[g])
        if size >= SHARD_BYTES:
            shards.append(cur)
            cur, size = [], 0
    if cur:
        shards.append(cur)
    manifest_path = os.path.join(a.to, "manifest.json")
    old = json.load(open(manifest_path)) if os.path.isfile(manifest_path) else {}
    new = {}
    for i, group in enumerate(shards):
        name = f"data_{i:03d}.tar"
        sig = hashlib.md5("".join(f"{os.path.basename(f)}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}" for f in group).encode()).hexdigest()
        new[name] = sig
        if old.get(name) == sig and os.path.isfile(os.path.join(a.to, name)):
            continue
        with tarfile.open(os.path.join(a.to, name + ".part"), "w") as t:
            for f in group:
                t.add(f, arcname=os.path.basename(f))
        os.replace(os.path.join(a.to, name + ".part"), os.path.join(a.to, name))
        print(f"{name}: {len(group)} files", flush=True)
    for name in set(old) - set(new):
        p = os.path.join(a.to, name)
        if os.path.isfile(p):
            os.remove(p)
    with tarfile.open(os.path.join(a.to, "code.tar"), "w") as t:
        for rel in ("bot/__init__.py", "bot/obs_spec.py", "bot/imitate.py"):
            t.add(os.path.join(CODE, rel), arcname=rel)
    with tarfile.open(os.path.join(a.to, "vocab.tar"), "w") as t:
        for k in ("templates", "upgrades", "powers", "sciences"):
            t.add(os.path.join(VOCAB, k + ".json"), arcname=f"vocab/{k}.json")
    json.dump(new, open(manifest_path, "w"), indent=1)
    print(f"{len(files)} files in {len(shards)} shards -> {a.to}")


if __name__ == "__main__":
    sys.exit(main())
