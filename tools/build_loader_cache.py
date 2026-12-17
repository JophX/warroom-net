"""tools/build_loader_cache.py: pre-decode training files into memory-mapped packs (bot/loadcache.py) so the first pass is as fast as the rest.
  python tools/build_loader_cache.py --data DIR --ckpt PARENT.pt --stage 2 [--cache C:\WarRoomBot\loadcache] [--limit N] [--dry-run]
Flags come from the parent checkpoint's cfg (the same set_data_flags a training run uses). About 6 MB a file (586 stage-2 files: ~3.6 GB):
check the free disk first; --dry-run prints the estimate. Every other file of the folder is left alone."""
import argparse
import os
import sys
import shutil
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MB_PER_FILE = 6.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--cache", default=r"C:\WarRoomBot\loadcache")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="refuse to leave less than this free on the cache's drive")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from bot import dataset, imitate as I, loadcache
    files = dataset.stage_files(a.data, (a.stage,), "train")
    files = files[:a.limit] if a.limit else files
    os.makedirs(a.cache, exist_ok=True)
    free = shutil.disk_usage(a.cache).free / 2 ** 30
    need = len(files) * MB_PER_FILE / 1024
    print(f"{len(files)} files, ~{need:.1f} GB of packs; {free:.1f} GB free on {os.path.splitdrive(os.path.abspath(a.cache))[0]}")
    if a.dry_run:
        return 0
    if free - need < a.min_free_gb:
        print(f"REFUSED: would leave {free - need:.1f} GB (< {a.min_free_gb}); use --limit, or a bigger drive")
        return 2
    I.set_data_flags(torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"])
    flags = (I.COLLAPSE_REPEATS, I.PACE_KEPT, I.KEYFRAMES, I.HIST_KEPT, I.REFUSED_UPGRADES, I.PLAN_RULE, I.VIEW_MASK, I.BTN, I.Z_REP, I.GUARD_ARG)
    extra, t0, done, size = I.vocab_sizes(), time.time(), 0, 0
    for f in files:
        key = loadcache.flags_key(flags, extra)
        p, st = loadcache.pack_path(a.cache, key, f), loadcache.source_stamp(f)
        if loadcache.read_pack(p, st) is None:
            size += loadcache.write_pack(p, I._file_parts(f, *flags), st)
        done += 1
        if done % 50 == 0 or done == len(files):
            print(f"  {done}/{len(files)} files, {size / 2 ** 30:.2f} GB written, {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
