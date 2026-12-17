"""A player's style, learned from a few of their games (30 Oct): "play like this player", no named players.

    python -m bot.style build [--data DIR]      # every game's order log -> DIR_style.npz (once per data folder)

Nothing here decides what a style is. A game is given to the model as its raw order log: the player's first TOKENS
decisions (as training keeps them), each as (order type, the unit/building/upgrade it named, when: 10 s buckets).
A learned encoder (imitate.StyleEncoder) reads the logs of a few of the player's games and makes one vector of them;
in training each game is shown with the logs of OTHER games of the same player, never its own, so the only thing
the encoder can learn is what carries over between one player's games. Players held out of training entirely
(held_out_player) test it on people it has never seen.
"""
import argparse
import glob
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TOKENS = 256                # decisions per game log
TIME_BUCKETS = 64           # 10 s each: the first ~10.5 minutes, later ones in the last bucket
K_MAX = 8                   # games per player style


_HELD: set | None = None      # (3 Nov) the players of a dataset's DATA_MANIFEST.json split (bot/dataset.py), when one is loaded


def set_held_out_players(ids) -> None:
    global _HELD
    _HELD = {str(i) for i in ids}


def held_out_player(pid) -> bool:
    """Players never trained on: the manifest's split when one is loaded, else a fixed 5% of players (by index id)."""
    if _HELD is not None:
        return pid is not None and str(pid) in _HELD
    return pid is not None and zlib.crc32(str(pid).encode()) % 20 == 0


def game_tokens(f: str) -> np.ndarray:
    """One extracted game (npz) -> (TOKENS, 3) int16: type+1, thing+1 (0 none; upgrades after templates), time bucket;
    rows past the log's end are 0."""
    from bot.imitate import OT, keep_rows, vocab_sizes
    nt, nu = vocab_sizes()
    d = np.load(f)
    typ = d["type"].astype(np.int64)
    tmpl = d["tmpl"].astype(np.int64)
    keep, _ = keep_rows(d, typ)
    i = np.nonzero(keep)[0][:TOKENS]
    thing = np.where(tmpl[i] < 0, -1, np.where(typ[i] == OT["queue_upgrade"], nt + tmpl[i], tmpl[i]))
    thing = np.where(thing >= nt + nu, -1, thing)
    fr = d["frame"].astype(np.int64)[i]
    out = np.zeros((TOKENS, 3), np.int16)
    out[:len(i), 0] = typ[i] + 1
    out[:len(i), 1] = thing + 1
    out[:len(i), 2] = np.minimum((fr - (fr[0] if len(fr) else 0)) // 600, TIME_BUCKETS - 1)
    return out


def cache_path(folder: str) -> str:
    return folder.rstrip("\\/") + "_style.npz"


class StyleBook:
    """Every game's order log of a data folder, by player: the source of the style inputs."""

    def __init__(self, folder: str, exclude_held_out: bool = True):
        from bot.imitate import game_index
        z = np.load(cache_path(folder))
        self.names = z["names"].tolist()
        self.tokens = z["tokens"]
        self.row = {n: i for i, n in enumerate(self.names)}
        gi = game_index()
        self.player_of, self.games_of = {}, {}
        for n in self.names:
            gid, slot = n[:-4].split("_")
            me = next((q for q in gi.get(gid, {}).get("players", []) if str(q.get("slot")) == slot), {})
            pid = me.get("id")
            if pid is None or (exclude_held_out and held_out_player(pid)):
                continue
            self.player_of[n] = pid
            self.games_of.setdefault(pid, []).append(n)

    def sample(self, name: str, rng, k_max: int = K_MAX) -> tuple[np.ndarray, int]:
        """The logs of up to k (1..k_max, drawn) OTHER games of this game's player: (k_max, TOKENS, 3), count."""
        out = np.zeros((k_max, TOKENS, 3), np.int16)
        others = [g for g in self.games_of.get(self.player_of.get(name), []) if g != name]
        if not others:
            return out, 0
        k = int(rng.integers(1, k_max + 1))
        pick = rng.choice(len(others), min(k, len(others)), replace=False)
        for j, p in enumerate(pick):
            out[j] = self.tokens[self.row[others[p]]]
        return out, len(pick)


def logs_of(files: list, k_max: int = K_MAX) -> tuple[np.ndarray, int]:
    """A few given games (npz files) -> the style input (k_max, TOKENS, 3), count: "play like the player of these"."""
    out = np.zeros((k_max, TOKENS, 3), np.int16)
    for j, f in enumerate(files[:k_max]):
        out[j] = game_tokens(f)
    return out, min(len(files), k_max)


def _one(f):
    try:
        return os.path.basename(f), game_tokens(f)
    except Exception as e:      # a damaged file: no log, skipped
        print("skip", f, e, flush=True)
        return os.path.basename(f), None


def build(folder: str, procs: int = 3):
    from concurrent.futures import ProcessPoolExecutor
    from bot import jobs
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    out = {}
    if os.path.isfile(cache_path(folder)):
        z = np.load(cache_path(folder))
        out = dict(zip(z["names"].tolist(), z["tokens"]))
    todo = [f for f in files if os.path.basename(f) not in out]
    print(f"{len(files)} games, {len(out)} already read, {len(todo)} to read", flush=True)
    with ProcessPoolExecutor(procs) as ex:
        for i, (n, v) in enumerate(ex.map(_one, todo, chunksize=8)):
            if v is not None:
                out[n] = v
            if i % 200 == 0:
                jobs.update("style_cache", "Order logs of every game", i, len(todo), "games")
    jobs.finish("style_cache")
    names = sorted(out)
    np.savez(cache_path(folder), names=np.array(names), tokens=np.stack([out[n] for n in names]).astype(np.int16))
    print(f"wrote {cache_path(folder)}: {len(names)} games", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--data", default=r"C:\WarRoomBot\data\x_v5")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("WARROOM_LOAD_PROCS", "3")))
    a = ap.parse_args(argv)
    build(a.data, a.procs)


if __name__ == "__main__":
    sys.exit(main())
