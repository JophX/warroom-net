"""Watch one sample replay per no-money map in the OFFLINE War Room Trainer, then answer: is this a valid no-money map?

Launched by C:\\WarRoomBot\\Watch_NoMoney_Maps.bat. Goes through the maps not yet answered, one at a time:
the replay opens in a window (its own controls pause and fast-forward); close the window, type y / n / s(kip) / q(uit).
Answers go to C:\\WarRoomBot\\data\\map_review.json. Never starts while GeneralsOnline is open.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder  # noqa: E402
from warroom import trainer  # noqa: E402

SAMPLES = r"C:\WarRoomBot\replays_online_lowecon\_review\samples.json"
REVIEW = r"C:\WarRoomBot\data\map_review.json"


def save(done: dict):
    tmp = REVIEW + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(done, f, indent=1)
    os.replace(tmp, REVIEW)


def has_map(rep_file: str) -> bool:
    """True when this replay's map is in the trainer's Maps or your game's Maps folder (what _stage_replay needs)."""
    from warroom.replay import read_replay
    from warroom import paths
    mp = (read_replay(rep_file).map_path or "").replace("/", "\\")
    if not mp.lower().startswith("userdata\\maps\\"):
        return True                      # official map, ships with the game
    folder = mp.split("\\")[2].lower()
    for root in (trainer._dir("Maps"), os.path.join(paths.zh_user_dir(), "Maps")):
        if os.path.isdir(root) and folder in {n.lower() for n in os.listdir(root)}:
            return True
    return False


def main():
    if ladder.user_playing():
        input("GeneralsOnline is open. Close it first, then run this again. (Enter to exit)")
        return 1
    samples = json.load(open(SAMPLES, encoding="utf-8"))
    try:
        done = json.load(open(REVIEW, encoding="utf-8"))
    except (OSError, ValueError):
        done = {}
    todo = [(mid, s) for mid, s in samples.items() if s.get("status") == "ok" and s["name"] not in done]
    have = [t for t in todo if has_map(t[1]["file"])]
    gone = len(todo) - len(have)
    todo = have
    print(f"{len(todo)} maps to check ({len(done)} already answered"
          + (f"; {gone} left out: their map file exists nowhere online" if gone else "") + ").\n")
    for i, (mid, s) in enumerate(todo, 1):
        name = s["name"]
        print(f"[{i}/{len(todo)}] {name}   ({s.get('length_s', 0) // 60} min, {' vs '.join(s.get('seats', []))})")
        try:
            _, _ = trainer._stage_replay(s["file"], "review.rep")
        except FileNotFoundError:
            print("   map file not on this PC: skipped (get it through GeneralsOnline if you want it in)\n")
            continue
        w, h = trainer._screen_size()
        subprocess.run([trainer.exe(), "-nologo", "-win", "-xres", str(w), "-yres", str(h),
                        "-replay", "warroom\\review.rep"], cwd=trainer.root())
        ans = input("   valid no-money map?  y / n / s=skip / q=quit : ").strip().lower()
        if ans.startswith("q"):
            break
        if ans.startswith("s") or not ans:
            print()
            continue
        done[name] = {"valid": ans.startswith("y"), "strata_id": mid, "note": input("   note (Enter for none): ").strip()}
        save(done)
        print()
    input("Done. Answers saved. (Enter to close)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
