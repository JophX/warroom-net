#!/bin/bash
# mk_engine.sh SRC DST [EXE]   (ON a host) a headless engine folder DST for re-simulating replays, built from the play engine SRC
# (/scratch/user/angplay/lean): its exe WarRoomTrainer_e1x.exe copied as EXE (default the same name) and compared byte for byte,
# its game files (SRC's links, resolved on this host: hostb's point elsewhere than hostc's), its configuration (UserData without
# replays, crash dumps, take-over drills or logs) and its own empty UserData/Replays/warroom, so the replays copied there meet no
# other run's (bot.extract and edge_trace write x_<game>.rep / et_<game>.rep there).
# (4 Nov) Before this, the gate's post step read engine folders made by hand on hostc and hostd only
# (statcheck/rs/lean, ex3nov/lean): hosta's and hostb's games were never re-simulated and the gate scored the rest without a word.
# Prints DST and exits 0, or says what is missing and exits 1. Idempotent: DST/.complete marks a finished folder.
SRC=$1; DST=$2; X=WarRoomTrainer_e1x.exe; EXE=${3:-$X}
[ -n "$SRC" ] && [ -n "$DST" ] || { echo "usage: mk_engine.sh SRC DST [EXE]" >&2; exit 1; }
[ -f "$DST/.complete" ] && { echo "$DST"; exit 0; }
[ -f "$SRC/$X" ] || { echo "mk_engine: no $SRC/$X on $(hostname)" >&2; exit 1; }
[ -d "$SRC/UserData" ] || { echo "mk_engine: no $SRC/UserData on $(hostname)" >&2; exit 1; }
rm -rf "$DST"; mkdir -p "$DST/UserData" || exit 1
n=0
for f in "$SRC"/*; do
  [ -L "$f" ] || continue
  t=$(readlink -f "$f")
  [ -e "$t" ] || { echo "mk_engine: $f points to $t, missing on $(hostname)" >&2; exit 1; }
  ln -s "$t" "$DST/$(basename "$f")"; n=$((n+1))
done
[ $n -gt 0 ] || { echo "mk_engine: no game files linked in $SRC" >&2; exit 1; }
cp "$SRC/$X" "$DST/$EXE" && cmp -s "$SRC/$X" "$DST/$EXE" || { echo "mk_engine: copy of $SRC/$X differs" >&2; exit 1; }
for e in "$SRC"/UserData/*; do
  b=$(basename "$e")
  case $b in
    Replays|CrashDumps) mkdir -p "$DST/UserData/$b" ;;
    Maps) ln -s "$(readlink -f "$e")" "$DST/UserData/Maps" ;;
    ReleaseCrashInfo*) ;;
    *) cp -a "$e" "$DST/UserData/" ;;
  esac
done
rm -rf "$DST/UserData/WarRoom/drills"; rm -f "$DST"/UserData/WarRoom/*.log
mkdir -p "$DST/UserData/Replays/warroom"
[ -e "$DST/UserData/Maps" ] || { echo "mk_engine: no UserData/Maps in $SRC" >&2; exit 1; }
touch "$DST/.complete"
echo "$DST"
