#!/bin/bash
# ON a host: run.sh LISTFILE PAR OUTDIR   (list lines: "kind path"; nice 19; own display :72; resumable)
# (4 Nov) host_gate.sh post sets EDGETR_ENGINE (the tag's own engine folder, mk_engine.sh; default ex3nov/lean), EDGETR_CODE (the
# folder of edge_trace.py: host_gate.sh's own, md5-checked by v7_gate; default edgetr) and EDGETR_DISPLAY (no X server started).
S=/scratch/user; R=$S/ex3nov; E=$S/edgetr; C=${EDGETR_CODE:-$E}; L=$1; P=$2; O=$3
export HOME=$S WINEPREFIX=$S/.wine_ex DISPLAY=${EDGETR_DISPLAY:-:72} WINEDLLOVERRIDES="ucrtbase=n,b" WINEDEBUG=-all
export WARROOM_TRAINER=${EDGETR_ENGINE:-$R/lean} WARROOM_REPLAYS=$R/reps WARROOM_INDEX=$R/index.json WARROOM_EXTRACT_EXE=WarRoomTrainer_e1x.exe PYTHONPATH=$C:$R/code
ulimit -n 32768
if [ -z "$EDGETR_DISPLAY" ] && [ ! -e /tmp/.X11-unix/X72 ]; then mkdir -p $E; setsid nohup nice -n 19 Xvfb :72 -nolisten tcp -maxclients 1024 -screen 0 1024x768x24 > $E/xvfb72.log 2>&1 < /dev/null & echo $! > $E/xvfb72.pid; sleep 3; fi
mkdir -p $O
cd $C
one() { k=$1; f=$2; b=$(basename $f); b=${b%%.*}; [ -s $3/${k}_$b.json ] && return; timeout 3000 nice -n 19 $S/venv/bin/python -I -c "import sys;sys.path[:0]=['$C','$R/code'];import edge_trace;edge_trace.main('$f','$3/${k}_$b.json','$k')" >> $3/log.txt 2>&1; }
export -f one
export S R E C
date +%s > $O/START
xargs -a $L -P $P -L1 bash -c 'one $0 $1 '$O
date +%s > $O/END
echo finished >> $O/log.txt
