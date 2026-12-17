export HOME=/scratch/user WINEPREFIX=/scratch/user/.wine90 DISPLAY=:73 WINEDLLOVERRIDES="ucrtbase=n,b" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WINEDEBUG=-all
S=/scratch/user/statcheck/rs
export WARROOM_TRAINER=$S/lean PYTHONPATH=/scratch/user/angplay2/tree WARROOM_TRAINER_EXE=WarRoomTrainer.exe WARROOM_LEGAL=1 WARROOM_BUTTON_STATE=1 PYTHONUNBUFFERED=1 WARROOM_ROOT=$S
ulimit -n 32768
PY=/scratch/user/venv/bin/python3
