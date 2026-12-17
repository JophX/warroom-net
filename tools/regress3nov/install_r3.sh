#!/bin/bash
# ON a host (nice 19): build /scratch/user/regress3nov (docs/REGRESSION_3NOV.md): code trees A (tree_A, the pass_18 baseline's code) and
# H (HEAD efe648c, the demo's code; later H2.. with the ablation switches), each with the trace wrapper r3_trace.py beside bot/; a lean copy
# with e1u; models; the runner. Registers prefix .wine_v10 / display :94 / marker regress3nov as live (ghost_sweep). Nothing outside
# regress3nov is changed except that live_prefixes.txt block. usage: install_r3.sh [tree ...]  (default: A H); in/tree_<t>.tgz and
# in/code_ref_<t>.json per tree (tree A's archive has a top folder, the others hold bot/ and warroom/ at the top).
set -e
S=/scratch/user; R=$S/regress3nov; IN=$R/in
mkdir -p $R/trees $R/models; cd $R
TREES=${*:-A H}
for t in $TREES; do
  rm -rf trees/$t; mkdir -p trees/$t
  case $t in
    A) tar xzf $IN/tree_A.tgz -C trees/A --strip-components=1 ;;
    *) tar xzf $IN/tree_$t.tgz -C trees/$t ;;
  esac
  cp -f $IN/r3_trace.py trees/$t/r3_trace.py
done
if [ ! -d lean ]; then cp -a $S/v10games/lean lean; fi
rm -rf lean/UserData/Replays; mkdir -p lean/UserData/Replays
cp -f $IN/pass_18.pt $IN/plans.npz models/
cp -f $IN/runner_r3.py runner.py; cp -f $IN/report_r3.py report.py
cp -f $IN/preflight.py $IN/preflight_manifest.json $IN/code_ref_*.json .
L=$S/live_prefixes.txt
grep -q "regress3nov begin" $L || printf '# regress3nov begin (3 Nov): pass_18 regression ablations; own display :94 and marker REGRESS3NOV, prefix .wine_v10; removed when done\n%s\n:94\ncmd:regress3nov\n# regress3nov end\n' "$S/.wine_v10" >> $L
echo "installed on $(hostname -s): lean $(du -sh lean | cut -f1), trees: $(ls trees | tr '\n' ' ')"
md5sum lean/WarRoomTrainer_e1u.exe models/* trees/*/bot/imitate.py trees/*/bot/refusal_count.py trees/*/r3_trace.py
for t in $TREES; do
  nice -n 19 $S/venv/bin/python preflight.py --role play --lean $R/lean --prefix $S/.wine_v10 --exe WarRoomTrainer_e1u.exe \
    --manifest $R/preflight_manifest.json --code-ref $R/code_ref_$t.json --code-dir $R/trees/$t/bot | tail -3 && echo "PREFLIGHT_DONE $t"
done
