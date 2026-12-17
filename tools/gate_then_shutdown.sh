#!/bin/bash
# waits for both hostb gates (plan_a it100, run_k it100), saves results, appends to the decision log, then shuts the PC down
export MSYS_NO_PATHCONV=1
OUT=/c/Users/you/WarRoom/docs/gate_it100_results.txt
S="ssh -x -o ConnectTimeout=20 user@build-host.example.org"
for i in $(seq 1 30); do
  n=$(timeout 40 $S 'cat /scratch/user/gates_s/plan_a_it100.out /scratch/user/gates_s/runk_it100.out 2>/dev/null | grep -c "win%"' < /dev/null)
  [ "$n" = "4" ] && break
  sleep 600
done
{ date; echo "== plan_a it100 (control)"; timeout 40 $S 'cat /scratch/user/gates_s/plan_a_it100.out' < /dev/null
  echo "== gpu_run_k it100 (fix 1)"; timeout 40 $S 'cat /scratch/user/gates_s/runk_it100.out' < /dev/null; } > $OUT 2>&1
printf '\r\n## 1 Nov: gates it100 (200 games, seeds 500-699, v Medium) finished; results in docs/gate_it100_results.txt. PC shut down automatically afterwards (user away). gpu_run_k not auto-restarted: restart with pc_side_k.py (resumes from last.pt) only if wanted; plan_a (hosta) keeps running.\r\n' >> /c/Users/you/WarRoom/docs/the fix list.md
/c/Windows/System32/shutdown.exe /s /t 120 /c "War Room: gates done, shutting down as requested"
