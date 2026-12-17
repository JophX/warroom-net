"""Guards the host monitor's gate lines (bot/progress.py) against the 4 Nov false alarm.

The real hosta look (4 Nov 14:46): a v7 gate's refusal_count command line is 846 characters and its --out path sits past
column 800. The monitor's remote `ps` cut the line at 800, so --out came back as '/scratc', the batch was named
'scratc', its games were looked up in the wrong folder (0 running) and it raised STALLED while 17 games ran and
24/133 were done. Run: python -m unittest bot.test_progress_stall  (from C:\\Users\\you\\WarRoom)
"""
import re
import time
import unittest
from unittest import mock

from bot import progress

HOST = "user@compute-host.example.org"
OUT = "/scratch/user/gate/v7_s3w_last/easy/res.jsonl"
WORK = "/scratch/user/gate/v7_s3w_last/easy/work"
MAIN = 795014
ARGS = ("/scratch/user/venv/bin/python3 -m bot.refusal_count --model /scratch/user/gate/models/v7_s3w_last.pt "
        "--games 200 --levels easy --opponent FactionAmerica --map 'UserData\Maps\!1v1 cxn 3 oils test\!1v1 cxn 3 oils test.map' "
        "--map-name '!1v1 cxn 3 oils' --minutes 40 --temperature 0.8 --seed-offset 2700 --parallel 16 --only "
        + ",".join(str(i) for i in range(133))
        + " --tag v7_s3w_last_easy_" + "x" * 60            # (the real line's further flags: --out sits past column 800)
        + f" --out {OUT} --work {WORK}")


# 4 Nov 15:30, hosta: the Medium and Hard gates (a long game, up to 2400 s) write their samples rarely, so no samples
# file is fresh and the monitor drew "0 running" while 118 trainers ran. The real command line of the Medium gate:
MED_OUT = "/scratch/user/gate/v7_s3w_last/medium_nocheat_oil/res.jsonl"
MED_WORK = "/scratch/user/gate/v7_s3w_last/medium_nocheat_oil/work"
MED_ARGS = ("/scratch/user/venv/bin/python3 -m bot.refusal_count --model /scratch/user/gate/models/v7_s3w_last.pt "
            "--games 200 --levels medium_nocheat+oil --opponent FactionAmerica --minutes 40 --temperature 0.8 "
            "--seed-offset 2700 --parallel 16 --only " + ",".join(str(i) for i in range(60))
            + f" --out {MED_OUT} --work {MED_WORK}")


def fake_look_output(rnow: int, rows: int, games: int = 17, etimes: int = 385, args: str = ARGS, out: str = OUT,
                     work: str = WORK, fresh_samples: bool = True) -> bytes:
    """What SCRIPT prints on hosta for this gate: the host line, the ps lines (the full args), the --out rows, and
    one samples file per running game (only those written in the last 60 s, as SCRIPT's @@game lines are)."""
    lines = [f"@@host hosta 16 0.50 {rnow} 999999 100000",
             "@@cpu cpu 100 0 50 1000 0 0 0 0 0 0",
             "@@ps",
             f"{MAIN} 1 {etimes} 10 900000 S {args}"]
    lines += [f"{MAIN + 1 + i} {MAIN} {etimes - 5} 5 300000 S WarRoomTrainer_ -game {i}" for i in range(games)]
    lines += ["@@files", f"@@rows {rows} {rnow - 10} {out}"]
    if fresh_samples:
        lines += [f"@@game {work}/g{i:02d}.samples.jsonl {300 + i}.0" for i in range(games)]
    lines += ["@@end", ""]
    return "\n".join(lines).encode()


class StallAlarm(unittest.TestCase):
    def setUp(self):
        progress._BATCH.clear()
        progress.CUR.clear()
        progress.REMOTE.clear()
        self.run_patch = mock.patch.object(progress.subprocess, "run")
        self.run = self.run_patch.start()
        self.addCleanup(self.run_patch.stop)

    def look_at(self, rnow, rows, prev=None):
        self.run.return_value = mock.Mock(stdout=fake_look_output(rnow, rows), stderr=b"", returncode=0)
        snap = progress.look(HOST, prev)
        progress.REMOTE[HOST] = {"snap": snap, "ok": float(rnow), "fail": None}
        return snap

    def test_remote_ps_line_is_not_cut(self):
        # the root: the remote ps line was piped through `cut -c1-800`, so a --out past column 800 came back as '/scratc'
        self.assertGreater(ARGS.index("--out"), 800)
        ps_lines = [ln for ln in progress.SCRIPT.splitlines() if "-o pid=,ppid=,etimes=,times=,rss=,stat=,args=" in ln]
        self.assertEqual(len(ps_lines), 1, "the ps line of SCRIPT is missing")
        self.assertNotIn("|", ps_lines[0], "the ps line must not be piped through cut or filtered")

    def test_name_progress_and_no_false_stall(self):
        t0 = int(time.time())
        snap = self.look_at(t0, rows=24)
        jobs = progress.host_jobs(HOST, t0 + 1.0, set())
        text = " | ".join(str(v) for j in jobs for v in j.values())
        self.assertEqual(progress.short(OUT), "v7_s3w_last/easy")   # the alert's batch name: not 'scratc'
        self.assertIn("24/133 games", text)             # 24 rows of 133
        self.assertIn("17 running", text)
        self.assertEqual(snap["gt"][WORK].__len__(), 17)  # the 17 games running, in the work folder
        # 400 s later, still 24 rows but 17 games running: a gate that runs is not stalled
        self.look_at(t0 + 400, rows=24, prev=snap)
        progress.host_jobs(HOST, t0 + 400.0, set())
        self.assertEqual([k for k in progress.CUR if k.startswith("STALLED")], [])

    def test_long_medium_games_are_running_not_stalled(self):
        # 27 of 60 done, 17 trainers alive, no samples file fresh (the Medium gate's long games): not STALLED
        t0 = int(time.time())
        self.run.return_value = mock.Mock(stdout=fake_look_output(t0, 27, args=MED_ARGS, out=MED_OUT, work=MED_WORK,
                                                                  fresh_samples=False), stderr=b"", returncode=0)
        snap = progress.look(HOST, None)
        progress.REMOTE[HOST] = {"snap": snap, "ok": float(t0), "fail": None}
        jobs = progress.host_jobs(HOST, t0 + 1.0, set())
        self.assertEqual(progress.short(MED_OUT), "v7_s3w_last/medium_nocheat_oil")
        self.assertTrue(any(j.get("run") == 17 for j in jobs), "the 17 trainers of the job must count as running")
        self.run.return_value = mock.Mock(stdout=fake_look_output(t0 + 400, 27, args=MED_ARGS, out=MED_OUT,
                                                                  work=MED_WORK, fresh_samples=False),
                                          stderr=b"", returncode=0)
        snap = progress.look(HOST, snap)
        progress.REMOTE[HOST] = {"snap": snap, "ok": float(t0 + 400), "fail": None}
        progress.host_jobs(HOST, t0 + 400.0, set())
        self.assertEqual([k for k in progress.CUR if k.startswith("STALLED")], [])

    def test_rows_rising_no_stall(self):
        t0 = int(time.time())
        snap = self.look_at(t0, rows=24)
        progress.host_jobs(HOST, t0 + 1.0, set())
        snap = self.look_at(t0 + 400, rows=31, prev=snap)
        progress.host_jobs(HOST, t0 + 400.0, set())
        self.assertEqual([k for k in progress.CUR if k.startswith("STALLED")], [])


if __name__ == "__main__":
    unittest.main()
