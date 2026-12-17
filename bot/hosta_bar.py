"""A progress bar (bot/jobs.py) for a job running on hosta (29 Oct): one ssh call every 20 s, no console window.

    pythonw -m bot.hosta_bar NAME "LABEL" TOTAL "REMOTE COUNT COMMAND" "REMOTE DONE COMMAND"

The count command prints how many units are done; the done command prints a number > 0 once the job has ended.
The label ends with the time hosta was last asked ("checked 22:41:05"), so a poller that stopped shows at once
(29 Oct: a bar sat still 5 minutes and nothing said so).
"""
import subprocess
import sys
import time

from bot import jobs

NO_WINDOW = 0x08000000


def main(argv=None):
    name, label, total, count_cmd, done_cmd = (argv or sys.argv[1:])[:5]
    total = int(total)
    last = 0
    cmd = f"({count_cmd}) 2>/dev/null || echo 0; ({done_cmd}) 2>/dev/null || echo 0"
    while True:
        try:
            out = subprocess.run(["ssh", "-x", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5", "compute-host.example.org", cmd],
                                 capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW).stdout.split()
            done, ended = int(out[0]), int(out[1]) > 0
            last = done
            jobs.update(name, f"{label}  (checked {time.strftime('%H:%M:%S')})", done, total, "games")
            if ended:
                jobs.finish(name)
                return
        except Exception as e:
            jobs.update(name, f"{label}  (hosta not answering: {type(e).__name__} at {time.strftime('%H:%M:%S')})", last, total, "games")
        time.sleep(20)


if __name__ == "__main__":
    main()
