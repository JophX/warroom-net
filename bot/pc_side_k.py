"""ONE COMMAND for the PC side of remote mode (run_k3 design, k4 defaults): weights push + per-game puller + GPU learner.
    python bot/pc_side_k.py --run <PC run dir> [--seed-from <checkpoint .pt>] [bot.online train flags...]
The run_k3 'fix 1' settings (kl 0.10, lr 1e-5, kl-in-loss 1, value-only-iters 1, shaping 0, time-discount 1, decision-s 20, legal-menu, plan,
hopeless 2, priv-critic 1, adv-critic l, upgo 0, minutes 40, roll 1, level medium_nocheat+oil,hard_nocheat+oil) are the DEFAULTS of bot.online,
so they are not listed here; any bot.online flag after --run overrides.  Only the infrastructure is listed (model, hosts, map, sizes).
The remote tree /scratch/user/wr_k4 is a PLACEHOLDER: set it with --remote-tree/--remote-run/--remote-play (and the --remote2-*, --roll-hosts
equivalents) to where the tree was really synced.
The run dir's last.pt (with optimizer) is the state; --seed-from copies a checkpoint there when last.pt is not yet there (a NEW run dir).
Runs at BelowNormal priority."""
import os, sys, shutil
import psutil
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the tree root that holds bot/
sys.path.insert(0, R)
os.environ["PYTHONPATH"] = R
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
from bot import winjob
print('job object (kill children on exit):', winjob.kill_children_on_exit(), flush=True)
argv = sys.argv[1:]
if "--seed-from" in argv:
    i = argv.index("--seed-from"); seed = argv[i + 1]; del argv[i:i + 2]
    run = argv[argv.index("--run") + 1]; os.makedirs(run, exist_ok=True)
    if not os.path.exists(os.path.join(run, "last.pt")):
        shutil.copy(seed, os.path.join(run, "last.pt")); print("seeded", run, "from", seed, flush=True)
D = ["train", "--model", r"C:\Users\you\WarRoom\joint_gpu\data\w\pass_18.pt",
     "--remote", "user@compute-host.example.org", "--remote-run", "/scratch/user/wr_k4/run_k4",
     "--remote-play", "/scratch/user/wr_k4/start_roll.sh", "--remote-tree", "/scratch/user/wr_k4",
     "--device", "cuda", "--gpu-learner", "--fast-transport", "--tape-procs", "3", "--gpu-mb", "1",
     "--map", "UserData\Maps\!1v1 cxn 3 oils test\!1v1 cxn 3 oils test.map", "--map-name", "!1v1 cxn 3 oils",
     "--envs", "44", "--iters", "400", "--depth", "1"]
from bot import online


def launch_preflight(argv: list) -> int:
    """Run preflight, PC side (3 Nov): record the md5 of this tree's bot/*.py as <run>/code_ref.json (RollPool ships it to every host's tree, where each start script
    runs preflight before any game), and check the PC's own Trainer (engine e1u, data, base, code) with --pc. Returns 0, or 78 = refuse to launch."""
    import subprocess
    run = argv[argv.index("--run") + 1] if "--run" in argv else os.path.join(R, "run_pc")
    os.makedirs(run, exist_ok=True)
    ref = os.path.join(run, "code_ref.json")
    py, pf = sys.executable, os.path.join(R, "bot", "preflight.py")
    subprocess.run([py, pf, "--write-code-ref", ref], check=True, stdin=subprocess.DEVNULL)
    os.environ["WARROOM_CODE_REF"] = ref
    lean = os.environ.get("WARROOM_PC_TRAINER", r"C:\WarRoomBot\Trainer")
    exe = os.environ.get("WARROOM_PC_EXE", "WarRoomTrainer_e1u.exe")
    base = os.environ.get("WARROOM_PC_BASE", r"C:\Program Files (x86)\Command and Conquer - Generals\Command and Conquer Generals")
    r = subprocess.run([py, pf, "--pc", "--lean", lean, "--exe", exe, "--role", "play", "--base", base, "--code-ref", ref], stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        print(f"PREFLIGHT REFUSED on the PC (rc {r.returncode}): not launching", flush=True)
    return r.returncode


if __name__ == "__main__":
    if not any(x in argv for x in ("-h", "--help")) and not os.environ.get("WARROOM_SKIP_PC_PREFLIGHT"):
        rc = launch_preflight(argv)
        if rc:
            sys.exit(rc)
    sys.exit(online.main(D + argv))
