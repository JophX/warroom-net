#!/usr/bin/env python3
"""Run preflight (3 Nov 2026): a game/rollout/gate may only start when engine exe, game data and bot code equal the PC's canonical set.

Why: run_k3 and the run before were invalidated: base .big archives missing (it127-129), wrong game data on hostc/hostd (it123-137), engine exe
changed e1c -> e1i mid-run. Ported from joint_gpu/remote10/preflight.py; changes: ONE allowed play engine (e1u), case-insensitive file keys
(BINKW32.DLL vs binkw32.dll clash), bot/*.py tree md5 against the PC's tree, one PASS/FAIL line per check.

Checks (each prints one line "PASS|FAIL <name>: detail"; exit 78 if any FAIL, else 0):
  engine      exe (--exe NAME in --lean, or --exe-path): name and md5 of an allowed play engine (e1u, or e1x = e1u + live button state for cfg-btn models). --role extract allows ONLY e1v (extraction-only).
              Any other exe (e1o, e1v on a play/rollout/gate host, ...) FAILS, whatever its file name.
  data        every manifest file of lean root, lean/Data, lean/UserData/GeneralsOnlineGameData (+UserData/Options.ini) present (no dangling symlink),
              size+md5 equal; keys are case-insensitive; an extra .big/.ini/.dll/... file is a FAIL (possible override)
  vocab       lean/UserData/WarRoom/{templates,powers,sciences,upgrades}.json when present: md5 equal
  base        GeneralsBase/*.big (the base game archives): set + md5 equal; dir = --base, else the manifest InstallPath
  prefix      Wine prefix user.reg InstallPath equals the manifest value (only when --prefix / $WINEPREFIX is given)
  code        md5 of every .py the bot code can import from its tree (bot/ = --code-dir, plus every local package it imports, transitively: warroom/, ...),
              CRLF-normalised, equals the PC's tree in --code-ref (made on the PC by --write-code-ref)
Usage:  preflight.py --lean DIR --exe NAME [--role play|extract] [--base DIR] [--prefix DIR]... --code-ref FILE [--code-dir DIR] [--manifest FILE] [--full]
        preflight.py --write-manifest OUT.json --lean DIR --base DIR [--seed OLD.json]   (PC only; --seed supplies host-side files the PC lacks, e.g. system DLLs)
        preflight.py --write-code-ref OUT.json [--code-dir DIR]                          (PC only; run at launch, ship the file to the hosts)
        Add --pc when running on the PC itself (skips the entries marked "host_only" in the manifest).
md5 results are cached in ~/.preflight_cache.json by (realpath, size, mtime_ns); --full ignores the cache.
"""
import argparse, hashlib, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MANIFEST = os.path.join(HERE, "preflight_manifest.json")
CACHE = os.path.join(os.path.expanduser("~"), ".preflight_cache.json")
DATA_EXT = (".big", ".ini", ".dll", ".scb", ".str", ".csf", ".xml", ".wnd", ".txt", ".dat", ".tga", ".ani", ".w3d", ".json")
SKIP_DIRS = {"replays", "crashdumps", "maps", "mappreviews", "generalsonlinedata", "generalsonlinecrashdata", "warroom", "screenshots", "eval"}
# files the game itself (re)writes while running; not data
RUNTIME_FILES = {"debuglogfile.txt", "debuglogfileprev.txt", "debuglogfile_instance02.txt", "debuglogfileprev_instance02.txt",
                 "perf.txt", "ping.txt", "qmperf.txt", "statechanged.txt"}
VOCAB = ("templates.json", "powers.json", "sciences.json", "upgrades.json")
REG_SECTION = "Software\\\\Electronic Arts\\\\EA Games\\\\Generals"
ALLOWED_ENGINE = "WarRoomTrainer_e1u.exe"
ALLOWED_MD5 = "7890b236a5a10e8e73bcd1c91cd80eab"
# (3 Nov) e1x = e1u + the live button-state line (WARROOM_BUTTON_STATE=1, bot/bridge.py buttons_line): the play engine of a cfg-btn model (v6).
# A play exe must be one of these, by name AND md5 (the name says which build it is; the md5 that it is that build).
BTN_ENGINE = "WarRoomTrainer_e1x.exe"
BTN_MD5 = "13eb14463851743286f210cf9246b355"
# (5 Nov, OPEN_WORK #17) e1x2 = e1x + the clean mid-game quit (bridge request_quit; the game ends through the engine's own quit and writes its
# .rep + sidecar). Same button-state play engine; listed by name AND md5 like the others. A later build (hard_aggro) is added to
# BTN_ENGINES the same way once its md5 is final. The default stays e1x until WARROOM_PLAY_EXE is set (tools/gate/*.sh) on all hosts.
BTN2_ENGINE = "WarRoomTrainer_e1x2.exe"
BTN2_MD5 = "d626f172e93e76301296270b5a9829ea"
# aggro6 = e1x2 + the hard_aggro level and the oil-grab fix (v7-hard-aggro b9fc7c1; clean-quit marker verified in the file); only jobs that name it use it
AGGRO_ENGINE = "WarRoomTrainer_aggro6.exe"
AGGRO_MD5 = "2f6d6908fde402d45255bf60aa9dc909"
# aggro7 (6 Nov) = aggro6 + graded cheat rungs: ais[].cheat_pct scales the scripted money handouts (hard_cheat25+oil = 25%), sidecar cheat_scale_slots; identical to aggro6 when cheat_pct is absent
AGGRO7_ENGINE = "WarRoomTrainer_aggro7.exe"
AGGRO7_MD5 = "0fe65f714850812fa85786a86b377483"
AGGRO8_ENGINE = "WarRoomTrainer_aggro8.exe"      # aggro7 + the money_cheat log gains "landed" (the bank change doGiveMoney made); logging only
AGGRO8_MD5 = "d52e6f91b7db78a2f356c12f57b21cd4"
BTN_ENGINES = {BTN_ENGINE: BTN_MD5, BTN2_ENGINE: BTN2_MD5, AGGRO_ENGINE: AGGRO_MD5, AGGRO7_ENGINE: AGGRO7_MD5, AGGRO8_ENGINE: AGGRO8_MD5}      # play engines that expose the button state (cfg btn models need one)
PLAY_ENGINES = {ALLOWED_ENGINE: ALLOWED_MD5, **BTN_ENGINES}
EXTRACT_ENGINE = "WarRoomTrainer_e1v.exe"
EXTRACT_MD5 = "d2ae3d14f109e4c8a844d0696fe817b6"


class Hasher:
    def __init__(self, full):
        self.full, self.dirty = full, False
        try:
            self.cache = json.load(open(CACHE))
        except Exception:
            self.cache = {}

    def md5(self, path):
        rp = os.path.realpath(path)
        st = os.stat(rp)
        key = [st.st_size, st.st_mtime_ns]
        c = self.cache.get(rp)
        if c and not self.full and c[:2] == key:
            return c[2]
        h = hashlib.md5()
        with open(rp, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        self.cache[rp] = key + [h.hexdigest()]
        self.dirty = True
        return h.hexdigest()

    def save(self):
        if not self.dirty:
            return
        try:
            tmp = CACHE + ".%d" % os.getpid()
            json.dump(self.cache, open(tmp, "w"))
            os.replace(tmp, CACHE)
        except Exception:
            pass


def file_info(h, p):
    return [os.path.getsize(p), h.md5(p)]


def scan_lean(lean):
    """lowercase rel path -> abs path of the data files that count. A dangling symlink is returned too (os.path.exists False)."""
    out = {}
    for name in sorted(os.listdir(lean)):
        p = os.path.join(lean, name)
        if os.path.isdir(p) or name.lower().endswith(".exe") or name.lower() in RUNTIME_FILES:
            continue
        out[name.lower()] = p
    for sub in ("Data", os.path.join("UserData", "GeneralsOnlineGameData")):
        root = os.path.join(lean, sub)
        if not os.path.isdir(root):
            continue
        for d, dirs, files in os.walk(root, followlinks=True):
            dirs[:] = [x for x in dirs if x.lower() not in SKIP_DIRS]
            for fn in sorted(files):
                p = os.path.join(d, fn)
                out[os.path.relpath(p, lean).replace(os.sep, "/").lower()] = p
    opt = os.path.join(lean, "UserData", "Options.ini")
    if os.path.lexists(opt):
        out["userdata/options.ini"] = opt
    return out


def base_dir_of(install_path):
    s = install_path.replace("\\\\", "/").replace("\\", "/")
    if s[1:2] == ":":
        s = s[2:]
    return s.rstrip("/")


def registry_install_path(prefix):
    reg = os.path.join(prefix, "user.reg")
    if not os.path.isfile(reg):
        return None
    cur = None
    with open(reg, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("["):
                m = re.match(r"\[([^\]]*)\]", line)
                cur = m.group(1) if m else None
            elif cur == REG_SECTION and line.startswith('"InstallPath"='):
                return line.split("=", 1)[1].strip().strip('"')
    return None


def md5_text_file(path):
    """md5 of a source file with CRLF -> LF so the Windows PC and Linux hosts agree."""
    return hashlib.md5(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def _local_imports(path, root):
    """Top-level names a source file imports that are packages or modules of this tree (root/<name>/ or root/<name>.py)."""
    import ast
    try:
        tree = ast.parse(open(path, "rb").read())
    except (SyntaxError, ValueError):
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(al.name.split(".")[0] for al in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return {n for n in names if os.path.isdir(os.path.join(root, n)) or os.path.isfile(os.path.join(root, n + ".py"))}


def code_tree(code_dir):
    """(3 Nov, run v6demo: warroom/ was missing on every host and only bot/*.py was checked) the md5 of every .py file the bot code can import from its
    tree: bot/ (code_dir) and, transitively, every local package or module a file imports (warroom/, ...), recursively. Keys are paths relative to the
    tree root ("bot/online.py", "warroom/live/x.py"). A package the PC's code imports but a host lacks is then a "missing" FAIL on that host."""
    root = os.path.dirname(os.path.abspath(code_dir))
    out, todo, done = {}, [os.path.basename(os.path.abspath(code_dir))], set()
    while todo:
        name = todo.pop()
        if name in done:
            continue
        done.add(name)
        base = os.path.join(root, name)
        files = []
        if os.path.isdir(base):
            for d, subs, fs in os.walk(base):
                subs[:] = sorted(s for s in subs if s != "__pycache__")
                files += [os.path.join(d, f) for f in sorted(fs) if f.endswith(".py")]
        elif os.path.isfile(base + ".py"):
            files = [base + ".py"]
        for p in files:
            out[os.path.relpath(p, root).replace(os.sep, "/")] = md5_text_file(p)
            todo += sorted(_local_imports(p, root) - done)
    return dict(sorted(out.items()))


def tree_md5(t):
    return hashlib.md5(json.dumps(t, sort_keys=True).encode()).hexdigest()


def write_code_ref(code_dir, out):
    t = code_tree(code_dir)
    json.dump({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "files": t, "tree": tree_md5(t)}, open(out, "w"), indent=1, sort_keys=True)
    print(f"code ref {out}: {len(t)} .py files ({', '.join(sorted({k.split('/')[0] for k in t}))}), tree md5 {tree_md5(t)}")


def write_manifest(lean, base, out, seed):
    h = Hasher(True)
    files = {rel: file_info(h, p) for rel, p in scan_lean(lean).items() if os.path.exists(p)}
    host_only = []
    if seed:   # files in the hosts' lean dirs that the PC lacks (Windows supplies them system-wide), and the hosts' Options.ini
        old = {k.lower(): v for k, v in json.load(open(seed))["files"].items()}
        for k, v in old.items():
            if k not in files:
                files[k] = v
                host_only.append(k)
            elif k == "userdata/options.ini" and files[k] != v:
                files[k] = v
                host_only.append(k)
    base_files = {n: file_info(h, os.path.join(base, n)) for n in sorted(os.listdir(base)) if n.lower().endswith(".big")}
    if seed:   # the hosts' GeneralsBase holds only the archives the seed lists; take those, with the PC's md5 (they must agree)
        want = {k.lower(): v for k, v in json.load(open(seed))["base"].items()}
        base_files = {n: v for n, v in base_files.items() if n.lower() in want}
        assert {n.lower() for n in base_files} == set(want), "PC base dir lacks archives the seed lists"
        for n, v in base_files.items():
            assert v == want[n.lower()], f"base archive {n} differs between PC and seed: {v} != {want[n.lower()]}"
    wr = os.path.join(lean, "UserData", "WarRoom")
    ea, ev, eb = os.path.join(lean, ALLOWED_ENGINE), os.path.join(lean, EXTRACT_ENGINE), os.path.join(lean, BTN_ENGINE)
    m = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "source": f"{lean} + {base} (seed {seed})",
         "files": files, "host_only": sorted(host_only),
         "engine": {"allowed": {"name": ALLOWED_ENGINE, "size": os.path.getsize(ea), "md5": h.md5(ea)},
                    "allowed_btn": {"name": BTN_ENGINE, "size": os.path.getsize(eb), "md5": h.md5(eb)},
                    "extraction_only": {"name": EXTRACT_ENGINE, "size": os.path.getsize(ev), "md5": h.md5(ev)}},
         "base": {k: v for k, v in base_files.items()},
         "vocab": {v: h.md5(os.path.join(wr, v)) for v in VOCAB},
         "install_path": "Z:\\\\scratch\\\\user\\\\GeneralsBase\\\\",
         "templates_rows": len(json.load(open(os.path.join(wr, "templates.json"), encoding="utf-8")))}
    assert m["engine"]["allowed"]["md5"] == ALLOWED_MD5 and m["engine"]["allowed_btn"]["md5"] == BTN_MD5 and m["engine"]["extraction_only"]["md5"] == EXTRACT_MD5, "engine md5 constants do not match the PC files"
    json.dump(m, open(out, "w"), indent=1, sort_keys=True)
    print(f"manifest {out}: {len(files)} files ({len(host_only)} host-only), {len(base_files)} base archives, engine {ALLOWED_ENGINE} {ALLOWED_MD5}, templates_rows {m['templates_rows']}")


def check_engine(h, exe_path, role):
    if role == "extract":
        allowed = {EXTRACT_ENGINE: EXTRACT_MD5}
    else:
        allowed = PLAY_ENGINES
    names = " or ".join(allowed)
    if not exe_path:
        return False, f"no --exe given; role {role} requires {names}"
    if not os.path.isfile(exe_path):
        return False, f"{exe_path} does not exist"
    got = h.md5(exe_path)
    name = os.path.basename(exe_path)
    want_md5 = {k.lower(): v for k, v in allowed.items()}.get(name.lower())
    if got != want_md5:
        what = {ALLOWED_MD5: "e1u", BTN_MD5: "e1x", BTN2_MD5: "e1x2 (clean quit)", AGGRO_MD5: "aggro6", EXTRACT_MD5: "e1v (extraction-only)"}.get(got, "an unlisted exe")
        return False, f"{exe_path} md5 {got} is {what}; role {role} requires {names} with its own md5 ({allowed})"
    return True, f"{name} md5 {got} == {name} (role {role})"


def check_data(h, lean, man, pc):
    P = []
    have = scan_lean(lean)
    files = {k.lower(): v for k, v in man["files"].items()}
    skip = set(man.get("host_only", [])) if pc else set()
    for rel, (size, md5) in sorted(files.items()):
        if rel in skip:
            continue
        p = have.get(rel)
        if p is None:
            P.append(f"missing {rel}")
        elif not os.path.exists(p):
            P.append(f"DANGLING {rel} -> {os.readlink(p) if os.path.islink(p) else '?'}")
        elif file_info(h, p) != [size, md5]:
            P.append(f"{rel}: {file_info(h, p)} != canonical {[size, md5]}")
    for rel, p in sorted(have.items()):
        if rel in files:
            continue
        if not os.path.exists(p):
            P.append(f"DANGLING extra {rel}")
        elif rel.endswith(DATA_EXT) and not rel.startswith("userdata/options"):
            P.append(f"extra data file {rel} (possible INI/archive override)")
    return P, len(files) - len(skip)


def check_base(h, base, man):
    P = []
    if not os.path.isdir(base):
        return [f"base game dir {base} does not exist"], 0
    names = {n.lower(): n for n in os.listdir(base) if n.lower().endswith(".big")}
    mb = {k.lower(): v for k, v in man["base"].items()}
    for n, (size, md5) in sorted(mb.items()):
        if n not in names:
            P.append(f"base archive {n} missing in {base}")
        elif file_info(h, os.path.join(base, names[n])) != [size, md5]:
            P.append(f"base archive {n} differs from canonical")
    return P, len(mb)


def check_vocab(h, lean, man):
    P = []
    wr = os.path.join(lean, "UserData", "WarRoom")
    n = 0
    for v in VOCAB:
        p = os.path.join(wr, v)
        if os.path.exists(p):
            n += 1
            if h.md5(p) != man["vocab"][v]:
                P.append(f"{v} md5 {h.md5(p)[:8]} != canonical {man['vocab'][v][:8]}")
    return P, n


def run_checks(a):
    man = json.load(open(a.manifest))
    h = Hasher(a.full)
    res = []

    def add(name, probs, okmsg):
        res.append((name, not probs, okmsg if not probs else f"{len(probs)} problem(s): " + "; ".join(probs[:8]) + (" ..." if len(probs) > 8 else "")))

    exe_path = a.exe_path or (os.path.join(a.lean, a.exe) if a.exe and a.lean else "")
    ok, msg = check_engine(h, exe_path, a.role)
    res.append(("engine", ok, msg))
    if a.lean and os.path.isdir(a.lean):
        P, n = check_data(h, a.lean, man, a.pc)
        add("data", P, f"{n} files (all .big + data) equal canonical, no extras, in {a.lean}")
        P, n = check_vocab(h, a.lean, man)
        add("vocab", P, f"{n} vocab json equal canonical (templates rows {man['templates_rows']})")
    else:
        res.append(("data", False, f"lean dir {a.lean!r} does not exist"))
    base = a.base or base_dir_of(man["install_path"])
    P, n = check_base(h, base, man)
    add("base", P, f"{n} base archives equal canonical in {base}")
    for pre in a.prefix or []:
        ip = registry_install_path(pre)
        add("prefix", [] if ip == man["install_path"] else [f"{pre}: InstallPath {ip!r} != {man['install_path']!r}"], f"{pre} InstallPath {ip}")
    if a.code_ref and os.path.isfile(a.code_ref):
        ref = json.load(open(a.code_ref))["files"]
        got = code_tree(a.code_dir)
        P = [f"{n}: " + ("missing" if n not in got else "extra" if n not in ref else "md5 differs") for n in sorted(set(ref) | set(got)) if ref.get(n) != got.get(n)]
        add("code", P, f"{len(got)} .py files ({', '.join(sorted({k.split('/')[0] for k in got}))}) equal the PC tree (tree md5 {tree_md5(got)})")
    else:
        res.append(("code", False, f"no PC code reference (--code-ref {a.code_ref!r}); cannot prove identical code"))
    h.save()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lean", default=os.environ.get("WARROOM_TRAINER", ""))
    ap.add_argument("--exe", default=os.environ.get("WARROOM_TRAINER_EXE", ""))
    ap.add_argument("--exe-path", default="")
    ap.add_argument("--role", choices=("play", "extract"), default="play")
    ap.add_argument("--prefix", action="append", default=None)
    ap.add_argument("--base", default="")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--code-dir", default=HERE)
    ap.add_argument("--code-ref", default="")
    ap.add_argument("--pc", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--write-manifest")
    ap.add_argument("--seed")
    ap.add_argument("--write-code-ref")
    a = ap.parse_args()
    if a.write_manifest:
        write_manifest(a.lean, a.base, a.write_manifest, a.seed)
        return 0
    if a.write_code_ref:
        write_code_ref(a.code_dir, a.write_code_ref)
        return 0
    if a.prefix is None and os.environ.get("WINEPREFIX"):
        a.prefix = [os.environ["WINEPREFIX"]]
    t = time.time()
    res = run_checks(a)
    for name, ok, msg in res:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {msg}")
    bad = [n for n, ok, _ in res if not ok]
    print(f"PREFLIGHT {'REFUSED (' + ', '.join(bad) + ')' if bad else 'OK'} in {time.time() - t:.1f}s")
    return 78 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
