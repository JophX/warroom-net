"""Register a checkpoint in the War Room model registry.

    python tools/register_model.py CKPT --name NAME [--parent NAME_OR_MD5]
        [--recipe "type=plain stages=1-3 lr=1e-5 data=..."] [--why "one line"]
        [--kind version|gate_tested|intermediate|diagnostic|unknown]
        [--date YYYY-MM-DD] [--no-copy] [--dry-run]

It computes the md5, reads the embedded config (no torch needed), appends one row to
tools/models.json and copies the file to C:/WarRoomBot/models/<name>__<md5[:8]>.pt
(copy only: the source is never moved or deleted, an existing archive file is never
overwritten). A checkpoint whose md5 is already registered only gets its location added.

protocol_id() is the id every gate result must carry (see docs/MODELS.md, "Protocols").
Any change to any field gives a different id, so results with different ids are not
comparable.
"""
import argparse, collections, datetime, hashlib, io, json, os, pickle, shutil, sys, zipfile

REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json")
ARCHIVE = "C:/WarRoomBot/models"
KINDS = ("version", "gate_tested", "intermediate", "diagnostic", "unknown", "corrupt")
CFG_KEYS = ("stage", "lr", "epochs", "type_loss", "type_w", "units_loss", "won_only", "z_rep",
            "seed", "top_cut", "n_maps", "plans_v7_md5", "init", "keep_every", "warmup", "player_cap")

# Fields that define a test protocol. "unknown" is a value of its own, so a result whose
# parameters were not recorded never shares an id with a fully specified one.
PROTOCOL_FIELDS = ("level", "opponent_money_script", "oil", "map", "minutes", "temperature",
                   "plan", "seed_base", "timeout_rule", "engine_ai_rev")


def protocol_id(**f):
    missing = [k for k in PROTOCOL_FIELDS if k not in f]
    extra = [k for k in f if k not in PROTOCOL_FIELDS]
    if missing or extra:
        raise ValueError("protocol fields: missing %s extra %s" % (missing, extra))
    s = "|".join("%s=%s" % (k, f[k]) for k in PROTOCOL_FIELDS)
    return "P-" + hashlib.sha1(s.encode()).hexdigest()[:8]


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class _Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, st): pass


class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return lambda storage, off, size, *a: ("T", list(size))
        if mod == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if mod in ("builtins", "collections", "argparse"):
            try:
                return super().find_class(mod, name)
            except Exception:
                return _Stub
        return _Stub

    def persistent_load(self, pid):
        return None


def read_meta(path):
    """cfg / epoch / held_out of a torch zip checkpoint without importing torch."""
    try:
        z = zipfile.ZipFile(path)
        n = [x for x in z.namelist() if x.endswith("data.pkl")][0]
        o = _U(io.BytesIO(z.read(n))).load()
        return o if isinstance(o, dict) else {}
    except Exception as e:  # corrupt zip, numpy-only diagnostic files
        return {"_error": repr(e)[:120]}


def cfg_recipe(meta):
    cfg = meta.get("cfg") or {}
    r = {k: cfg[k] for k in CFG_KEYS if k in cfg}
    if "epoch" in meta:
        r["epoch_saved"] = meta["epoch"]
    ho = meta.get("held_out") or {}
    if "type" in ho:
        r["held_out_type_acc"] = round(float(ho["type"]), 4)
    return r


def parse_recipe(text):
    r = {}
    for tok in (text or "").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            r[k] = v
        else:
            r.setdefault("notes", []).append(tok)
    return r


def load(path=REGISTRY):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(reg, path=REGISTRY):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(reg, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--name")
    ap.add_argument("--result-from-tag", metavar="TAG", help="instead of a checkpoint: add the gate result of TAG to `results`, scored by tools/score_tag.py (the one scorer)")
    ap.add_argument("--config"); ap.add_argument("--model"); ap.add_argument("--level", default="hard"); ap.add_argument("--level-dir", default="hard_nocheat_oil")
    ap.add_argument("--protocol", default="unverified"); ap.add_argument("--gate-commit", default="unknown"); ap.add_argument("--note", default="")
    ap.add_argument("--parent", default=None, help="name or md5 (prefix ok) of the parent model")
    ap.add_argument("--recipe", default="", help="free 'key=value ...' text, merged over the embedded cfg")
    ap.add_argument("--why", default="")
    ap.add_argument("--kind", default="version", choices=KINDS)
    ap.add_argument("--date", default=None, help="default: file mtime")
    ap.add_argument("--registry", default=REGISTRY)
    ap.add_argument("--archive", default=ARCHIVE)
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.result_from_tag:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import score_tag as ST
        if not (a.config and a.model):
            sys.exit("--result-from-tag needs --config and --model")
        reg = load(a.registry)
        sc = ST.score_tag(a.result_from_tag, a.level_dir, a.protocol)
        row = ST.result_row(sc, a.config, a.model, a.level, a.gate_commit, "gate/" + a.result_from_tag, a.note)
        reg["results"] = [r for r in reg["results"] if not (r.get("config") == a.config and r.get("level") == a.level and r.get("protocol") == a.protocol and r.get("source") == row["source"])] + [row]
        print(json.dumps(row, indent=1))
        if not a.dry_run:
            save(reg, a.registry)
        return 0
    if not a.checkpoint or not a.name:
        sys.exit("checkpoint and --name are required")
    src = os.path.abspath(a.checkpoint)
    if not os.path.isfile(src):
        sys.exit("no such file: %s" % src)
    reg = load(a.registry)
    md5 = md5_of(src)
    loc = src.replace("\\", "/")
    rows = reg["models"]

    same = [m for m in rows if m["md5"] == md5]
    if same:
        m = same[0]
        new = loc not in m["locations"]
        if new:
            m["locations"].append(loc)
            if not a.dry_run:
                save(reg, a.registry)
        print("already registered as %s (md5 %s); location %s" % (m["name"], md5[:8], "added" if new else "already known"))
        return 0
    if any(m["name"] == a.name for m in rows):
        sys.exit("name %s is taken by another md5" % a.name)

    parent_md5 = None
    if a.parent:
        hits = [m for m in rows if m["name"] == a.parent or m["md5"].startswith(a.parent)]
        if len(hits) != 1:
            sys.exit("parent %r matches %d registered models" % (a.parent, len(hits)))
        parent_md5 = hits[0]["md5"]

    meta = read_meta(src)
    recipe = cfg_recipe(meta)
    recipe.update(parse_recipe(a.recipe))
    date = a.date or datetime.date.fromtimestamp(os.path.getmtime(src)).isoformat()
    dest = "%s/%s__%s.pt" % (a.archive.rstrip("/"), a.name, md5[:8])
    row = {"name": a.name, "md5": md5, "kind": a.kind, "size": os.path.getsize(src), "date": date,
           "date_basis": "given" if a.date else "mtime", "parent": a.parent and next(m["name"] for m in rows if m["md5"] == parent_md5),
           "parent_md5": parent_md5, "recipe": recipe, "why": a.why, "locations": [loc],
           "archive": None if a.no_copy else dest}
    print(json.dumps(row, indent=1))
    if a.dry_run:
        return 0
    if not a.no_copy:
        os.makedirs(a.archive, exist_ok=True)
        if os.path.exists(dest):
            sys.exit("archive file exists, not overwriting: %s" % dest)
        shutil.copy2(src, dest)
        if md5_of(dest) != md5:
            os.remove(dest)
            sys.exit("copy failed md5 check")
    rows.append(row)
    save(reg, a.registry)
    print("registered %s (%s)" % (a.name, md5[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
