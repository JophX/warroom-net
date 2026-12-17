"""Regenerate the gate-result tables of docs/MODELS.md from tools/models.json (source of truth), so the doc cannot lag the json.

    python tools/render_models.py [--check]

Each `### <protocol id>  (<label>)` heading of the "Gate results" section keeps its prose; the table under it is rebuilt from `results`.
A protocol with results and no heading gets a new section before "## Re-benchmark set". --check exits 1 if the doc differs from the json."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "docs", "MODELS.md")
REG = os.path.join(ROOT, "tools", "models.json")
HEAD = "| config | level | W | L | T | n | gate commit | decision rule | source | note |\n|---|---|---|---|---|---|---|---|---|---|\n"


def cell(x):
    return "-" if x is None else str(x).replace("|", "/").replace("\n", " ")


def table(rows):
    out = HEAD
    for r in rows:
        cfg = r["config"] + (" **VOID**" if r.get("void") else "")
        out += "| " + " | ".join(cell(v) for v in (cfg, r["level"], r["W"], r["L"], r["T"], r["n"], r["gate_commit"], r["decision_rule"], r["source"], r["note"])) + " |\n"
    return out


def render(doc: str, reg: dict) -> str:
    by = {}
    for r in reg["results"]:
        by.setdefault(r["protocol"], []).append(r)
    label = {p["id"]: p["label"] for p in reg["protocols"]}
    done = set()

    def sub(m):
        pid = m.group(1)
        done.add(pid)
        return m.group(0) if pid not in by else m.group(2) + table(by[pid])

    doc = re.sub(r"(?s)(### (\S+)  \([^\n]*\)\n\n)\| config \|.*?\n(?=\n|\Z)", lambda m: m.group(1) + table(by.get(m.group(2), [])) if m.group(2) in by else m.group(0), doc)
    for pid in re.findall(r"### (\S+)  \(", doc):
        done.add(pid)
    new = "".join(f"### {pid}  ({label.get(pid, pid)})\n\n{table(rows)}\n" for pid, rows in by.items() if pid not in done)
    if new:
        doc = doc.replace("## Re-benchmark set", new + "## Re-benchmark set", 1)
    return doc


def main(argv=None):
    reg = json.load(open(REG, encoding="utf-8"))
    old = open(DOC, encoding="utf-8").read()
    new = render(old, reg)
    if "--check" in (argv or sys.argv[1:]):
        sys.exit(0 if new == old else 1)
    open(DOC, "w", encoding="utf-8", newline="\n").write(new)
    print("docs/MODELS.md gate-result tables regenerated from tools/models.json")


if __name__ == "__main__":
    main()
