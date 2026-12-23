#!/usr/bin/env python3
"""Regenerate the single-file trainer and notebook from src/. Use --check in CI."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hyperarc.assembly import PIPELINE_DIR, SCRIPT_NAME, STAGES, assemble  # noqa: E402

SINGLE = ROOT / "jupyter-single-file" / SCRIPT_NAME
NOTEBOOK = ROOT / "jupyter-single-file" / "HyperArc_v1_Instruct.ipynb"


def render():
    source = assemble()
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"]
             if c["cell_type"] == "code" and "".join(c["source"]).startswith("%%writefile")]
    if len(cells) != len(STAGES):
        raise SystemExit("Notebook and STAGES have different lengths")
    for cell, stage in zip(cells, STAGES):
        magic = cell["source"][0]
        cell["source"] = [magic] + (PIPELINE_DIR / stage).read_text(encoding="utf-8").splitlines(True)
    digest = hashlib.sha256(source.encode()).hexdigest()
    for cell in notebook["cells"]:
        cell["source"] = [re.sub(r'== "[0-9a-f]{64}"', f'== "{digest}"', line) for line in cell["source"]]
    return {SINGLE: source, NOTEBOOK: json.dumps(notebook, ensure_ascii=False, indent=1)}


def main():
    check = "--check" in sys.argv
    stale = [p for p, text in render().items()
             if not p.is_file() or p.read_text(encoding="utf-8") != text]
    if check:
        for path in stale:
            print(f"Out of date: {path.relative_to(ROOT)} (run: python scripts/sync.py)")
        return int(bool(stale))
    for path, text in render().items():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("Single file and notebook are up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
