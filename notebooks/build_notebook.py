"""Assemble the assignment notebook from the per-part source files in notebooks/src/.

Each source file uses the "percent" cell format:
    # %% [markdown]      starts a markdown cell; following lines start with "# " and are un-commented
    # %%                 starts a code cell
Files are joined in name order (00_setup.py, 10_part_a.py, ...).

Usage (from the repository root):
    .venv/bin/python notebooks/build_notebook.py            # build only
    .venv/bin/python notebooks/build_notebook.py --execute  # build, then run top to bottom and store outputs
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
OUT = HERE / "2025paml539_ANLP_A1.ipynb"


def parse(text: str) -> list:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if not body:
            return
        if kind == "md":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n")]
            cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        else:
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.split("\n"):
        if line.startswith("# %% [markdown]"):
            flush(); kind, buf = "md", []
        elif line.startswith("# %%"):
            flush(); kind, buf = "code", []
        else:
            buf.append(line)
    flush()
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    nb = nbformat.v4.new_notebook()
    for f in sorted(SRC.glob("*.py")):
        nb.cells.extend(parse(f.read_text(encoding="utf-8")))
    nb.metadata["kernelspec"] = {"name": "anlp-a1", "display_name": "Python 3.12 (anlp-a1)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.write(nb, OUT)
    print(f"built {OUT.name}: {len(nb.cells)} cells")

    if args.execute:
        cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
               "--ExecutePreprocessor.kernel_name=anlp-a1", "--ExecutePreprocessor.timeout=1800", str(OUT)]
        subprocess.run(cmd, check=True, cwd=HERE)
        print("executed top to bottom without errors")


if __name__ == "__main__":
    main()
