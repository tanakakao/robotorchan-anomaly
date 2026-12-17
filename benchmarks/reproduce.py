"""Run the release notebook groups or the complete validation campaign."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
NOTEBOOKS = {
    "gp": ("gp_observation_monitoring", "state_and_transfer", "fault_diagnosis"),
    "temporal": ("temporal_monitoring",),
}
MARKDOWN_LINK = re.compile(r"\[[^\]\n]+\]\(([^()\s]+)\)")


def check_local_links():
    sources = {p: p.read_text(encoding="utf-8") for p in ROOT.glob("*.md")}
    sources.update({p: p.read_text(encoding="utf-8") for p in (ROOT / "docs").rglob("*.md")})
    for path in EXAMPLES.glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        sources[path] = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "markdown"
        )
    missing = []
    for path, source in sources.items():
        for target in MARKDOWN_LINK.findall(source):
            parsed = urlsplit(target)
            link_path = unquote(parsed.path)
            if not parsed.scheme and not parsed.netloc and link_path:
                if (
                    not (path.parent / link_path).is_file()
                    and not (path.parent / link_path).is_dir()
                ):
                    missing.append(f"{path.relative_to(ROOT)} -> {target}")
    if missing:
        raise ValueError("Missing local link targets:\n" + "\n".join(missing))


def run_notebooks(groups):
    for group in groups:
        for name in NOTEBOOKS[group]:
            path = EXAMPLES / f"{name}.ipynb"
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            NotebookClient(
                notebook,
                timeout=180,
                resources={"metadata": {"path": str(EXAMPLES)}},
            ).execute()
            print(f"Executed {path.relative_to(ROOT)}", flush=True)


def run_module(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all", "gp", "temporal", "links"))
    parser.add_argument("--output", type=Path, default=Path("release-verification"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--advanced-seeds", type=int, default=5)
    parser.add_argument("--secom", type=Path)
    args = parser.parse_args()

    if args.mode == "links":
        check_local_links()
        print("Local documentation links passed")
    elif args.mode != "all":
        run_notebooks([args.mode])
    else:
        expected = {f"{name}.ipynb" for group in NOTEBOOKS.values() for name in group}
        if expected != {path.name for path in EXAMPLES.glob("*.ipynb")}:
            raise RuntimeError("Notebook groups must cover the example inventory")
        check_local_links()
        run_module("pytest", "-q")
        run_notebooks(NOTEBOOKS)
        output = args.output.resolve()
        secom = [] if args.secom is None else ["--secom", args.secom.resolve()]
        run_module(
            "benchmarks.run",
            "--suite",
            "all",
            "--gp",
            "--seeds",
            args.seeds,
            "--output",
            output / "initial",
            *secom,
        )
        run_module(
            "benchmarks.advanced",
            "--seeds",
            args.advanced_seeds,
            "--output",
            output / "advanced.json",
        )


if __name__ == "__main__":
    main()
