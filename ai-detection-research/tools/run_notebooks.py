"""Execute the six project notebooks, one fresh Python kernel per notebook."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]


def run(path, write):
    print(path.name, flush=True)
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        allow_errors=False,
        resources={"metadata": {"path": str(root)}},
        record_timing=False,
    )
    client.execute()
    nbformat.validate(nb)
    if write:
        nbformat.write(nb, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Replace stored outputs after successful execution"
    )
    args = parser.parse_args()
    paths = sorted((root / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    if len(paths) != 6:
        raise RuntimeError("Expected six notebooks")
    for path in paths:
        run(path, args.write)
    print("All six notebooks passed.")
