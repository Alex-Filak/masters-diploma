"""Launch from the existing server environment without an editable install."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    entries = {"predict": "ai_cascade", "train-selector": "experiments.train_selector"}
    if len(sys.argv) < 2 or sys.argv[1] not in entries:
        raise SystemExit("Usage: server_run.py {predict,train-selector} [args...]")
    runpy.run_module(entries[sys.argv.pop(1)], run_name="__main__")
