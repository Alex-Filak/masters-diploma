"""Verify CPU checkpoints. Optionally fetch missing files from an authorized SSH account."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FILES = json.loads((HERE / "src/ai_cascade/resources/weights.json").read_text())


def valid(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "weights")
    parser.add_argument("--from-ssh", help="user@host:/absolute/path/to/models")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--from-dir", type=Path, help="Copy from an existing weights tree")
    args = parser.parse_args()
    if args.from_ssh and args.from_dir:
        parser.error("Select one source")
    if args.from_ssh and (args.from_ssh.startswith("-") or ":/" not in args.from_ssh):
        parser.error("Use user@host:/absolute/path/to/models")
    print(f"{len(FILES)} files · {sum(r['bytes'] for r in FILES.values()) / 1e9:.2f} GB")
    failed = []
    for name, record in FILES.items():
        dest = args.directory / name
        if valid(dest, record):
            print("OK", name)
            continue
        if dest.exists():
            print("Different file already present. Left unchanged", dest)
            failed.append(name)
            continue
        if not (args.from_dir or args.from_ssh):
            print("Missing", dest)
            failed.append(name)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            target = Path(tmp) / "checkpoint"
            if args.from_ssh:
                remote = args.from_ssh.rstrip("/") + "/" + name
                subprocess.run(["scp", "-P", str(args.port), "--", remote, str(target)], check=True)
            else:
                import shutil

                shutil.copyfile(args.from_dir / name, target)
            if not valid(target, record):
                raise ValueError(f"Checksum failed for {name}")
            os.link(target, dest)
        print("Verified", name)
    if failed:
        raise SystemExit(f"{len(failed)} missing or incompatible files")


if __name__ == "__main__":
    main()
