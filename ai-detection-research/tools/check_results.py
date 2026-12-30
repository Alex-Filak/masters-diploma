"""Verify the frozen numeric results and portable model parameters with the standard library."""

import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def main():
    paths = set()
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        p = BASE / name
        if not p.is_file():
            raise SystemExit(f"Missing {name}")
        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"Checksum failed for {name}")
        paths.add(name)
    found = {
        str(p.relative_to(BASE))
        for d in ["results", "src/ai_cascade/resources"]
        for p in (BASE / d).rglob("*")
        if p.is_file()
    }
    if paths != found:
        raise SystemExit(f"Unexpected file set {paths ^ found}")
    print(f"Verified {len(paths)} research files.")


if __name__ == "__main__":
    main()
