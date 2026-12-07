"""Unpack a share bundle (made by ``make_share_bundle.py``) into this clone and verify every file.

Checks each zip's SHA-256 first, extracts into the repository root (refusing any path that would land
outside it), then checks each extracted file's size and SHA-256 against ``MANIFEST.json``. Uses only
the Python standard library, so it runs before the ``.venv`` exists. See SHARING.md.

Usage (from the repository root):
    python scripts/unpack_share_bundle.py --bundle <folder with MANIFEST.json and the zips>
    python scripts/unpack_share_bundle.py --bundle <folder> --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--verify-only", action="store_true", help="only check files already in place")
    a = ap.parse_args()
    b = Path(a.bundle).resolve()
    man = json.loads((b / "MANIFEST.json").read_text(encoding="utf-8"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    print(f"bundle made at commit {man['commit'][:10]} (branch {man['branch']}); this clone is at {head[:10]}")
    if head and head != man["commit"]:
        print("  note: different commit; fine if the clone is newer (ignored files do not change with commits)")
    bad = 0
    for name, part in man["parts"].items():
        z = b / part["zip"]
        if not a.verify_only:
            if not z.is_file():
                print(f"{name}: MISSING {z.name}, skipped")
                bad += 1
                continue
            if sha256(z) != part["zip_sha256"]:
                raise SystemExit(f"{name}: {z.name} is corrupt (SHA-256 mismatch); download it again")
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():
                    dest = (ROOT / m).resolve()
                    if ROOT not in dest.parents:
                        raise SystemExit(f"{name}: unsafe path in zip: {m}")
                zf.extractall(ROOT)
        miss = [e["path"] for e in part["files"] if not (ROOT / e["path"]).is_file()
                or (ROOT / e["path"]).stat().st_size != e["size"] or sha256(ROOT / e["path"]) != e["sha256"]]
        bad += len(miss)
        print(f"{name}: {part['n_files'] - len(miss)}/{part['n_files']} files OK ({part['description']})")
        for m in miss[:10]:
            print(f"   FAILED {m}")
    print("ALL FILES VERIFIED" if bad == 0 else f"{bad} problem(s): see above")
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
