"""Pack the git-ignored files a collaborator needs into zip parts with a SHA-256 manifest.

Only files that git does NOT track are packed (tracked files come from the clone). Each part is one
zip; already-compressed files are stored, the rest deflated (level 1). ``MANIFEST.json`` lists every
file with its size and SHA-256, plus the commit the bundle belongs to. Unpack and verify with
``scripts/unpack_share_bundle.py``. See SHARING.md.

Usage:
    .venv/Scripts/python scripts/make_share_bundle.py --out <folder outside the repo> [--with-scan]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORED = {".zip", ".npz", ".jpg", ".jpeg", ".png", ".gz", ".pdf", ".docx", ".safetensors", ".pt", ".pth"}

# part name -> (description, repo-relative folders); folders that do not exist are skipped
PARTS: dict[str, tuple[str, list[str]]] = {
    "01_datasets": ("raw datasets: Figshare .mat + cvind, BRISC, Nickparvar, BDNeuro (public), semester-1 output",
                    ["dataset"]),
    "02_data": ("processed arrays (figshare_256, bdneuro_256) and pilot data", ["data"]),
    "03_runs": ("trained weights, out-of-fold predictions and run logs (EXP-002 to EXP-014)", ["runs"]),
    "04_outputs": ("EXP-018 outputs, cached model weights, pilot outputs, demo examples",
                   ["outputs/exp018", "outputs/models", "outputs/pilot", "app/examples"]),
    "05_docs": ("thesis drafts and versions (contain student IDs), university thesis requirements, defence notes",
                ["docs", "thesis requirement", "defense-prep"]),
}
SCAN_PART = ("06_scan", ("PMC-OA scan work files (only to re-run A1-A3)",
                         ["outputs/exp016", "outputs/exp017", "dataset/external/pmc_oa"]))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def tracked_files() -> set[str]:
    return set(git("ls-files", "-z").split("\0"))


def sha256(path: Path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def files_of(folders: list[str], tracked: set[str], skip: list[str]) -> list[str]:
    out = []
    for d in folders:
        p = ROOT / d
        if not p.exists():
            continue
        for f in sorted(p.rglob("*")):
            rel = f.relative_to(ROOT).as_posix()
            if f.is_file() and rel not in tracked and "__pycache__" not in rel \
                    and not any(rel.startswith(s + "/") for s in skip):
                out.append(rel)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder, outside the repository")
    ap.add_argument("--with-scan", action="store_true", help="also pack the 6 GB PMC-OA scan files (part 06)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if ROOT in out.parents or out == ROOT:
        raise SystemExit("--out must be outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    parts = dict(PARTS)
    scan_dirs = SCAN_PART[1][1]
    if a.with_scan:
        parts[SCAN_PART[0]] = SCAN_PART[1]
    tracked = tracked_files()
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "commit": git("rev-parse", "HEAD"), "parts": {}}
    t0 = time.time()
    for name, (desc, folders) in parts.items():
        skip = [] if name == SCAN_PART[0] else scan_dirs
        files = files_of(folders, tracked, skip)
        if not files:
            print(f"{name}: nothing to pack, skipped", flush=True)
            continue
        zpath = out / f"{name}.zip"
        entries, total = [], 0
        with zipfile.ZipFile(zpath, "w", allowZip64=True) as z:
            for rel in files:
                f = ROOT / rel
                comp = zipfile.ZIP_STORED if f.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
                z.write(f, rel, compress_type=comp, compresslevel=None if comp == zipfile.ZIP_STORED else 1)
                size = f.stat().st_size
                entries.append({"path": rel, "size": size, "sha256": sha256(f)})
                total += size
        manifest["parts"][name] = {"description": desc, "zip": zpath.name, "zip_size": zpath.stat().st_size,
                                   "zip_sha256": sha256(zpath), "n_files": len(entries), "bytes": total,
                                   "files": entries}
        print(f"{name}: {len(entries)} files, {total / 2**30:.2f} GiB -> {zpath.name} "
              f"({zpath.stat().st_size / 2**30:.2f} GiB), {time.time() - t0:.0f} s", flush=True)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f} s; manifest {out / 'MANIFEST.json'}", flush=True)


if __name__ == "__main__":
    main()
