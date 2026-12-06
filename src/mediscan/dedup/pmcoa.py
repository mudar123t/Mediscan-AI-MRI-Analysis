"""Random access to single entries of the remote PMC-OA ``images.zip`` (Hugging Face ``axiong/pmc_oa``).

The central directory is read once (``build_index``) and cached; afterwards each JPEG is fetched
with one HTTP range request (``fetch_entries``), so no full download is needed.
"""

from __future__ import annotations

import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

REPO_ID = "axiong/pmc_oa"
FILENAME = "images.zip"
LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")  # 30 bytes
LOCAL_SIG = b"PK\x03\x04"


def zip_url(revision: str) -> str:
    return f"https://huggingface.co/datasets/{REPO_ID}/resolve/{revision}/{FILENAME}"


def build_index(revision: str, out: Path) -> dict[str, np.ndarray]:
    """Read the central directory of the remote zip and save ``names, offsets, csize, ctype`` to ``out`` (.npz)."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    with fs.open(f"datasets/{REPO_ID}@{revision}/{FILENAME}", "rb", block_size=8 * 2**20) as fh:
        infos = [i for i in zipfile.ZipFile(fh).infolist() if not i.is_dir()]
    idx = {
        "names": np.array([i.filename for i in infos]),
        "offsets": np.array([i.header_offset for i in infos], np.int64),
        "csize": np.array([i.compress_size for i in infos], np.int64),
        "ctype": np.array([i.compress_type for i in infos], np.int16),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **idx)
    return idx


def load_index(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def parse_local_entry(blob: bytes, csize: int, ctype: int) -> bytes | int:
    """Extract the file data from bytes that start at a local file header.

    Returns the data, or the number of bytes needed when ``blob`` is too short.
    """
    if len(blob) < LOCAL_HEADER.size:
        return LOCAL_HEADER.size
    fields = LOCAL_HEADER.unpack(blob[:LOCAL_HEADER.size])
    if fields[0] != LOCAL_SIG:
        raise ValueError("not a local file header")
    start = LOCAL_HEADER.size + fields[9] + fields[10]
    end = start + csize
    if len(blob) < end:
        return end
    data = blob[start:end]
    if ctype == zipfile.ZIP_STORED:
        return data
    if ctype == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported compression {ctype}")


def make_http_reader(url: str, timeout: float = 60.0, retries: int = 5) -> Callable[[int, int], bytes]:
    """Return ``read(offset, length)`` doing HTTP range requests (one client per thread, with retries)."""
    import httpx

    local = threading.local()

    def read(offset: int, length: int) -> bytes:
        if not hasattr(local, "client"):
            local.client = httpx.Client(follow_redirects=True, timeout=timeout)
        for attempt in range(retries):
            try:
                r = local.client.get(url, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
                if r.status_code == 206:
                    return r.content
                raise IOError(f"HTTP {r.status_code}")
            except Exception:  # noqa: BLE001 - network errors of any kind are retried
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    return read


def fetch_entry(read: Callable[[int, int], bytes], offset: int, name_len: int, csize: int, ctype: int,
                slack: int = 256) -> bytes:
    """Fetch and decode one entry; a second request is made only if the local extra field is unusually long."""
    blob = read(offset, LOCAL_HEADER.size + name_len + csize + slack)
    res = parse_local_entry(blob, csize, ctype)
    if isinstance(res, int):
        blob = read(offset, res)
        res = parse_local_entry(blob, csize, ctype)
    assert isinstance(res, bytes)
    return res


def fetch_entries(idx: dict[str, np.ndarray], rows: np.ndarray, read: Callable[[int, int], bytes],
                  workers: int = 32) -> list[bytes]:
    """Fetch the entries ``rows`` of the index in parallel; the output order matches ``rows``."""

    def one(r: int) -> bytes:
        return fetch_entry(read, int(idx["offsets"][r]), len(str(idx["names"][r]).encode("utf-8")),
                           int(idx["csize"][r]), int(idx["ctype"][r]))

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, [int(r) for r in rows]))


# ----------------------------------------------------------------------------- byte store
def save_blobs(path: Path, blobs: list[bytes]) -> None:
    """Store a list of byte strings as one ``.npz`` (concatenated data + offsets)."""
    lens = np.array([len(b) for b in blobs], np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    np.savez(path, data=np.frombuffer(b"".join(blobs), np.uint8), offs=offs)


def load_blobs(path: Path) -> list[bytes]:
    with np.load(path) as z:
        data, offs = z["data"], z["offs"]
    return [data[offs[i]:offs[i + 1]].tobytes() for i in range(len(offs) - 1)]
