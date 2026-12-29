"""Reproducible selective fetcher for the public Qlib CN 1d dataset on HuggingFace.

Downloads two contiguous byte spans of cn_data.zip via HTTP Range requests:
calendars+daily features, and industry/instruments/stock_basic. The 507 MB
financial block and the central directory are excluded.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import struct
import threading
import time
import zlib
from pathlib import Path

import requests

REPO_ID = "joshuaxql/qlib_data"
FILENAME = "cn_data.zip"
ROOT_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{FILENAME}?download=true"
NEEDED_FIELDS = frozenset({
    "open", "high", "low", "close", "volume", "vwap", "factor", "up_limit", "down_limit",
})
CD_TAIL = 6_200_000
CHUNK_SIZE = 4 * 1024 * 1024


def _request(url: str, start: int, end: int, retries: int = 8) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            last = RuntimeError(f"HTTP {r.status_code} len={len(r.content)} expected={end - start + 1}")
        except Exception as exc:  # transient TLS/proxy EOF
            last = exc
        time.sleep(min(1.0 * (attempt + 1), 5))
    raise RuntimeError(f"range {start}-{end} failed: {last}")


_cdn_lock = threading.Lock()
_cdn_cache: tuple[float, str] = (0.0, "")


def _cdn_url() -> str:
    global _cdn_cache
    with _cdn_lock:
        if time.monotonic() - _cdn_cache[0] < 180 and _cdn_cache[1]:
            return _cdn_cache[1]
        r = requests.get(ROOT_URL, headers={"Range": "bytes=0-0"}, allow_redirects=False, timeout=30)
        if r.status_code != 302:
            raise RuntimeError(f"unexpected redirect status {r.status_code}")
        _cdn_cache = (time.monotonic(), r.headers["Location"])
        return _cdn_cache[1]


def parse_cd(cd: bytes) -> list[dict]:
    out = []
    i = 0
    while i + 46 <= len(cd):
        if cd[i : i + 4] != b"PK\x01\x02":
            break
        _, method, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, lho = struct.unpack_from(
            "<HHHHIIIHHHHHII", cd, i + 8
        )
        name = cd[i + 46 : i + 46 + nlen].decode("utf-8")
        out.append({
            "name": name, "method": method, "crc": crc, "csize": csize, "usize": usize,
            "lho": lho, "data_start": lho + 30 + nlen,
        })
        i += 46 + nlen + elen + clen
    return out


def wanted(entry: dict) -> bool:
    name = entry["name"]
    if not name.startswith("cn_data/") or name.endswith("/"):
        return False
    if name in ("cn_data/stock_basic.csv", "cn_data/industry_names.json"):
        return True
    parts = name.split("/")
    if parts[1] in ("calendars", "instruments", "industry"):
        return True
    if parts[1] == "features" and len(parts) == 4 and parts[3].endswith(".day.bin"):
        return parts[3][:-8] in NEEDED_FIELDS
    return False


def fetch(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cd_path = out_dir / "_central_directory.bin"
    if cd_path.is_file() and cd_path.stat().st_size > 1000:
        cd = cd_path.read_bytes()
    else:
        total = int(requests.head(ROOT_URL, allow_redirects=True, timeout=30).headers.get("Content-Length", "0"))
        if total <= 0:
            raise RuntimeError("cannot determine zip size")
        tail_start = total - CD_TAIL
        url = _cdn_url()
        parts = [(s, min(s + CHUNK_SIZE - 1, total - 1)) for s in range(tail_start, total, CHUNK_SIZE)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_request, url, s, e) for s, e in parts]
            tail = b"".join(f.result() for f in futs)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError("zip EOCD not found in tail")
        cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
        cd = tail[cd_offset - tail_start : cd_offset - tail_start + cd_size]
        cd_path.write_bytes(cd)

    all_entries = parse_cd(cd)
    entries = [e for e in all_entries if wanted(e)]
    entries.sort(key=lambda e: e["data_start"])
    fin_start = min(e["lho"] for e in all_entries if e["name"].startswith("cn_data/financial/"))

    # Entry-aligned chunks: never split a deflate stream across two HTTP ranges.
    chunks: list[tuple[int, int, list[dict]]] = []
    for e in entries:
        if e["data_start"] >= fin_start:
            continue
        s, end = e["lho"], e["data_start"] + e["csize"] - 1
        if chunks and end - chunks[-1][0] + 1 <= CHUNK_SIZE:
            chunks[-1] = (chunks[-1][0], end, chunks[-1][2] + [e])
        else:
            chunks.append((s, end, [e]))
    tail = [e for e in entries if e["data_start"] >= fin_start]
    if tail:
        chunks.append((min(e["lho"] for e in tail),
                       max(e["data_start"] + e["csize"] for e in tail) - 1, tail))

    lock = threading.Lock()
    state = {"done": 0, "t0": time.monotonic(), "bytes": 0}

    def work(chunk: tuple[int, int, list[dict]]) -> None:
        s, end, local = chunk
        if local and all(
            (out_dir / e["name"].removeprefix("cn_data/")).is_file()
            and (out_dir / e["name"].removeprefix("cn_data/")).stat().st_size == e["usize"]
            for e in local
        ):
            with lock:
                state["done"] += 1
            return
        blob = _request(_cdn_url(), s, end)
        for e in local:
            rel = e["name"].removeprefix("cn_data/")
            dest = out_dir / rel
            if dest.is_file() and dest.stat().st_size == e["usize"]:
                continue
            off = e["data_start"] - s
            comp = blob[off : off + e["csize"]]
            raw = zlib.decompress(comp, -15) if e["method"] == 8 else comp
            if len(raw) != e["usize"] or (zlib.crc32(raw) & 0xFFFFFFFF) != e["crc"]:
                raise RuntimeError(f"CRC/size mismatch for {rel}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        with lock:
            state["done"] += 1
            state["bytes"] += end - s + 1
            if state["done"] % 10 == 0 or state["done"] == len(chunks):
                el = time.monotonic() - state["t0"]
                print(f"[fetch] {state['done']}/{len(chunks)} chunks {state['bytes']/1e6:.1f} MB "
                      f"elapsed={el:.0f}s speed={state['bytes']/el/1e6:.2f} MB/s", flush=True)

    print(f"[fetch] {len(chunks)} chunks over {sum(e-s+1 for s,e,_ in chunks)/1e6:.1f} MB; "
          f"{len(entries)} wanted entries", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(work, c) for c in chunks]
        for f in futs:
            f.result()

    missing = [e["name"] for e in entries
               if not (out_dir / e["name"].removeprefix("cn_data/")).is_file()]
    if missing:
        raise RuntimeError(f"missing {len(missing)} entries, e.g. {missing[:3]}")
    manifest = {
        "repo_id": REPO_ID, "filename": FILENAME, "url": ROOT_URL,
        "entries": len(entries), "spans_bytes": sum(e - s + 1 for s, e, _ in chunks),
        "fields": sorted(NEEDED_FIELDS),
        "sha256_central_directory": hashlib.sha256(cd).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(fetch(args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
