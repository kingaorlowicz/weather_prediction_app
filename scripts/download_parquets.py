"""Download daily Parquet metadata files from knl2366/NREL_Sky_Imagery on Hugging Face."""
import json
import os
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ID = "knl2366/NREL_Sky_Imagery"
TREE_URL = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main/parquets?recursive=True"
RESOLVE_BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
OUT_DIR = Path("data/parquets")


def fetch_parquet_list():
    ctx = ssl.create_default_context()
    req = urllib.request.Request(TREE_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    parquets = [it for it in items if it.get("path", "").endswith(".parquet")]
    total_mb = sum(it.get("size", 0) for it in parquets) / (1024 * 1024)
    print(f"Found {len(parquets)} parquet files ({total_mb:.2f} MB total)")
    return parquets


def download_one(item):
    rel_path = item["path"]
    filename = os.path.basename(rel_path)
    dest = OUT_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        return filename, "cached"
    url = f"{RESOLVE_BASE}/{rel_path}"
    ctx = ssl.create_default_context()
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
                data = resp.read()
            dest.write_bytes(data)
            return filename, "downloaded"
        except Exception as e:
            if attempt == 2:
                return filename, f"error: {e}"
    return filename, "failed"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parquets = fetch_parquet_list()
    downloaded = 0
    cached = 0
    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_one, it) for it in parquets]
        for fut in as_completed(futures):
            fname, status = fut.result()
            if status == "downloaded":
                downloaded += 1
            elif status == "cached":
                cached += 1
            else:
                errors.append((fname, status))
    print(f"Done: {downloaded} downloaded, {cached} cached, {len(errors)} errors.")
    if errors:
        print("Sample errors:", errors[:5])


if __name__ == "__main__":
    main()
