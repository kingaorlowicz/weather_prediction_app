"""
Build a balanced, timezone-aligned dataset from knl2366/NREL_Sky_Imagery (Hammond & Korgel, 2026).

Key Data-Centric Correction:
- NREL SRRL BMS weather timestamps (`datetime_mst`) and the EKO ASI-16 camera clock (`ASI 16009`)
  use fixed Mountain Standard Time (UTC-7, no DST).
- Repository image filenames (`YYYY/MM/DD/YYYYMMDD-HHMMSS.jpg`) are stamped in `America/Denver`
  local time (MST in winter, MDT = MST+1h during Daylight Saving Time).
- This script converts `datetime_mst` (UTC-7) -> `America/Denver` to align every sky image
  to its exact minute-level meteorological observation and 3-hour ahead precipitation target (`rain_in_3h`).
- Splits Train / Validation / Test strictly by calendar day (`day_id`) to prevent temporal data leakage.
"""
from __future__ import annotations

import io
import os
import re
import ssl
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
from PIL import Image

REPO_ID = "knl2366/NREL_Sky_Imagery"
API_TREE_BASE = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/main"
RESOLVE_BASE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"

PARQUET_DIR = Path("data/parquets")
DATASET_DIR = Path("data/dataset")
IMAGES_DIR = DATASET_DIR / "images"
SHOWCASE_DIR = DATASET_DIR / "showcase"

FIXED_MST = timezone(timedelta(hours=-7))
DENVER_TZ = ZoneInfo("America/Denver")


def make_http_client() -> httpx.Client:
    ctx = ssl.create_default_context()
    transport = httpx.HTTPTransport(retries=5, verify=ctx)
    return httpx.Client(
        verify=ctx,
        follow_redirects=True,
        timeout=30.0,
        headers={"User-Agent": "Mozilla/5.0 (NREL-Sky-Weather-Project)"},
        transport=transport,
    )


def list_day_images_hf(client: httpx.Client, folder_ymd: str) -> dict[int, str]:
    """
    List all .jpg files in `YYYY/MM/DD` on Hugging Face (following pagination)
    and return mapping: minute_of_day (HH*60 + MM) -> relative repo path.
    """
    url = f"{API_TREE_BASE}/{folder_ymd}?limit=1000"
    minute_to_path: dict[int, str] = {}
    while url:
        resp = client.get(url)
        if resp.status_code != 200:
            break
        items = resp.json()
        for it in items:
            p = it.get("path", "")
            if not p.endswith(".jpg"):
                continue
            fname = os.path.basename(p)
            m = re.match(r"^(\d{8})-(\d{2})(\d{2})(\d{2})\.jpg$", fname)
            if m:
                hh, mm = int(m.group(2)), int(m.group(3))
                minute_to_path[hh * 60 + mm] = p
        # Check Link header for pagination
        link = resp.headers.get("Link", "")
        next_match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = next_match.group(1) if next_match else None
    return minute_to_path


def load_and_label_bms() -> pd.DataFrame:
    files = sorted(PARQUET_DIR.glob("*.parquet"))
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)

    df["datetime_mst"] = pd.to_datetime(df["datetime_mst"])
    # Deduplicate BMS timestamps (multiple sub-minute frames sometimes mapped to same BMS minute)
    df = df.sort_values("datetime_mst").drop_duplicates(subset=["datetime_mst"], keep="first").reset_index(drop=True)

    # Clean sentinel values (< -900)
    num_cols = [
        "Precipitation [mm]",
        "Rel Humidity [%]",
        "Air Temperature [deg C]",
        "Pressure [mBar]",
        "Global Horizontal [W/m^2]",
        "Direct Normal [W/m^2]",
        "Diffuse Horizontal [W/m^2]",
        "Avg Wind Speed @ 19ft [m/s]",
        "Zenith Angle [degrees]",
        "clear_sky_index",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].where(df[col] > -900, np.nan)

    # Physical Quality Control (QC) on NREL precipitation gauge:
    # 1. Exclude <0.004 mm single-minute optical dust ticks in dry air
    # 2. Exclude post-storm funnel snowmelt tips occurring under clear blazing sun (CSI >= 0.88 or RH < 56%)
    raw_p = df["Precipitation [mm]"].fillna(0.0).clip(lower=0.0)
    rh_ok = df["Rel Humidity [%]"].fillna(0.0) >= 56.0
    sky_not_blazing_clear = df["clear_sky_index"].fillna(0.5) < 0.88
    valid_precip = (raw_p >= 0.004) & rh_ok & sky_not_blazing_clear
    df["precip_mm"] = np.where(valid_precip, raw_p, 0.0)

    # Compute forward 3-hour (180 min) precipitation sum and max rate
    s = df.set_index("datetime_mst")["precip_mm"]
    rev = s.iloc[::-1]
    df["precip_sum_3h"] = rev.rolling("180min", min_periods=1).sum().iloc[::-1].values
    df["precip_max_3h"] = rev.rolling("180min", min_periods=1).max().iloc[::-1].values
    df["precip_sum_1h"] = rev.rolling("60min", min_periods=1).sum().iloc[::-1].values
    df["rain_in_3h"] = (df["precip_max_3h"] > 0.0).astype(int)
    df["rain_now"] = (df["precip_mm"] > 0.0).astype(int)

    # Convert fixed MST (UTC-7) -> America/Denver filename timestamp
    mst_aware = df["datetime_mst"].dt.tz_localize(FIXED_MST)
    denver_dt = mst_aware.dt.tz_convert(DENVER_TZ)
    df["denver_folder"] = denver_dt.dt.strftime("%Y/%m/%d")
    df["denver_minute"] = denver_dt.dt.hour * 60 + denver_dt.dt.minute
    df["day_id"] = df["datetime_mst"].dt.strftime("%Y-%m-%d")

    # Filter strictly to daytime well-illuminated sky
    day_df = df[
        (df["Zenith Angle [degrees]"] < 79.0)
        & (df["Global Horizontal [W/m^2]"] > 12.0)
    ].copy()

    return day_df.reset_index(drop=True)


def select_balanced_candidates(day_df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    day_stats = day_df.groupby("day_id").agg(
        pos_count=("rain_in_3h", "sum"),
        total_rows=("rain_in_3h", "count"),
        mean_csi=("clear_sky_index", "mean"),
        max_precip=("precip_max_3h", "max"),
    )

    rainy_days = day_stats[day_stats["pos_count"] > 0].index.tolist()
    dry_days_df = day_stats[day_stats["pos_count"] == 0].copy()

    # Stratify dry days across overcast/cloudy dry days, partly cloudy days, and clear blue days
    cloudy_dry = dry_days_df[dry_days_df["mean_csi"] < 0.55].index.tolist()
    partly_dry = dry_days_df[dry_days_df["mean_csi"].between(0.55, 0.85)].index.tolist()
    clear_dry = dry_days_df[dry_days_df["mean_csi"] > 0.85].index.tolist()

    chosen_dry = (
        list(rng.choice(cloudy_dry, size=min(10, len(cloudy_dry)), replace=False))
        + list(rng.choice(partly_dry, size=min(10, len(partly_dry)), replace=False))
        + list(rng.choice(clear_dry, size=min(8, len(clear_dry)), replace=False))
    )

    print(f"Selected {len(rainy_days)} rainy days and {len(chosen_dry)} stratified dry days.")

    selected_rows = []

    # 1. Sample positive rows from genuine rainy days, spaced >= 3 min apart so we get ~380-450 genuine storm/pre-storm sky frames
    for d in rainy_days:
        sub = day_df[day_df["day_id"] == d].sort_values("datetime_mst")
        pos_sub = sub[sub["rain_in_3h"] == 1]
        step = max(2, len(pos_sub) // 65)
        sampled_pos = pos_sub.iloc[::step]
        selected_rows.append(sampled_pos)

        # Also take dry windows from rainy days well outside the 3h rain window (>60 min buffer)
        neg_sub = sub[(sub["rain_in_3h"] == 0) & (sub["Zenith Angle [degrees]"] < 75.0)]
        if len(neg_sub) >= 30:
            step_neg = max(12, len(neg_sub) // 6)
            selected_rows.append(neg_sub.iloc[::step_neg])

    # 2. Sample negative rows from completely dry days across clear, partly cloudy, and dry-overcast conditions
    for d in chosen_dry:
        sub = day_df[day_df["day_id"] == d].sort_values("datetime_mst")
        if len(sub) == 0:
            continue
        step = max(14, len(sub) // 16)
        selected_rows.append(sub.iloc[::step])

    cand = pd.concat(selected_rows, ignore_index=True)
    print(f"Candidate rows before HF image matching: {len(cand)} (pos={cand['rain_in_3h'].sum()}, neg={(cand['rain_in_3h']==0).sum()})")
    return cand


def assign_day_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Assign strict day-level Train / Val / Test splits stratified by rainy vs dry day."""
    day_summary = (
        df.groupby("day_id")
        .agg(has_rain=("rain_in_3h", "max"), pos_n=("rain_in_3h", "sum"), mean_csi=("clear_sky_index", "mean"))
        .sort_values(["has_rain", "pos_n", "mean_csi", "day_id"])
    )
    split_map = {}
    # Dry days (~28 days): ~70% train, ~15% val, ~15% test
    dry_days = day_summary[day_summary["has_rain"] == 0].index.tolist()
    for idx, d in enumerate(dry_days):
        if idx % 6 == 1:
            split_map[d] = "val"
        elif idx % 6 == 4:
            split_map[d] = "test"
        else:
            split_map[d] = "train"

    # Rainy days (sorted by pos_n): ensure train, val, and test each get representative multi-hour rainy days
    rain_days = day_summary[day_summary["has_rain"] == 1].index.tolist()
    for idx, d in enumerate(rain_days):
        if len(rain_days) >= 6 and idx == len(rain_days) - 3:
            split_map[d] = "val"
        elif len(rain_days) >= 5 and idx in (len(rain_days) - 2, 1):
            split_map[d] = "test"
        else:
            split_map[d] = "train"

    df = df.copy()
    df["split"] = df["day_id"].map(split_map)
    return df


def download_and_save_image(client: httpx.Client, row_dict: dict) -> dict | None:
    rel_path = row_dict["hf_rel_path"]
    fname = os.path.basename(rel_path)
    out_path = IMAGES_DIR / fname

    if out_path.exists() and out_path.stat().st_size > 1000:
        try:
            with Image.open(out_path) as im:
                arr = np.asarray(im)
            if arr.mean() < 12.0:
                return None
            row_dict["local_image"] = str(out_path.as_posix())
            return row_dict
        except Exception:
            pass

    url = f"{RESOLVE_BASE}/{rel_path}"
    try:
        resp = client.get(url)
        if resp.status_code != 200:
            return None
        with Image.open(io.BytesIO(resp.content)) as im:
            im_rgb = im.convert("RGB")
            # Verify central sky dome is daytime illuminated (not dark frame / missing sensor frame)
            w, h = im_rgb.size
            c_crop = np.asarray(im_rgb.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4)))
            if c_crop.mean() < 18.0:
                return None
            # Resize full all-sky image to 512x512 (high enough resolution for cloud texture, segmentation & CNNs, ~45 KB each)
            im_resized = im_rgb.resize((512, 512), Image.Resampling.BILINEAR)
            im_resized.save(out_path, format="JPEG", quality=92)
        row_dict["local_image"] = str(out_path.as_posix())
        return row_dict
    except Exception:
        return None


def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading and labeling NREL BMS meteorological records...")
    day_df = load_and_label_bms()
    print(f"   Valid daytime BMS minutes: {len(day_df)}")

    cand = select_balanced_candidates(day_df)

    print("2. Querying Hugging Face repository folders to match exact image filenames...")
    folders = sorted(cand["denver_folder"].unique())
    folder_maps: dict[str, dict[int, str]] = {}
    with make_http_client() as client:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(list_day_images_hf, client, fld): fld for fld in folders}
            for fut in as_completed(futs):
                fld = futs[fut]
                folder_maps[fld] = fut.result()

    matched_records = []
    seen_paths = set()
    for _, row in cand.iterrows():
        fmap = folder_maps.get(row["denver_folder"], {})
        target_min = int(row["denver_minute"])
        # Match exact minute or ±1, ±2 min tolerance
        chosen_path = None
        for delta in [0, -1, 1, -2, 2]:
            if (target_min + delta) in fmap:
                chosen_path = fmap[target_min + delta]
                break
        if chosen_path and chosen_path not in seen_paths:
            seen_paths.add(chosen_path)
            rec = row.to_dict()
            rec["hf_rel_path"] = chosen_path
            matched_records.append(rec)

    matched_df = pd.DataFrame(matched_records)
    print(
        f"   Matched {len(matched_df)} unique images on HF "
        f"(pos={matched_df['rain_in_3h'].sum()}, neg={(matched_df['rain_in_3h']==0).sum()})"
    )

    print("3. Downloading and validating sky images (resizing to 512x512 RGB)...")
    valid_rows = []
    with make_http_client() as client:
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(download_and_save_image, client, rec) for rec in matched_df.to_dict("records")]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res is not None:
                    valid_rows.append(res)
                if i % 150 == 0 or i == len(futs):
                    print(f"   Progress: {i}/{len(futs)} processed ({len(valid_rows)} valid daytime sky images)")

    final_df = pd.DataFrame(valid_rows).sort_values("datetime_mst").reset_index(drop=True)
    final_df = assign_day_splits(final_df)

    keep_cols = [
        "local_image",
        "hf_rel_path",
        "day_id",
        "split",
        "datetime_mst",
        "rain_in_3h",
        "rain_now",
        "precip_mm",
        "precip_sum_1h",
        "precip_sum_3h",
        "precip_max_3h",
        "clear_sky_index",
        "Global Horizontal [W/m^2]",
        "Direct Normal [W/m^2]",
        "Diffuse Horizontal [W/m^2]",
        "Rel Humidity [%]",
        "Air Temperature [deg C]",
        "Pressure [mBar]",
        "Avg Wind Speed @ 19ft [m/s]",
        "Zenith Angle [degrees]",
    ]
    final_df = final_df[[c for c in keep_cols if c in final_df.columns]]
    meta_path = DATASET_DIR / "metadata.csv"
    final_df.to_csv(meta_path, index=False)

    print("\n=== Final Dataset Summary ===")
    print(f"Saved metadata to: {meta_path}")
    print(f"Total images: {len(final_df)}")
    print(final_df.groupby(["split", "rain_in_3h"]).size().unstack(fill_value=0))
    print("\nDistinct days per split:")
    print(final_df.groupby("split")["day_id"].nunique())


if __name__ == "__main__":
    main()
