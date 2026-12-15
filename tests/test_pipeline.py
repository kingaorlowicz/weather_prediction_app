"""End-to-end verification tests for cloud segmentation, smartphone photo handling, and 3h rain prediction."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cloud_analyzer import analyze_sky_image
from src.predictor import SkyRainPredictor


def make_smartphone_clear_sky(w: int = 480, h: int = 640) -> Image.Image:
    """Simulate a portrait smartphone photo of a clear blue sky with dark building silhouette at bottom."""
    yy = np.linspace(0, 1, h)[:, None]
    r = np.clip(55 + 65 * yy, 0, 255)
    g = np.clip(135 + 65 * yy, 0, 255)
    b = np.clip(235 + 15 * yy, 0, 255)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = r.astype(np.uint8)
    arr[:, :, 1] = g.astype(np.uint8)
    arr[:, :, 2] = b.astype(np.uint8)
    # Dark building silhouette in bottom 12%
    arr[int(0.88 * h) :, :, :] = 14
    return Image.fromarray(arr)


def make_smartphone_storm_sky(w: int = 480, h: int = 640) -> Image.Image:
    """Simulate a portrait smartphone photo of dense dark gray storm clouds."""
    rng = np.random.default_rng(7)
    yy = np.linspace(0, 1, h)[:, None]
    xx = np.linspace(0, 1, w)[None, :]
    wave = 18.0 * np.sin(5.0 * xx) * np.cos(4.0 * yy) + rng.normal(0, 4.0, (h, w))
    base = np.clip(102.0 - 20.0 * yy + wave, 55, 145)
    arr = np.stack([base * 0.96, base * 0.99, base * 1.04], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def main():
    predictor = SkyRainPredictor()

    # 1. Smartphone portrait clear blue sky + bottom building obstacle
    clear_phone = make_smartphone_clear_sky()
    res_clear = predictor.predict_image(clear_phone)
    assert not res_clear.cloud_analysis.is_fisheye, "Portrait smartphone image should not be flagged as fisheye"
    assert res_clear.cloud_analysis.cloud_cover_pct < 5.0, f"Expected <5% clouds, got {res_clear.cloud_analysis.cloud_cover_pct}"
    assert not res_clear.will_rain_3h, f"Clear sky should not predict rain (got {res_clear.rain_probability_pct}%)"
    print(
        f"[PASS] Smartphone Clear Sky -> cover={res_clear.cloud_analysis.cloud_cover_pct}%, "
        f"rain_3h={res_clear.rain_probability_pct}%, type='{res_clear.cloud_analysis.cloud_type_pl}'"
    )

    # 2. Smartphone portrait dark storm sky
    storm_phone = make_smartphone_storm_sky()
    res_storm = predictor.predict_image(storm_phone)
    assert not res_storm.cloud_analysis.is_fisheye
    assert res_storm.cloud_analysis.cloud_cover_pct > 90.0
    assert res_storm.rain_probability_pct > res_clear.rain_probability_pct + 25.0
    print(
        f"[PASS] Smartphone Storm Sky -> cover={res_storm.cloud_analysis.cloud_cover_pct}%, "
        f"thick={res_storm.cloud_analysis.thick_cloud_pct}%, rain_3h={res_storm.rain_probability_pct}%, "
        f"type='{res_storm.cloud_analysis.cloud_type_pl}'"
    )

    # 3. Real NREL showcase test images
    manifest_p = Path("data/dataset/showcase/manifest.json")
    assert manifest_p.exists(), "Showcase manifest missing"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(manifest) >= 4, f"Expected >=4 showcase images, got {len(manifest)}"
    for item in manifest:
        im = Image.open(Path("data/dataset/showcase") / item["file"])
        pred = predictor.predict_image(im)
        print(
            f"[SHOWCASE] {item['file']:32s} | GT_rain_3h={item['ground_truth_rain_3h']} "
            f"| Pred={pred.rain_probability_pct:5.1f}% ({'RAIN' if pred.will_rain_3h else 'DRY ':4s}) "
            f"| Cloud={pred.cloud_analysis.cloud_cover_pct:5.1f}%"
        )

    print("\nAll pipeline tests passed successfully!")


if __name__ == "__main__":
    main()
