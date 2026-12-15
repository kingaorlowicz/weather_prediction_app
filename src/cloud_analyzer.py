"""
Cloud Detection, Sky Coverage (%), and Atmospheric Feature Extraction Module.

Works seamlessly on both:
1. All-sky fisheye imagery (e.g., EKO ASI-16 from NREL_Sky_Imagery, Hammond & Korgel 2026)
2. Standard rectangular smartphone sky photos (camera or gallery uploads).
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class CloudAnalysisResult:
    cloud_cover_pct: float
    thick_cloud_pct: float
    thin_cloud_pct: float
    cloud_type_pl: str
    cloud_description_pl: str
    is_fisheye: bool
    sky_valid_pct: float
    features: dict[str, float]
    rgb_image: np.ndarray          # Normalized visualization RGB (H, W, 3) uint8
    sky_mask: np.ndarray           # Boolean mask of valid sky pixels (H, W)
    cloud_mask: np.ndarray         # Boolean mask of detected cloud pixels within sky (H, W)
    thick_cloud_mask: np.ndarray   # Boolean mask of dense/dark cloud pixels (H, W)
    overlay_image: np.ndarray      # Visual segmentation overlay RGB (H, W, 3) uint8
    cnn_crop: Image.Image          # Pure sky rectangular PIL image (224x224 ready) for CNN


def prepare_pil_image(img: Image.Image, max_side: int = 512) -> Image.Image:
    """Fix EXIF mobile camera rotation and resize while preserving aspect ratio."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.BILINEAR)
    return img


def detect_sky_roi(rgb: np.ndarray) -> tuple[np.ndarray, bool, Image.Image]:
    """
    Detect valid sky region and whether the image is an all-sky circular fisheye image
    or a regular smartphone rectangular photograph.
    Returns (sky_mask, is_fisheye, cnn_sky_crop_pil).
    """
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Check 4 outer corners to detect circular all-sky fisheye dome
    ch, cw = max(8, int(0.07 * h)), max(8, int(0.07 * w))
    # Note: top-left in ASI-16 has small white timestamp text on y < 0.03*h, so check slightly below text for TL
    tl = gray[int(0.035 * h) : int(0.035 * h) + ch, :cw].mean()
    tr = gray[:ch, w - cw :].mean()
    bl = gray[h - ch :, :cw].mean()
    br = gray[h - ch :, w - cw :].mean()
    center_brightness = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean()

    aspect_ratio = max(h, w) / max(1, min(h, w))
    sorted_corners = sorted([float(tl), float(tr), float(bl), float(br)])
    # In circular fisheye images, at least 3 of 4 outer corners are dark (<48 and <45% of center sky brightness)
    corners_dark = (sorted_corners[2] < 48.0) and (sorted_corners[2] < 0.45 * center_brightness)
    is_fisheye = bool(aspect_ratio < 1.15 and corners_dark and center_brightness > 28.0)

    if is_fisheye:
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        # Radius 0.82 of half-side avoids black corners, timestamp overlay, and horizon lens rim
        r_max = 0.82 * (min(h, w) / 2.0)
        dist_sq = (yy - cy) ** 2 + (xx - cx) ** 2
        sky_mask = dist_sq <= (r_max ** 2)

        # Inscribed square crop inside the sky dome for CNN (matches rectangular smartphone view!)
        margin_y = int(0.20 * h)
        margin_x = int(0.20 * w)
        crop_arr = rgb[margin_y : h - margin_y, margin_x : w - margin_x]
        cnn_crop = Image.fromarray(crop_arr)
        return sky_mask, True, cnn_crop

    # Standard smartphone photo: start with full image and exclude obvious foreground/ground obstacles
    sky_mask = np.ones((h, w), dtype=bool)
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    # Mask out very dark silhouettes (buildings, trees, window frames)
    very_dark = gray < 26.0
    # Mask out green vegetation in the frame
    vegetation = (g > r * 1.14) & (g > b * 1.10) & (g > 30.0)
    # In lower 40% of photo, also mask out dark/earthy brown ground/roofs
    yy = np.arange(h)[:, None]
    lower_part = yy > int(0.58 * h)
    earthy_ground = lower_part & (r > b * 1.22) & (gray < 135.0)

    obstacle = very_dark | vegetation | earthy_ground
    if (~obstacle).sum() > 0.15 * h * w:
        sky_mask = ~obstacle

    # Crop CNN input to the bounding region of sky (mostly upper/central sky if horizon is at bottom)
    valid_rows = np.where(sky_mask.mean(axis=1) > 0.35)[0]
    if len(valid_rows) >= 32:
        y0, y1 = int(valid_rows[0]), int(valid_rows[-1]) + 1
        if (y1 - y0) >= int(0.35 * h):
            crop_arr = rgb[y0:y1, :]
        else:
            crop_arr = rgb
    else:
        crop_arr = rgb

    cnn_crop = Image.fromarray(crop_arr)
    return sky_mask, False, cnn_crop


def analyze_sky_image(img: Image.Image) -> CloudAnalysisResult:
    """
    Segment clouds, compute sky coverage (%), classify cloud regime,
    and extract physical atmospheric features.
    """
    pil_norm = prepare_pil_image(img, max_side=512)
    rgb = np.asarray(pil_norm, dtype=np.uint8)
    h, w, _ = rgb.shape

    sky_mask, is_fisheye, cnn_crop = detect_sky_roi(rgb)

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    # Normalized Blue-Red Ratio: high in Rayleigh-scattered blue sky, low/near-zero in clouds
    nbrr = (b - r) / (b + r + 1.0)
    rb_ratio = (r + 1.0) / (b + 1.0)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue_deg = hsv[:, :, 0].astype(np.float32) * 2.0  # 0..360
    sat = hsv[:, :, 1].astype(np.float32) / 255.0    # 0..1
    val = hsv[:, :, 2].astype(np.float32) / 255.0    # 0..1

    # Detect compact direct sun glare core surrounded by clear sky so sun disc isn't counted as cloud
    sun_core = (val > 0.96) & (sat < 0.08) & sky_mask
    sun_glare_mask = np.zeros((h, w), dtype=bool)
    if sun_core.any():
        sun_frac = sun_core[sky_mask].mean()
        # Only treat as direct solar disc when compact (< 8% of sky) and clear blue sky exists nearby
        blue_sky_frac = ((nbrr > 0.16) & (sat > 0.24) & sky_mask).sum() / max(1, sky_mask.sum())
        if sun_frac < 0.08 and blue_sky_frac > 0.25:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            dilated_sun = cv2.dilate(sun_core.astype(np.uint8), kernel, iterations=1).astype(bool)
            # Include immediate circumsolar aureole where sky is saturated white next to blue sky
            sun_glare_mask = dilated_sun & (val > 0.88) & sky_mask

    effective_sky = sky_mask & (~sun_glare_mask)
    if effective_sky.sum() < 100:
        effective_sky = sky_mask

    # Physical Cloud Score per pixel:
    # True Rayleigh-scattered clear blue sky (both on all-sky imagers and smartphone cameras)
    # exhibits NBRR > 0.22-0.24 and HSV saturation > 0.34-0.44, whereas white/gray/slate storm clouds
    # stay below NBRR ~0.20 and saturation ~0.34 even under cool auto-white-balance.
    is_blue_hue = (hue_deg >= 182.0) & (hue_deg <= 255.0)
    clear_sky_pixel = (
        (nbrr > 0.24)
        | (is_blue_hue & (nbrr > 0.20) & (sat > 0.34) & (val > 0.35))
        | (is_blue_hue & (sat > 0.44) & (val > 0.42))
    )

    raw_cloud = (~clear_sky_pixel) & effective_sky

    # Light morphological smoothing to remove single-pixel sensor noise
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cloud_u8 = cv2.morphologyEx(raw_cloud.astype(np.uint8), cv2.MORPH_OPEN, k_small)
    cloud_u8 = cv2.morphologyEx(cloud_u8, cv2.MORPH_CLOSE, k_small)
    cloud_mask = cloud_u8.astype(bool) & effective_sky

    sky_count = max(1, int(effective_sky.sum()))
    cloud_count = int(cloud_mask.sum())
    cloud_cover_pct = float(np.clip(100.0 * cloud_count / sky_count, 0.0, 100.0))

    # Separate optically thick / dark moisture-laden clouds vs bright / thin clouds
    thick_cloud_mask = cloud_mask & ((val < 0.70) | ((val < 0.80) & (sat < 0.24) & (nbrr < 0.16)))
    thick_cloud_pct = float(np.clip(100.0 * thick_cloud_mask.sum() / sky_count, 0.0, cloud_cover_pct))
    thin_cloud_pct = float(max(0.0, cloud_cover_pct - thick_cloud_pct))

    # Spatial texture & structure metrics inside the sky dome
    gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    sobel_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    lap = np.abs(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3))

    # Connected cloud components / fragmentation metric
    num_labels, _ = cv2.connectedComponents(cloud_mask.astype(np.uint8))
    cloud_patches = max(0, num_labels - 1)

    nbrr_sky = nbrr[effective_sky]
    rb_sky = rb_ratio[effective_sky]
    val_sky = val[effective_sky]
    sat_sky = sat[effective_sky]
    grad_sky = grad_mag[effective_sky]
    lap_sky = lap[effective_sky]

    if cloud_count > 20:
        val_cloud_mean = float(val[cloud_mask].mean())
        val_cloud_p25 = float(np.percentile(val[cloud_mask], 25))
        sat_cloud_mean = float(sat[cloud_mask].mean())
        nbrr_cloud_mean = float(nbrr[cloud_mask].mean())
    else:
        val_cloud_mean = float(val_sky.mean())
        val_cloud_p25 = float(np.percentile(val_sky, 25))
        sat_cloud_mean = float(sat_sky.mean())
        nbrr_cloud_mean = float(nbrr_sky.mean())

    # Vertical / radial uniformity (top half vs bottom half of valid sky)
    ys, _ = np.where(effective_sky)
    y_mid = np.median(ys) if len(ys) > 0 else h / 2.0
    top_sky = effective_sky & (np.arange(h)[:, None] <= y_mid)
    bot_sky = effective_sky & (np.arange(h)[:, None] > y_mid)
    top_val = float(val[top_sky].mean()) if top_sky.any() else float(val_sky.mean())
    bot_val = float(val[bot_sky].mean()) if bot_sky.any() else float(val_sky.mean())

    features = {
        "cloud_cover_pct": cloud_cover_pct / 100.0,
        "thick_cloud_pct": thick_cloud_pct / 100.0,
        "thin_cloud_pct": thin_cloud_pct / 100.0,
        "thick_to_total_cloud_ratio": (thick_cloud_pct / (cloud_cover_pct + 1.0)),
        "nbrr_mean": float(nbrr_sky.mean()),
        "nbrr_std": float(nbrr_sky.std()),
        "nbrr_p10": float(np.percentile(nbrr_sky, 10)),
        "nbrr_p50": float(np.percentile(nbrr_sky, 50)),
        "nbrr_p90": float(np.percentile(nbrr_sky, 90)),
        "rb_mean": float(rb_sky.mean()),
        "rb_p90": float(np.percentile(rb_sky, 90)),
        "val_mean": float(val_sky.mean()),
        "val_std": float(val_sky.std()),
        "val_p10": float(np.percentile(val_sky, 10)),
        "val_p50": float(np.percentile(val_sky, 50)),
        "val_p90": float(np.percentile(val_sky, 90)),
        "val_dynamic_range": float(np.percentile(val_sky, 90) - np.percentile(val_sky, 10)),
        "sat_mean": float(sat_sky.mean()),
        "sat_std": float(sat_sky.std()),
        "sat_p90": float(np.percentile(sat_sky, 90)),
        "val_cloud_mean": val_cloud_mean,
        "val_cloud_p25": val_cloud_p25,
        "sat_cloud_mean": sat_cloud_mean,
        "nbrr_cloud_mean": nbrr_cloud_mean,
        "grad_mean": float(grad_sky.mean()),
        "grad_p90": float(np.percentile(grad_sky, 90)),
        "lap_mean": float(lap_sky.mean()),
        "cloud_patches_norm": float(min(cloud_patches, 50) / 50.0),
        "top_bot_val_diff": top_val - bot_val,
    }

    cloud_type_pl, cloud_desc_pl = classify_cloud_regime(
        cloud_cover_pct=cloud_cover_pct,
        thick_cloud_pct=thick_cloud_pct,
        val_cloud_mean=val_cloud_mean,
        grad_mean=features["grad_mean"],
    )

    overlay = build_segmentation_overlay(rgb, sky_mask, cloud_mask, thick_cloud_mask)
    sky_valid_pct = float(100.0 * sky_mask.sum() / (h * w))

    return CloudAnalysisResult(
        cloud_cover_pct=round(cloud_cover_pct, 1),
        thick_cloud_pct=round(thick_cloud_pct, 1),
        thin_cloud_pct=round(thin_cloud_pct, 1),
        cloud_type_pl=cloud_type_pl,
        cloud_description_pl=cloud_desc_pl,
        is_fisheye=is_fisheye,
        sky_valid_pct=round(sky_valid_pct, 1),
        features=features,
        rgb_image=rgb,
        sky_mask=sky_mask,
        cloud_mask=cloud_mask,
        thick_cloud_mask=thick_cloud_mask,
        overlay_image=overlay,
        cnn_crop=cnn_crop,
    )


def classify_cloud_regime(
    cloud_cover_pct: float,
    thick_cloud_pct: float,
    val_cloud_mean: float,
    grad_mean: float,
) -> tuple[str, str]:
    """Classify dominant sky & cloud regime in Polish for clear meteorological interpretation."""
    if cloud_cover_pct < 10.0:
        return (
            "Bezchmurnie (Czyste niebo)",
            "Dominuje silne rozpraszanie Rayleigha (błękit nieba), brak istotnych formacji chmurowych.",
        )
    if cloud_cover_pct < 38.0:
        if grad_mean > 0.025:
            return (
                "Cumulus / Cirrus (Zachmurzenie małe)",
                "Rozproszone chmury dobrej pogody o wyraźnych konturach i wysokiej przepuszczalności światła.",
            )
        return (
            "Cirrus / Cirrostratus (Cienkie chmury wysokie)",
            "Niewielkie pokrycie nieba cienką warstwą chmur piętra wysokiego.",
        )
    if cloud_cover_pct < 75.0:
        if thick_cloud_pct > 30.0 and val_cloud_mean < 0.60:
            return (
                "Stratocumulus / Cumulus congestus",
                "Umiarkowane lub duże zachmurzenie z ciemniejszymi podstawami chmur kłębiasto-warstwowych.",
            )
        return (
            "Altocumulus / Stratocumulus (Zachmurzenie umiarkowane)",
            "Częściowe pokrycie nieba ławicami chmur piętra średniego lub niskiego z przejaśnieniami.",
        )
    # High cloud cover >= 75%
    if thick_cloud_pct >= 50.0 and val_cloud_mean < 0.58:
        return (
            "Nimbostratus / Cumulonimbus (Gęste chmury opadowe)",
            "Ciemna, optycznie gruba warstwa chmur silnie tłumiąca promieniowanie słoneczne — podwyższone ryzyko opadów.",
        )
    if thick_cloud_pct >= 35.0:
        return (
            "Stratus / Nimbostratus (Zachmurzenie całkowite gęste)",
            "Jednolita, niska szara powłoka chmur warstwowych obejmująca niemal całe niebo.",
        )
    return (
        "Altostratus / Cirrostratus (Zachmurzenie duże jasne)",
        "Rozległa, lecz stosunkowo jasna warstwa chmur przepuszczająca rozproszone światło słoneczne.",
    )


def build_segmentation_overlay(
    rgb: np.ndarray,
    sky_mask: np.ndarray,
    cloud_mask: np.ndarray,
    thick_cloud_mask: np.ndarray,
) -> np.ndarray:
    """
    Create an intuitive color-coded overlay:
    - Clear sky: subtle cyan-blue tint
    - Thin / bright clouds: warm amber/gold highlight
    - Thick / dark rain-bearing clouds: coral/magenta-red highlight
    - Non-sky border / obstacles: dimmed
    """
    out = rgb.astype(np.float32).copy()

    # Dim non-sky areas (fisheye corners or ground obstacles)
    non_sky = ~sky_mask
    out[non_sky] = out[non_sky] * 0.30

    # Clear sky pixels
    clear_sky = sky_mask & (~cloud_mask)
    out[clear_sky] = 0.78 * out[clear_sky] + 0.22 * np.array([30.0, 160.0, 255.0], dtype=np.float32)

    # Thin / bright clouds
    thin_cloud = cloud_mask & (~thick_cloud_mask)
    out[thin_cloud] = 0.62 * out[thin_cloud] + 0.38 * np.array([255.0, 200.0, 55.0], dtype=np.float32)

    # Thick / dark clouds
    out[thick_cloud_mask] = 0.58 * out[thick_cloud_mask] + 0.42 * np.array([245.0, 75.0, 95.0], dtype=np.float32)

    # Draw subtle sky ROI contour
    contours, _ = cv2.findContours(sky_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    cv2.drawContours(out_u8, contours, -1, (120, 220, 255), thickness=2)
    return out_u8
