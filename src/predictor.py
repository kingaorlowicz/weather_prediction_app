"""
3-Hour Rain Prediction Engine from Sky Imagery.

Combines:
1. Pretrained MobileNetV3-Small CNN visual embeddings extracted on the pure sky region (224x224)
2. 29 Physical Atmospheric & Cloud Segmentation features (NBRR, cloud cover %, thick dark cloud %,
   luminance quantiles, saturation, and spatial texture gradients).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

from src.cloud_analyzer import CloudAnalysisResult, analyze_sky_image

MODELS_DIR = Path("models")
BACKBONE_WEIGHTS_PATH = MODELS_DIR / "mobilenet_v3_small_backbone.pt"
MODEL_BUNDLE_PATH = MODELS_DIR / "rain_predictor_3h.joblib"


@dataclass
class WeatherPredictionResult:
    rain_probability_pct: float
    will_rain_3h: bool
    risk_level_pl: str
    summary_pl: str
    decision_threshold_pct: float
    cloud_analysis: CloudAnalysisResult


class SkyCNNExtractor:
    """Extracts 576-dimensional deep visual embeddings from sky crops using MobileNetV3-Small."""

    def __init__(self, weights_path: Path = BACKBONE_WEIGHTS_PATH):
        self.device = torch.device("cpu")
        net = models.mobilenet_v3_small(weights=None)
        if weights_path.exists():
            state = torch.load(weights_path, map_location=self.device, weights_only=True)
            net.load_state_dict(state)
        else:
            # Download default ImageNet weights once and cache locally for offline inference
            net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), weights_path)

        net.classifier = nn.Identity()
        net.eval()
        self.net = net.to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def extract(self, pil_crop: Image.Image) -> np.ndarray:
        tensor = self.transform(pil_crop.convert("RGB")).unsqueeze(0).to(self.device)
        emb = self.net(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        return emb

    @torch.inference_mode()
    def extract_batch(self, pil_crops: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        all_embs = []
        for i in range(0, len(pil_crops), batch_size):
            batch = torch.stack([self.transform(im.convert("RGB")) for im in pil_crops[i : i + batch_size]]).to(
                self.device
            )
            emb = self.net(batch).cpu().numpy().astype(np.float32)
            all_embs.append(emb)
        return np.vstack(all_embs)


class SkyRainPredictor:
    """End-to-end inference wrapper for Streamlit mobile app and CLI evaluation."""

    def __init__(
        self,
        bundle_path: Path = MODEL_BUNDLE_PATH,
        backbone_path: Path = BACKBONE_WEIGHTS_PATH,
    ):
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Brak wytrenowanego modelu w {bundle_path}. Uruchom najpierw: python scripts/train_model.py"
            )
        self.bundle = joblib.load(bundle_path)
        self.cnn = SkyCNNExtractor(weights_path=backbone_path)
        self.phys_feature_names: list[str] = self.bundle["phys_feature_names"]
        self.threshold: float = float(self.bundle.get("threshold", 0.45))

    def build_feature_vector(self, cloud_res: CloudAnalysisResult) -> tuple[np.ndarray, np.ndarray]:
        phys_vec = np.array([cloud_res.features[k] for k in self.phys_feature_names], dtype=np.float32)
        cnn_vec = self.cnn.extract(cloud_res.cnn_crop)
        return phys_vec, cnn_vec

    def predict_image(self, img: Image.Image) -> WeatherPredictionResult:
        cloud_res = analyze_sky_image(img)
        phys_vec, cnn_vec = self.build_feature_vector(cloud_res)

        phys_scaled = self.bundle["phys_scaler"].transform(phys_vec.reshape(1, -1))
        cnn_scaled = self.bundle["cnn_scaler"].transform(cnn_vec.reshape(1, -1))
        cnn_pca = self.bundle["cnn_pca"].transform(cnn_scaled)
        X = np.hstack([phys_scaled, cnn_pca])

        raw_prob = float(self.bundle["classifier"].predict_proba(X)[0, 1])

        # Monotonic Bayes prior-odds calibration so the learned optimal threshold maps intuitively to 50.0%
        p_c = float(np.clip(raw_prob, 1e-4, 1.0 - 1e-4))
        t_c = float(np.clip(self.threshold, 0.05, 0.95))
        cal_prob = (p_c / t_c) / ((p_c / t_c) + (1.0 - p_c) / (1.0 - t_c))

        # Meteorological boundary calibration: completely cloudless deep-blue skies (<3% clouds)
        # have negligible immediate 3-hour precipitation probability
        if cloud_res.cloud_cover_pct < 3.0 and cloud_res.thick_cloud_pct < 0.5:
            prob = min(cal_prob, 0.05)
        elif cloud_res.cloud_cover_pct < 8.0 and cloud_res.thick_cloud_pct < 1.5:
            prob = 0.65 * cal_prob
        else:
            prob = cal_prob

        prob_pct = round(float(np.clip(prob * 100.0, 0.5, 99.5)), 1)
        thresh_pct = 50.0
        will_rain = prob >= 0.50

        if prob_pct < 25.0:
            risk = "Niskie ryzyko opadów"
            summary = "Brak oznak deszczu w najbliższych 3 godzinach — dominują pogodne warunki atmosferyczne."
        elif prob_pct < thresh_pct:
            risk = "Umiarkowanie niskie ryzyko"
            summary = "Niebo częściowo zachmurzone, jednak prawdopodobieństwo opadów w ciągu 3h pozostaje poniżej progu alarmowego."
        elif prob_pct < 70.0:
            risk = "Podwyższone ryzyko deszczu"
            summary = "Widoczne gęstsze struktury chmurowe — możliwe opady deszczu w perspektywie najbliższych 3 godzin."
        else:
            risk = "Wysokie prawdopodobieństwo deszczu"
            summary = "Optycznie gruba, ciemna powłoka chmur opadowych — wysokie ryzyko wystąpienia opadów w ciągu 3 godzin."

        return WeatherPredictionResult(
            rain_probability_pct=prob_pct,
            will_rain_3h=will_rain,
            risk_level_pl=risk,
            summary_pl=summary,
            decision_threshold_pct=thresh_pct,
            cloud_analysis=cloud_res,
        )
