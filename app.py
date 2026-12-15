"""
SkyRain AI — Mobilna aplikacja webowa (Streamlit) do predykcji opadów deszczu w horyzoncie 3h
oraz rozpoznawania chmur i stopnia pokrycia nieba (%) na podstawie zdjęcia nieba.

Dane treningowe:
Hammond & Korgel (2026), Journal of Data-centric Machine Learning Research
Dataset: https://huggingface.co/datasets/knl2366/NREL_Sky_Imagery
"""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
import streamlit as st

from src.predictor import MODEL_BUNDLE_PATH, MODELS_DIR, SkyRainPredictor, WeatherPredictionResult

SHOWCASE_DIR = Path("data/dataset/showcase")
REPORTS_DIR = Path("reports")

st.set_page_config(
    page_title="SkyRain AI — Predykcja Deszczu 3h",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def inject_mobile_css():
    st.markdown(
        """
        <style>
        /* Mobile-first container layout */
        .block-container {
            max-width: 620px !important;
            padding-top: 1.4rem !important;
            padding-bottom: 3rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .hero-card {
            background: linear-gradient(135deg, #0f1f38 0%, #172d4f 55%, #102a45 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 20px;
            padding: 1.2rem 1.25rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.16);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.18rem 0.65rem;
            margin-bottom: 0.45rem;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #f8fafc;
            margin: 0 0 0.3rem 0;
            line-height: 1.25;
        }
        .hero-sub {
            font-size: 0.9rem;
            color: #cbd5e1;
            margin: 0;
            line-height: 1.45;
        }
        .pred-card-rain {
            background: linear-gradient(135deg, rgba(225, 29, 72, 0.20) 0%, rgba(30, 41, 59, 0.95) 100%);
            border: 1.5px solid rgba(244, 63, 94, 0.55);
            border-radius: 20px;
            padding: 1.25rem;
            margin: 0.9rem 0;
            box-shadow: 0 8px 24px rgba(244, 63, 94, 0.15);
        }
        .pred-card-dry {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.20) 0%, rgba(30, 41, 59, 0.95) 100%);
            border: 1.5px solid rgba(52, 211, 153, 0.55);
            border-radius: 20px;
            padding: 1.25rem;
            margin: 0.9rem 0;
            box-shadow: 0 8px 24px rgba(16, 185, 129, 0.14);
        }
        .pred-verdict {
            font-size: 1.38rem;
            font-weight: 800;
            margin-bottom: 0.25rem;
        }
        .pred-summary {
            font-size: 0.92rem;
            color: #cbd5e1;
            margin-top: 0.45rem;
            line-height: 1.45;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.75rem;
            margin: 0.85rem 0;
        }
        .metric-box {
            background: #131e32;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 16px;
            padding: 0.95rem 1rem;
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #94a3b8;
            font-weight: 600;
        }
        .metric-val {
            font-size: 1.75rem;
            font-weight: 800;
            color: #f8fafc;
            margin: 0.15rem 0;
        }
        .metric-hint {
            font-size: 0.78rem;
            color: #94a3b8;
        }
        .bar-wrap {
            width: 100%;
            height: 11px;
            background: rgba(148, 163, 184, 0.18);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.45rem;
        }
        .bar-fill-rain {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #38bdf8 0%, #f59e0b 55%, #f43f5e 100%);
        }
        .bar-fill-cloud {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #38bdf8 0%, #a78bfa 100%);
        }
        .cloud-card {
            background: #131e32;
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.9rem;
        }
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            font-size: 0.8rem;
            color: #cbd5e1;
            margin-top: 0.45rem;
        }
        .dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 5px;
        }
        /* Touch-friendly tabs & buttons on smartphones */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            padding-top: 0.6rem !important;
            padding-bottom: 0.6rem !important;
        }
        .stButton > button {
            border-radius: 12px !important;
            min-height: 44px !important;
            font-weight: 600 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_predictor() -> SkyRainPredictor:
    return SkyRainPredictor(bundle_path=MODEL_BUNDLE_PATH)


def load_showcase_manifest() -> list[dict]:
    manifest_path = SHOWCASE_DIR / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return []


def load_training_metrics() -> dict | None:
    m_path = MODELS_DIR / "metrics.json"
    if m_path.exists():
        return json.loads(m_path.read_text(encoding="utf-8"))
    return None


def render_prediction(res: WeatherPredictionResult, ground_truth: dict | None = None):
    ca = res.cloud_analysis
    verdict_cls = "pred-card-rain" if res.will_rain_3h else "pred-card-dry"
    verdict_text = "PROGNOZA (3h): BĘDZIE PADAĆ" if res.will_rain_3h else "PROGNOZA (3h): BRAK DESZCZU"
    verdict_color = "#fda4af" if res.will_rain_3h else "#6ee7b7"

    st.markdown(
        f"""
        <div class="{verdict_cls}">
            <div style="font-size:0.8rem; font-weight:700; color:{verdict_color}; letter-spacing:0.04em;">
                {res.risk_level_pl.upper()} • HORYZONT 3 GODZIN
            </div>
            <div class="pred-verdict" style="color:#f8fafc;">
                {verdict_text}
            </div>
            <div style="font-size:1.05rem; font-weight:700; color:{verdict_color}; margin-top:0.2rem;">
                Prawdopodobieństwo deszczu (za 3h): {res.rain_probability_pct:.1f}%
            </div>
            <div class="pred-summary">{res.summary_pl}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Primary KPI cards: % Rain Probability in 3h & % Sky Cloud Cover
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-box">
                <div class="metric-label">Prawdopodobieństwo deszczu (3h)</div>
                <div class="metric-val">{res.rain_probability_pct:.1f}%</div>
                <div class="bar-wrap">
                    <div class="bar-fill-rain" style="width: {min(100.0, res.rain_probability_pct):.1f}%;"></div>
                </div>
                <div class="metric-hint" style="margin-top:0.4rem;">
                    Próg decyzyjny modelu: {res.decision_threshold_pct:.0f}%
                </div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Pokrycie nieba chmurami</div>
                <div class="metric-val">{ca.cloud_cover_pct:.1f}%</div>
                <div class="bar-wrap">
                    <div class="bar-fill-cloud" style="width: {min(100.0, ca.cloud_cover_pct):.1f}%;"></div>
                </div>
                <div class="metric-hint" style="margin-top:0.4rem;">
                    Gęste/ciemne: {ca.thick_cloud_pct:.1f}% • Jasne: {ca.thin_cloud_pct:.1f}%
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Cloud classification card
    mode_badge = "Kamera All-Sky (rybie oko)" if ca.is_fisheye else "Zdjęcie ze smartfona / standardowe"
    st.markdown(
        f"""
        <div class="cloud-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">
                <span style="font-size:0.78rem; color:#7dd3fc; font-weight:700; text-transform:uppercase;">
                    Rozpoznany typ zachmurzenia
                </span>
                <span style="font-size:0.74rem; color:#94a3b8; background:rgba(148,163,184,0.14); padding:0.15rem 0.55rem; border-radius:999px;">
                    {mode_badge}
                </span>
            </div>
            <div style="font-size:1.08rem; font-weight:700; color:#f8fafc; margin:0.3rem 0 0.2rem 0;">
                {ca.cloud_type_pl}
            </div>
            <div style="font-size:0.88rem; color:#cbd5e1; line-height:1.4;">
                {ca.cloud_description_pl}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if ground_truth is not None:
        gt_rain = bool(ground_truth.get("ground_truth_rain_3h", 0))
        gt_label = "TAK — wystąpił opad w ciągu 3h" if gt_rain else "NIE — brak opadów w ciągu 3h"
        st.info(
            f"**Pomiar referencyjny stacji NREL BMS ({ground_truth.get('date_mst', '')} MST):** "
            f"{gt_label} (`opad 3h = {ground_truth.get('precip_sum_3h_mm', 0):.3f} mm`, "
            f"`Clear Sky Index = {ground_truth.get('clear_sky_index', 0):.2f}`)."
        )

    # Side-by-side Original vs Cloud Detection Overlay
    st.markdown("##### Wizualizacja detekcji i segmentacji chmur")
    col1, col2 = st.columns(2)
    with col1:
        st.image(ca.rgb_image, caption="Analizowane zdjęcie nieba", use_container_width=True)
    with col2:
        st.image(ca.overlay_image, caption=f"Maska chmur ({ca.cloud_cover_pct:.1f}% nieba)", use_container_width=True)

    st.markdown(
        """
        <div class="legend-row">
            <span><span class="dot" style="background:#1ea0ff;"></span>Czyste niebo (błękit)</span>
            <span><span class="dot" style="background:#ffc837;"></span>Chmury jasne / cienkie</span>
            <span><span class="dot" style="background:#f54b5f;"></span>Chmury gęste / ciemne (opadowe)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_academic_section():
    metrics_data = load_training_metrics()
    with st.expander("O modelu, zbiorze NREL_Sky_Imagery i wynikach ewaluacji (projekt SIWSI)"):
        st.markdown(
            """
            **Źródło danych:**
            *Hammond, J. E., & Korgel, B. A. (2026). A Minute-Resolution Sky Imagery Dataset from NREL's Solar Radiation Research Laboratory for Intra-Hour Solar Irradiance Forecasting. Journal of Data-centric Machine Learning Research.*
            Repozytorium: [huggingface.co/datasets/knl2366/NREL_Sky_Imagery](https://huggingface.co/datasets/knl2366/NREL_Sky_Imagery)

            **Metodyka i podejście Data-Centric ML:**
            1. **Synchronizacja i kontrola jakości (QC):** Wyrównano znaczniki czasu stacji meteo NREL BMS (`MST = UTC-7`) z nazwami plików obrazów (`America/Denver` z czasem letnim DST) oraz odfiltrowano szum czujnika optycznego (`< 0.004 mm`) i topnienie śniegu w deszczomierzu w dni bezchmurne.
            2. **Segmentacja fizyczna chmur:** Wykorzystano znormalizowany indeks błękitu-czerwieni $\\text{NBRR} = \\frac{B - R}{B + R}$ (rozpraszanie Rayleigha vs rozpraszanie Mie na kroplach chmurowych) oraz analizę nasycenia i luminancji HSV do wyznaczenia **% pokrycia nieba** i udziału chmur optycznie grubych.
            3. **Model hybrydowy (Deep CNN + cechy atmosferyczne):** Połączono głębokie reprezentacje wizualne sieci **MobileNetV3-Small** (wycięte z czystego wycinka nieba, dzięki czemu model działa zarówno na zdjęciach ze smartfona, jak i kamer all-sky) z 29 cechami fizycznymi chmur w skalibrowanym zespole klasyfikatorów (*Soft-Voting Ensemble*).
            4. **Podział bez wycieku czasowego:** Zbiory *Train / Val / Test* rozdzielono rygorystycznie **po pełnych dniach kalendarzowych**.
            """
        )

        if metrics_data:
            dep_name = metrics_data.get("deployed_model", "")
            comp = metrics_data.get("models_comparison", {})
            if dep_name in comp:
                tm = comp[dep_name]["test"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Test ROC-AUC", f"{tm['roc_auc']:.3f}")
                c2.metric("Test PR-AUC", f"{tm['pr_auc']:.3f}")
                c3.metric("Test F1-Score", f"{tm['f1']:.3f}")
                c4.metric("Dokładność", f"{tm['accuracy']*100:.1f}%")

            st.caption(
                f"Zbiór lokalny: {metrics_data.get('total_images', 0)} zdjęć z {metrics_data.get('distinct_days', 0)} dni • "
                f"Korelacja wykrytego zachmurzenia z pyranometrem NREL Clear Sky Index: "
                f"r = {metrics_data.get('cloud_vs_clear_sky_index_corr', 0):.2f}"
            )

        for fig_name, cap in [
            ("roc_pr_curves.png", "Porównanie krzywych ROC i Precision-Recall na nieznanych dniach testowych"),
            ("confusion_matrix.png", "Macierz pomyłek na zbiorze testowym (horyzont 3h)"),
            ("feature_importance.png", "Najważniejsze cechy predykcyjne (cechy chmur + składowe MobileNetV3)"),
            ("cloud_vs_irradiance.png", "Walidacja detekcji pokrycia nieba względem pomiarów pyranometru NREL"),
        ]:
            fp = REPORTS_DIR / fig_name
            if fp.exists():
                st.image(str(fp), caption=cap, use_container_width=True)


def main():
    inject_mobile_css()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">MOBILE WEB AI • NREL SKY IMAGERY (2026)</div>
            <h1 class="hero-title">SkyRain AI — Pogoda ze zdjęcia nieba</h1>
            <p class="hero-sub">
                Zrób zdjęcie nieba telefonem lub wgraj obraz z galerii, aby obliczyć
                <b>% pokrycia nieba chmurami</b>, rozpoznać typ zachmurzenia i przewidzieć
                <b>prawdopodobieństwo deszczu za 3 godziny</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_BUNDLE_PATH.exists():
        st.error("Nie znaleziono wytrenowanego modelu. Uruchom w terminalu: `python scripts/train_model.py`")
        return

    predictor = load_predictor()

    tab_gallery, tab_camera, tab_demo = st.tabs(
        ["Wgraj z galerii", "Zrób zdjęcie", "Przykłady NREL"]
    )

    selected_image: Image.Image | None = None
    ground_truth_info: dict | None = None

    with tab_gallery:
        st.caption(
            "Na telefonie przycisk poniżej pozwala zarówno **wybrać zdjęcie z galerii**, "
            "jak i bezpośrednio **zrobić nowe zdjęcie aparatem systemowym**."
        )
        uploaded = st.file_uploader(
            "Wybierz zdjęcie nieba (JPG / PNG / WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            selected_image = Image.open(uploaded)

    with tab_camera:
        st.caption("Skieruj aparat telefonu w górę na niebo (unikaj bezpośredniego celowania w tarczę słońca).")
        cam_photo = st.camera_input("Aparat na żywo")
        if cam_photo is not None:
            selected_image = Image.open(cam_photo)
            ground_truth_info = None

    with tab_demo:
        manifest = load_showcase_manifest()
        if manifest:
            st.caption("Wybierz rzeczywiste zdjęcie testowe ze zbioru **Hammond & Korgel (2026) NREL_Sky_Imagery**:")
            options = {item["title_pl"]: item for item in manifest}
            choice_label = st.selectbox("Scenariusz pogodowy (zbiór testowy/walidacyjny):", list(options.keys()))
            run_demo = st.button("Analizuj wybrane zdjęcie NREL", use_container_width=True, type="primary")
            if run_demo or (selected_image is None and st.session_state.get("auto_demo_shown") is None):
                st.session_state["auto_demo_shown"] = True
                chosen = options[choice_label]
                img_p = SHOWCASE_DIR / chosen["file"]
                if img_p.exists():
                    selected_image = Image.open(img_p)
                    ground_truth_info = chosen
        else:
            st.info("Brak wygenerowanych przykładów pokazowych.")

    if selected_image is not None:
        with st.spinner("Analizuję struktury chmur i szacuję ryzyko opadów za 3h..."):
            prediction = predictor.predict_image(selected_image)
        render_prediction(prediction, ground_truth=ground_truth_info)

    st.divider()
    render_academic_section()


if __name__ == "__main__":
    main()
