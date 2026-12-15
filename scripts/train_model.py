"""
Train and Evaluate the 3-Hour Rain Prediction Model on NREL_Sky_Imagery (Hammond & Korgel, 2026).

Pipeline:
1. Extract 29 physical cloud/atmospheric CV features + 576-dim MobileNetV3-Small CNN embeddings
   from pure sky crops (free of fisheye border artifacts so the model generalizes to smartphone photos).
2. Train and compare multiple baselines (Physical-only, CNN-only, Tree-based, and Hybrid Ensemble)
   using strict day-level Train / Validation / Test splits (zero temporal leakage).
3. Optimize probability threshold on Validation days, evaluate on held-out Test days,
   export model artifacts (`models/rain_predictor_3h.joblib`, `models/metrics.json`),
   curate showcase test samples, and save evaluation figures to `reports/`.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cloud_analyzer import analyze_sky_image
from src.predictor import BACKBONE_WEIGHTS_PATH, MODEL_BUNDLE_PATH, MODELS_DIR, SkyCNNExtractor

DATASET_META = Path("data/dataset/metadata.csv")
SHOWCASE_DIR = Path("data/dataset/showcase")
REPORTS_DIR = Path("reports")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def calibrate_odds(probs: np.ndarray, raw_threshold: float) -> np.ndarray:
    """Monotonic Bayes prior-odds calibration mapping raw_threshold -> 0.50 (50%)."""
    p = np.clip(probs, 1e-4, 1.0 - 1e-4)
    t = float(np.clip(raw_threshold, 0.05, 0.95))
    num = p / t
    den = num + (1.0 - p) / (1.0 - t)
    return num / den


def find_best_threshold(y_val: np.ndarray, prob_val: np.ndarray) -> float:
    best_t, best_score = 0.40, -1.0
    for t in np.linspace(0.32, 0.65, 67):
        preds = (prob_val >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        bacc = balanced_accuracy_score(y_val, preds)
        score = 0.50 * f1 + 0.50 * bacc
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 3)


def generate_plots(
    df: pd.DataFrame,
    y_test: np.ndarray,
    model_test_probs: dict[str, np.ndarray],
    best_name: str,
    threshold: float,
    phys_names: list[str],
    rf_importances: np.ndarray,
):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. ROC & PR Curves across models
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=160)
    colors = ["#64748b", "#3b82f6", "#f59e0b", "#10b981"]
    for (name, probs), col in zip(model_test_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        lw = 2.8 if name == best_name else 1.7
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=col, linewidth=lw)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, label=f"{name} (AP = {ap_val:.3f})", color=col, linewidth=lw)

    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
    axes[0].set_title("Krzywa ROC — Predykcja opadów za 3h (Test Days)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specyficzność)")
    axes[0].set_ylabel("True Positive Rate (Czułość)")
    axes[0].legend(loc="lower right", fontsize=9)

    axes[1].set_title("Krzywa Precision-Recall — Zbiór testowy", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall (Czułość)")
    axes[1].set_ylabel("Precision (Precyzja)")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrix for selected model
    best_probs = model_test_probs[best_name]
    y_pred = (best_probs >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Brak deszczu (3h)", "Deszcz (w ciągu 3h)"], fontsize=10)
    ax.set_yticklabels(["Brak deszczu (3h)", "Deszcz (w ciągu 3h)"], fontsize=10)
    ax.set_xlabel("Predykcja modelu", fontsize=11, fontweight="bold")
    ax.set_ylabel("Rzeczywiste opady (NREL BMS)", fontsize=11, fontweight="bold")
    ax.set_title(f"Macierz pomyłek — {best_name}\n(skalibrowany próg decyzyjny 50%)", fontsize=11, fontweight="bold")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color = "white" if val > cm.max() * 0.55 else "#0f172a"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=15, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature Importances (Top 14 features)
    all_feat_labels = phys_names + [f"CNN_PC_{i+1}" for i in range(len(rf_importances) - len(phys_names))]
    top_idx = np.argsort(rf_importances)[-14:]
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=160)
    ax.barh([all_feat_labels[i] for i in top_idx], rf_importances[top_idx], color="#0284c7")
    ax.set_title("Najważniejsze cechy obrazu nieba (Fizyczne chmury + MobileNetV3)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Ważność cechy (Gini Importance)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Physical Validation: Cloud Cover % vs NREL Clear Sky Index
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    dry_m = df["rain_in_3h"] == 0
    rain_m = df["rain_in_3h"] == 1
    ax.scatter(
        df.loc[dry_m, "clear_sky_index"].clip(0, 1.3),
        df.loc[dry_m, "est_cloud_cover_pct"],
        alpha=0.45,
        s=24,
        color="#38bdf8",
        label="Brak opadów za 3h",
    )
    ax.scatter(
        df.loc[rain_m, "clear_sky_index"].clip(0, 1.3),
        df.loc[rain_m, "est_cloud_cover_pct"],
        alpha=0.65,
        s=28,
        color="#f43f5e",
        label="Opady w ciągu 3h (rain_in_3h = 1)",
    )
    corr_val = df["est_cloud_cover_pct"].corr(df["clear_sky_index"])
    ax.set_title(
        f"Walidacja detekcji chmur względem pyranometru NREL (r = {corr_val:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("NREL Clear Sky Index (GHI / Clear-Sky GHI)")
    ax.set_ylabel("Wykryte pokrycie nieba chmurami [%]")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cloud_vs_irradiance.png")
    plt.close(fig)


def curate_showcase_samples(df: pd.DataFrame, probs: np.ndarray):
    """Copy 6 diverse real NREL test/val images to data/dataset/showcase/ for 1-click app demos."""
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    for old in SHOWCASE_DIR.glob("*"):
        if old.is_file():
            old.unlink()

    df_eval = df.copy()
    df_eval["pred_prob"] = probs
    pool = df_eval[df_eval["split"].isin(["test", "val"])].copy()

    picks = []
    # 1. Crystal clear sky (<5% cloud, dry)
    c1 = pool[(pool["rain_in_3h"] == 0) & (pool["est_cloud_cover_pct"] < 5.0)].sort_values("pred_prob")
    if len(c1) > 0:
        picks.append(("01_bezchmurne_niebo", "Bezchmurne błękitne niebo (NREL)", c1.iloc[0]))

    # 2. Partly cloudy fair weather (20-55% cloud, dry)
    c2 = pool[(pool["rain_in_3h"] == 0) & (pool["est_cloud_cover_pct"].between(20.0, 58.0))].sort_values("pred_prob")
    if len(c2) > 0:
        picks.append(("02_chmury_pogodne", "Chmury kłębiaste bez opadów", c2.iloc[len(c2) // 2]))

    # 3. High clouds / overcast but dry
    c3 = pool[(pool["rain_in_3h"] == 0) & (pool["est_cloud_cover_pct"] > 65.0)].sort_values("pred_prob")
    if len(c3) > 0:
        picks.append(("03_zachmurzenie_bezdeszczowe", "Zachmurzenie warstwowe (brak opadów)", c3.iloc[len(c3) // 3]))

    # 4. Pre-rain approaching storm (rain_in_3h == 1, rain_now == 0)
    c4 = pool[(pool["rain_in_3h"] == 1) & (pool["rain_now"] == 0)].sort_values("pred_prob", ascending=False)
    if len(c4) > 0:
        picks.append(("04_nadchodzacy_deszcz_3h", "Nadciągający front opadowy (deszcz < 3h)", c4.iloc[0]))
    if len(c4) > 4:
        picks.append(("05_chmury_przedburzowe", "Gęstniejące chmury przed opadem (< 3h)", c4.iloc[min(4, len(c4) - 1)]))

    # 5. Active heavy storm clouds (rain_in_3h == 1)
    c5 = pool[(pool["rain_in_3h"] == 1) & (pool["est_thick_cloud_pct"] > 70.0)].sort_values(
        "pred_prob", ascending=False
    )
    if len(c5) > 1:
        picks.append(("06_nimbostratus_opadowy", "Ciemne chmury Nimbostratus (opady)", c5.iloc[1]))

    manifest = []
    seen = set()
    for slug, title_pl, row in picks:
        src_p = Path(row["local_image"])
        if not src_p.exists() or str(src_p) in seen:
            continue
        seen.add(str(src_p))
        dst_name = f"{slug}.jpg"
        shutil.copy2(src_p, SHOWCASE_DIR / dst_name)
        manifest.append(
            {
                "file": dst_name,
                "title_pl": title_pl,
                "date_mst": str(row["datetime_mst"]),
                "ground_truth_rain_3h": int(row["rain_in_3h"]),
                "precip_sum_3h_mm": round(float(row.get("precip_sum_3h", 0.0)), 3),
                "clear_sky_index": round(float(row.get("clear_sky_index", 0.0)), 3),
            }
        )

    (SHOWCASE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Curated {len(manifest)} showcase images in {SHOWCASE_DIR}")


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_META)
    print(f"Loaded dataset metadata: {len(df)} images across {df['day_id'].nunique()} distinct days.")
    print(df.groupby(["split", "rain_in_3h"]).size().unstack(fill_value=0))

    print("\n1. Extracting physical cloud features & sky crops...")
    phys_rows = []
    cnn_crops = []
    cloud_pcts = []
    thick_pcts = []
    phys_feature_names = None

    for i, img_path in enumerate(df["local_image"]):
        with Image.open(img_path) as im:
            res = analyze_sky_image(im)
        if phys_feature_names is None:
            phys_feature_names = list(res.features.keys())
        phys_rows.append([res.features[k] for k in phys_feature_names])
        cnn_crops.append(res.cnn_crop)
        cloud_pcts.append(res.cloud_cover_pct)
        thick_pcts.append(res.thick_cloud_pct)
        if (i + 1) % 250 == 0 or (i + 1) == len(df):
            print(f"   Analyzed {i+1}/{len(df)} images")

    df["est_cloud_cover_pct"] = cloud_pcts
    df["est_thick_cloud_pct"] = thick_pcts
    X_phys = np.array(phys_rows, dtype=np.float32)

    print("2. Extracting MobileNetV3-Small deep visual sky embeddings...")
    extractor = SkyCNNExtractor(weights_path=BACKBONE_WEIGHTS_PATH)
    X_cnn = extractor.extract_batch(cnn_crops, batch_size=32)
    print(f"   CNN embeddings shape: {X_cnn.shape}, Physical features shape: {X_phys.shape}")

    train_m = (df["split"] == "train").values
    val_m = (df["split"] == "val").values
    test_m = (df["split"] == "test").values
    y = df["rain_in_3h"].values.astype(int)

    phys_scaler = StandardScaler().fit(X_phys[train_m])
    cnn_scaler = StandardScaler().fit(X_cnn[train_m])
    n_pca = min(28, X_cnn.shape[1], int(train_m.sum()) // 10)
    cnn_pca = PCA(n_components=n_pca, random_state=42).fit(cnn_scaler.transform(X_cnn[train_m]))

    Xp_tr, Xp_va, Xp_te = (
        phys_scaler.transform(X_phys[train_m]),
        phys_scaler.transform(X_phys[val_m]),
        phys_scaler.transform(X_phys[test_m]),
    )
    Xc_tr, Xc_va, Xc_te = (
        cnn_pca.transform(cnn_scaler.transform(X_cnn[train_m])),
        cnn_pca.transform(cnn_scaler.transform(X_cnn[val_m])),
        cnn_pca.transform(cnn_scaler.transform(X_cnn[test_m])),
    )

    X_tr = np.hstack([Xp_tr, Xc_tr])
    X_va = np.hstack([Xp_va, Xc_va])
    X_te = np.hstack([Xp_te, Xc_te])
    X_all = np.hstack([phys_scaler.transform(X_phys), cnn_pca.transform(cnn_scaler.transform(X_cnn))])

    y_tr, y_va, y_te = y[train_m], y[val_m], y[test_m]

    print("\n3. Training & comparing candidate classifiers...")
    # Baseline 1: Physical Cloud Features Only
    m_phys = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)
    m_phys.fit(Xp_tr, y_tr)

    # Baseline 2: CNN Sky Embeddings Only
    m_cnn = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42)
    m_cnn.fit(Xc_tr, y_tr)

    # Baseline 3: Hybrid HistGradientBoosting
    m_hgb = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=140, min_samples_leaf=18, l2_regularization=2.0, random_state=42
    )
    m_hgb.fit(X_tr, y_tr)

    # Model 4: Hybrid Calibrated Soft-Voting Ensemble (LogReg + RandomForest + ExtraTrees)
    lr_hyb = LogisticRegression(C=0.30, class_weight="balanced", max_iter=1000, random_state=42)
    rf_hyb = RandomForestClassifier(
        n_estimators=300, max_depth=7, min_samples_leaf=8, class_weight="balanced_subsample", random_state=42, n_jobs=-1
    )
    et_hyb = ExtraTreesClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=7, class_weight="balanced", random_state=42, n_jobs=-1
    )
    m_ens = VotingClassifier(
        estimators=[("logreg", lr_hyb), ("rf", rf_hyb), ("et", et_hyb)],
        voting="soft",
        weights=[1.2, 1.5, 1.3],
    )
    m_ens.fit(X_tr, y_tr)

    candidates = {
        "Fizyczne cechy chmur (LogReg)": (m_phys, Xp_va, Xp_te),
        "Tylko CNN MobileNetV3": (m_cnn, Xc_va, Xc_te),
        "Hybrydowy Gradient Boosting": (m_hgb, X_va, X_te),
        "Hybrydowy Ensemble (CNN + Chmury)": (m_ens, X_va, X_te),
    }

    comparison = {}
    model_test_probs = {}
    for name, (clf, va_mat, te_mat) in candidates.items():
        p_va = clf.predict_proba(va_mat)[:, 1]
        p_te = clf.predict_proba(te_mat)[:, 1]
        t_opt = find_best_threshold(y_va, p_va)
        val_metrics = compute_metrics(y_va, p_va, t_opt)
        test_metrics = compute_metrics(y_te, p_te, t_opt)
        comparison[name] = {"threshold": t_opt, "val": val_metrics, "test": test_metrics}
        model_test_probs[name] = p_te
        print(
            f"   {name:36s} | Val AUC={val_metrics['roc_auc']:.3f}, F1={val_metrics['f1']:.3f} "
            f"| Test AUC={test_metrics['roc_auc']:.3f}, F1={test_metrics['f1']:.3f}, Acc={test_metrics['accuracy']:.3f} (thr={t_opt:.2f})"
        )

    # Deploy the Hybrid Ensemble (smooth probabilities + strong multimodal generalization)
    deploy_name = "Hybrydowy Ensemble (CNN + Chmury)"
    deploy_thresh = comparison[deploy_name]["threshold"]

    # Fit standalone RF on train to extract clean Gini feature importances for plotting
    rf_imp_model = RandomForestClassifier(
        n_estimators=300, max_depth=7, min_samples_leaf=8, class_weight="balanced_subsample", random_state=42, n_jobs=-1
    ).fit(X_tr, y_tr)

    generate_plots(
        df=df,
        y_test=y_te,
        model_test_probs=model_test_probs,
        best_name=deploy_name,
        threshold=deploy_thresh,
        phys_names=phys_feature_names,
        rf_importances=rf_imp_model.feature_importances_,
    )

    bundle = {
        "model_name": deploy_name,
        "classifier": m_ens,
        "phys_scaler": phys_scaler,
        "cnn_scaler": cnn_scaler,
        "cnn_pca": cnn_pca,
        "phys_feature_names": phys_feature_names,
        "threshold": deploy_thresh,
        "metrics": comparison[deploy_name],
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    summary_json = {
        "dataset": "knl2366/NREL_Sky_Imagery (Hammond & Korgel, 2026)",
        "total_images": int(len(df)),
        "distinct_days": int(df["day_id"].nunique()),
        "splits": {
            sp: {
                "total": int((df["split"] == sp).sum()),
                "rain_3h_pos": int(((df["split"] == sp) & (df["rain_in_3h"] == 1)).sum()),
                "rain_3h_neg": int(((df["split"] == sp) & (df["rain_in_3h"] == 0)).sum()),
                "days": int(df.loc[df["split"] == sp, "day_id"].nunique()),
            }
            for sp in ["train", "val", "test"]
        },
        "cloud_vs_clear_sky_index_corr": round(float(df["est_cloud_cover_pct"].corr(df["clear_sky_index"])), 4),
        "thick_cloud_vs_clear_sky_index_corr": round(float(df["est_thick_cloud_pct"].corr(df["clear_sky_index"])), 4),
        "deployed_model": deploy_name,
        "decision_threshold": deploy_thresh,
        "models_comparison": comparison,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    all_probs = m_ens.predict_proba(X_all)[:, 1]
    curate_showcase_samples(df, all_probs)
    print(f"\nSaved deployed model bundle to {MODEL_BUNDLE_PATH} and metrics to {MODELS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
