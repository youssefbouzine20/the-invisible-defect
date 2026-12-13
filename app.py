"""Streamlit dashboard for exported anomaly-detection runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "raw" / "mvtec-ad"
OUTPUT_ROOT = ROOT / "outputs"
PIXEL_BINS = 1_000_000

st.set_page_config(
    page_title="The Invisible Defect | Model Insights",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(145deg, #f6f8fc 0%, #eef3fa 55%, #f8f6ff 100%); }
      [data-testid="stHeader"] { background: rgba(0,0,0,0); }
      .hero { padding: 1.7rem 2rem; border-radius: 22px; color: white;
        background: linear-gradient(115deg, #101b35 0%, #233d69 58%, #6547a5 100%);
        box-shadow: 0 14px 36px rgba(30,48,86,.18); margin-bottom: 1.2rem; }
      .hero h1 { color: white; margin: 0; font-size: 2.15rem; }
      .hero p { color: #dce6fa; margin: .45rem 0 0; font-size: 1.02rem; }
      div[data-testid="stMetric"] { background: white; border: 1px solid #e3e9f3;
        border-radius: 16px; padding: 15px 18px; box-shadow: 0 5px 16px rgba(33,54,92,.06); }
      .section-label { color:#33476b; font-size:1.2rem; font-weight:700; margin:.4rem 0 .7rem; }
      .note { padding: .9rem 1rem; border-left: 4px solid #7658c8; background:#fff;
        border-radius: 8px; color:#43516b; }
    </style>
    """,
    unsafe_allow_html=True,
)


def discover_runs() -> list[tuple[str, str, Path]]:
    found = []
    if OUTPUT_ROOT.exists():
        for csv_path in OUTPUT_ROOT.glob("*/*/predictions.csv"):
            found.append((csv_path.parents[1].name, csv_path.parent.name, csv_path.parent))
    return sorted(found)


def read_predictions(run_dir: Path) -> list[dict]:
    with (run_dir / "predictions.csv").open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sample_paths(sample_id: str, split: str) -> tuple[Path, Path | None]:
    category, _, defect_type, filename = sample_id.split("/")
    image_split = "train" if split == "validation" else "test"
    image_path = DATA_ROOT / category / image_split / defect_type / filename
    mask_path = None
    if split == "test" and defect_type != "good":
        mask_path = DATA_ROOT / category / "ground_truth" / defect_type / f"{Path(filename).stem}_mask.png"
    return image_path, mask_path


def load_map(run_dir: Path, row: dict) -> np.ndarray:
    path = run_dir / row["map_path"]
    anomaly_map = np.load(path)
    if anomaly_map.shape != (224, 224) or anomaly_map.dtype != np.float32:
        raise ValueError(f"Carte invalide : {path} ({anomaly_map.shape}, {anomaly_map.dtype})")
    if not np.isfinite(anomaly_map).all():
        raise ValueError(f"La carte contient des valeurs non finies : {path}")
    return anomaly_map


def native_map(anomaly_map: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(anomaly_map, mode="F").resize(size, Image.Resampling.BILINEAR),
        dtype=np.float32,
    )


def exact_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    positive_rank_sum = 0.0
    for start, end in zip(starts, ends):
        average_rank = ((start + 1) + end) / 2.0
        positive_rank_sum += average_rank * int(ordered_labels[start:end].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def confusion_counts(predicted: np.ndarray, actual: np.ndarray) -> dict[str, int]:
    return {
        "TP": int(np.count_nonzero(predicted & actual)),
        "FP": int(np.count_nonzero(predicted & ~actual)),
        "FN": int(np.count_nonzero(~predicted & actual)),
        "TN": int(np.count_nonzero(~predicted & ~actual)),
    }


def summarize(confusion: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = (confusion[k] for k in ("TP", "FP", "FN", "TN"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


@st.cache_data(show_spinner="Calcul des métriques du run…")
def evaluate_category(run_path: str, category: str) -> dict:
    run_dir = Path(run_path)
    rows = [row for row in read_predictions(run_dir) if row["sample_id"].startswith(f"{category}/")]
    for row in rows:
        row["anomaly_score"] = float(row["anomaly_score"])
    validation = [row for row in rows if row["split"] == "validation"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not validation or not test_rows:
        raise ValueError("Il faut des prédictions de validation et de test pour calculer les métriques.")

    # Bottle protocol: second-highest normal validation score, strict greater-than alert rule.
    val_scores = sorted(row["anomaly_score"] for row in validation)
    image_threshold = val_scores[max(0, len(val_scores) - 2)]
    val_pixels = []
    for row in validation:
        image_path, _ = sample_paths(row["sample_id"], "validation")
        with Image.open(image_path) as image:
            val_pixels.append(native_map(load_map(run_dir, row), image.size).ravel())
    pixel_threshold = float(np.quantile(np.concatenate(val_pixels), 0.99))
    del val_pixels

    image_labels = np.array([row["sample_id"].split("/")[2] != "good" for row in test_rows], dtype=bool)
    image_scores = np.array([row["anomaly_score"] for row in test_rows], dtype=np.float64)
    image_predictions = image_scores > image_threshold
    image_cm = confusion_counts(image_predictions, image_labels)

    pixel_scores_for_range = []
    pixel_actual_totals = 0
    pixel_total = 0
    pixel_cm = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    image_details = []
    for row, actual_image, predicted_image in zip(test_rows, image_labels, image_predictions):
        image_path, mask_path = sample_paths(row["sample_id"], "test")
        with Image.open(image_path) as image:
            scores = native_map(load_map(run_dir, row), image.size)
        actual_mask = np.zeros(scores.shape, dtype=bool) if mask_path is None else np.asarray(Image.open(mask_path).convert("L")) > 0
        predicted_mask = scores > pixel_threshold
        cm = confusion_counts(predicted_mask, actual_mask)
        for key in pixel_cm:
            pixel_cm[key] += cm[key]
        pixel_total += scores.size
        pixel_actual_totals += int(actual_mask.sum())
        pixel_scores_for_range.append((float(scores.min()), float(scores.max())))
        image_details.append(
            {
                "sample_id": row["sample_id"],
                "score": row["anomaly_score"],
                "actual": "Défectueuse" if actual_image else "Normale",
                "predicted": "Défectueuse" if predicted_image else "Normale",
                "résultat": "Correct" if actual_image == predicted_image else "Erreur",
                "carte": row["map_path"],
            }
        )

    low = min(item[0] for item in pixel_scores_for_range)
    high = max(item[1] for item in pixel_scores_for_range)
    positive_hist = np.zeros(PIXEL_BINS, dtype=np.int64)
    negative_hist = np.zeros(PIXEL_BINS, dtype=np.int64)
    scale = (PIXEL_BINS - 1) / (high - low) if high > low else 0.0
    for row in test_rows:
        image_path, mask_path = sample_paths(row["sample_id"], "test")
        with Image.open(image_path) as image:
            scores = native_map(load_map(run_dir, row), image.size)
        actual_mask = np.zeros(scores.shape, dtype=bool) if mask_path is None else np.asarray(Image.open(mask_path).convert("L")) > 0
        bins = np.zeros(scores.shape, dtype=np.int64) if high == low else np.floor((scores - low) * scale).astype(np.int64)
        np.clip(bins, 0, PIXEL_BINS - 1, out=bins)
        positive_hist += np.bincount(bins[actual_mask], minlength=PIXEL_BINS)
        negative_hist += np.bincount(bins[~actual_mask], minlength=PIXEL_BINS)
    negatives_below = np.cumsum(negative_hist, dtype=np.int64) - negative_hist
    pixel_auc = float(
        np.dot(positive_hist.astype(np.float64), negatives_below.astype(np.float64) + 0.5 * negative_hist)
        / (positive_hist.sum() * negative_hist.sum())
    )

    return {
        "rows": image_details,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "image_auc": exact_auc(image_labels, image_scores),
        "pixel_auc": pixel_auc,
        "image_confusion": image_cm,
        "pixel_confusion": pixel_cm,
        "image_metrics": summarize(image_cm),
        "pixel_metrics": summarize(pixel_cm),
        "image_count": len(test_rows),
        "normal_count": int((~image_labels).sum()),
        "defective_count": int(image_labels.sum()),
        "pixel_total": pixel_total,
        "pixel_positive": pixel_actual_totals,
        "pixel_bins": PIXEL_BINS,
    }


def render_prediction(run_dir: Path, row: dict, image_threshold: float, pixel_threshold: float) -> None:
    image_path, mask_path = sample_paths(row["sample_id"], "test")
    with Image.open(image_path) as image:
        original = np.asarray(image.convert("RGB"))
    scores = native_map(load_map(run_dir, row), (original.shape[1], original.shape[0]))
    vmax = max(float(np.quantile(scores, 0.995)), pixel_threshold, 1e-8)
    normalized = np.clip(scores / vmax, 0, 1)
    colors = (plt.get_cmap("magma")(normalized)[..., :3] * 255).astype(np.uint8)
    overlay = (original.astype(np.float32) * 0.58 + colors.astype(np.float32) * 0.42).clip(0, 255).astype(np.uint8)
    predicted_mask = scores > pixel_threshold
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.4), constrained_layout=True)
    axes[0].imshow(original)
    axes[0].set_title("Image originale")
    axes[1].imshow(scores, cmap="magma", vmin=0, vmax=vmax)
    axes[1].set_title("Heatmap d’anomalie")
    axes[2].imshow(overlay)
    axes[2].set_title("Superposition")
    if mask_path is not None:
        actual_mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        axes[3].imshow(original)
        axes[3].imshow(actual_mask, cmap="Blues", alpha=0.55, vmin=0, vmax=1)
        axes[3].contour(predicted_mask, levels=[0.5], colors=["#ffd43b"], linewidths=0.7)
        axes[3].set_title("Vérité terrain (bleu) · seuil (jaune)")
    else:
        axes[3].imshow(predicted_mask, cmap="Blues", vmin=0, vmax=1)
        axes[3].set_title("Masque prédit au seuil calibré")
    for axis in axes:
        axis.axis("off")
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)
    st.caption(
        f"Score image : {float(row['anomaly_score']):.4f} · Seuil image : {image_threshold:.4f} · "
        f"Seuil pixel : {pixel_threshold:.4f} · Image classée "
        f"**{'défectueuse' if float(row['anomaly_score']) > image_threshold else 'normale'}**."
    )


st.markdown(
    '<div class="hero"><h1>🔬 The Invisible Defect</h1>'
    '<p>Exploration des scores, des heatmaps et des performances de détection.</p></div>',
    unsafe_allow_html=True,
)

runs = discover_runs()
if not runs:
    st.warning("Aucun run exploitable trouvé dans outputs/*/*/predictions.csv.")
    st.stop()

with st.sidebar:
    st.markdown("## ⚙️ Sélection du modèle")
    run_labels = [f"{method.title()} · {run_id}" for method, run_id, _ in runs]
    selected_label = st.selectbox("Run", run_labels)
    selected_index = run_labels.index(selected_label)
    method, run_id, run_dir = runs[selected_index]
    all_rows = read_predictions(run_dir)
    categories = sorted({row["sample_id"].split("/")[0] for row in all_rows})
    category = st.selectbox("Catégorie", categories)
    try:
        metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        st.caption(f"Appareil : {metadata.get('device', 'non renseigné')}")
    except (OSError, json.JSONDecodeError):
        pass

try:
    results = evaluate_category(str(run_dir), category)
except Exception as exc:  # Keep the dashboard useful when one export is incomplete.
    st.error(f"Évaluation impossible pour {category} : {exc}")
    st.stop()

st.markdown(f"### {method.title()} / {category}  ·  {run_id}")
st.caption(
    f"Test : {results['image_count']} images ({results['defective_count']} défectueuses, "
    f"{results['normal_count']} normales). Les seuils sont calibrés sur la validation normale."
)

st.markdown('<div class="section-label">Détection au niveau image</div>', unsafe_allow_html=True)
image_metrics = results["image_metrics"]
metric_cols = st.columns(6)
for col, label, value in zip(
    metric_cols,
    ("Image AUROC", "Accuracy", "Precision", "Recall", "F1-score", "Seuil image"),
    (results["image_auc"], image_metrics["accuracy"], image_metrics["precision"], image_metrics["recall"], image_metrics["f1"], results["image_threshold"]),
):
    col.metric(label, f"{value:.4f}")

st.markdown('<div class="section-label">Localisation par heatmap</div>', unsafe_allow_html=True)
pixel_metrics = results["pixel_metrics"]
pixel_cols = st.columns(6)
for col, label, value in zip(
    pixel_cols,
    ("Pixel AUROC", "Pixel accuracy", "Pixel precision", "Pixel recall", "Pixel F1-score", "Seuil pixel"),
    (results["pixel_auc"], pixel_metrics["accuracy"], pixel_metrics["precision"], pixel_metrics["recall"], pixel_metrics["f1"], results["pixel_threshold"]),
):
    col.metric(label, f"{value:.4f}")

st.markdown(
    f'<div class="note">Seuil image : 2e score de validation le plus élevé, alerte si score &gt; seuil. '
    f'Seuil heatmap : percentile 99 des pixels des cartes de validation normales. '
    f'Pixel AUROC calculée sur {results["pixel_bins"]:,} intervalles uniformes; les métriques binaires '
    f'dépendent du seuil pixel. L’accuracy pixel est sensible au grand nombre de pixels normaux '
    f'({results["pixel_total"] - results["pixel_positive"]:,} pixels négatifs).</div>',
    unsafe_allow_html=True,
)

left, right = st.columns(2)
with left:
    st.markdown("#### Matrice de confusion — image")
    image_cm = results["image_confusion"]
    st.dataframe(pd.DataFrame([[image_cm["TP"], image_cm["FN"]], [image_cm["FP"], image_cm["TN"]]], index=["Réel défectueux", "Réel normal"], columns=["Prédit défectueux", "Prédit normal"]), use_container_width=True)
with right:
    st.markdown("#### Matrice de confusion — pixels")
    pixel_cm = results["pixel_confusion"]
    st.dataframe(pd.DataFrame([[pixel_cm["TP"], pixel_cm["FN"]], [pixel_cm["FP"], pixel_cm["TN"]]], index=["Réel défaut", "Réel normal"], columns=["Prédit défaut", "Prédit normal"]), use_container_width=True)

st.markdown("---")
st.markdown("### 🖼️ Explorer les prédictions et les heatmaps")
table = pd.DataFrame(results["rows"])
show_errors = st.checkbox("Afficher uniquement les erreurs de classification", value=False)
visible = table[table["résultat"] == "Erreur"] if show_errors else table
st.dataframe(
    visible[["sample_id", "score", "actual", "predicted", "résultat"]].rename(
        columns={"sample_id": "Image", "score": "Score anomalie", "actual": "Vérité terrain", "predicted": "Prédiction", "résultat": "Évaluation"}
    ).sort_values("Score anomalie", ascending=False),
    use_container_width=True,
    hide_index=True,
)
if visible.empty:
    st.info("Aucune erreur dans cette sélection.")
else:
    selected_sample = st.selectbox("Choisir une image test", visible["sample_id"].tolist())
    selected_row = next(row for row in read_predictions(run_dir) if row["sample_id"] == selected_sample)
    render_prediction(run_dir, selected_row, results["image_threshold"], results["pixel_threshold"])

st.caption("Rapport reproductible à partir de predictions.csv, des cartes .npy et des masques MVTec AD locaux.")
