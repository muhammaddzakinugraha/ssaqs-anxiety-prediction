"""Utilitas pemuatan artefak, validasi input, dan inferensi untuk aplikasi Streamlit
Sistem Prediksi Skor Kecemasan Harian Mahasiswa (SSAQS — RF Baseline + MLP Deep Learning).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Root proyek (1 level di atas folder app/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DISCLAIMER_TEXT = (
    "Perhatian: Aplikasi ini merupakan prototipe indikator awal berbasis data objektif "
    "wearable untuk keperluan akademik (Tugas Akhir & Pembelajaran Mendalam), "
    "BUKAN alat diagnosis klinis dan bukan pengganti pemeriksaan tenaga kesehatan mental profesional."
)

GROUP_LABELS = {
    "sleep": "Tidur",
    "hrv": "HRV (Heart Rate Variability)",
    "activity": "Aktivitas Fisik",
}

FEATURE_LABELS = {
    "sleep_overall_score": "Skor Kualitas Tidur (0–100)",
    "sleep_deep_minutes": "Durasi Tidur Dalam / Deep Sleep (menit)",
    "hrv_rmssd_mean": "HRV RMSSD Rata-rata (ms)",
    "hrv_rmssd_std": "HRV RMSSD Standar Deviasi (ms)",
    "hrv_rmssd_min": "HRV RMSSD Minimum (ms)",
    "hrv_rmssd_max": "HRV RMSSD Maksimum (ms)",
    "hrv_rmssd_median": "HRV RMSSD Median (ms)",
    "hrv_coverage_mean": "Cakupan Sinyal HRV (0–1)",
    "hrv_lf_mean": "HRV Low Frequency / LF Rata-rata",
    "hrv_hf_mean": "HRV High Frequency / HF Rata-rata",
    "hrv_lf_hf_ratio_mean": "Rasio LF/HF Rata-rata",
    "hrv_record_count": "Jumlah Pembacaan HRV Malam",
    "steps_total": "Total Langkah Harian",
    "steps_active_intervals": "Jumlah Interval Aktif Berlangkah",
    "steps_mean_interval": "Rata-rata Langkah per Interval",
    "steps_max_interval": "Maksimum Langkah per Interval",
    "steps_std_interval": "Standar Deviasi Langkah per Interval",
    "act_min_lightly_active": "Durasi Aktivitas Ringan (menit)",
    "act_min_moderately_active": "Durasi Aktivitas Sedang (menit)",
    "act_min_sedentary": "Durasi Sedentari / Duduk (menit)",
    "act_min_very_active": "Durasi Aktivitas Berat (menit)",
    "act_total_minutes": "Total Menit Terekam Aktivitas",
    "act_pct_sedentary": "Proporsi Waktu Sedentari (0–1)",
    "act_min_active_total": "Total Menit Aktif (menit)",
    "act_pct_active": "Proporsi Waktu Aktif (0–1)",
    "act_min_mvpa": "Total Menit MVPA / Sedang+Berat (menit)",
    "act_pct_mvpa": "Proporsi Waktu MVPA (0–1)",
}

REQUIRED_MODEL_FILES = [
    MODELS_DIR / "mlp_anxiety_model.keras",
    MODELS_DIR / "rf_anxiety_model.joblib",
    MODELS_DIR / "preprocessor.joblib",
    MODELS_DIR / "model_metadata.json",
]

RECOMMENDED_RESULT_FILES = [
    RESULTS_DIR / "scenario_comparison.csv",
    RESULTS_DIR / "controlled_experiments.csv",
    RESULTS_DIR / "feature_importance.csv",
    RESULTS_DIR / "group_feature_importance.csv",
    RESULTS_DIR / "training_history_mlp.csv",
    RESULTS_DIR / "test_predictions.csv",
    RESULTS_DIR / "sample_test_inputs.csv",
]


def check_artifacts() -> dict[str, Any]:
    """Memeriksa kelengkapan berkas artefak model dan hasil eksperimen."""
    missing_models = [p for p in REQUIRED_MODEL_FILES if not p.exists()]
    missing_results = [p for p in RECOMMENDED_RESULT_FILES if not p.exists()]
    return {
        "models_ready": len(missing_models) == 0,
        "results_ready": len(missing_results) == 0,
        "missing_models": [str(p.relative_to(PROJECT_ROOT)) for p in missing_models],
        "missing_results": [str(p.relative_to(PROJECT_ROOT)) for p in missing_results],
    }


def load_metadata() -> dict[str, Any]:
    meta_path = MODELS_DIR / "model_metadata.json"
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_models_and_preprocessor():
    """Memuat model MLP (.keras), model Random Forest (.joblib), dan preprocessor (.joblib)."""
    import tensorflow as tf

    mlp_model = tf.keras.models.load_model(MODELS_DIR / "mlp_anxiety_model.keras")
    rf_model = joblib.load(MODELS_DIR / "rf_anxiety_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    metadata = load_metadata()
    return mlp_model, rf_model, preprocessor, metadata


def load_result_csv(filename: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


def validate_input_dataframe(df: pd.DataFrame, feature_order: list[str]) -> tuple[bool, list[str], pd.DataFrame | None]:
    """Memvalidasi input fitur sesuai kontrak fitur pelatihan (Tahap 7 Black-Box Testing)."""
    errors: list[str] = []

    if df is None or len(df) == 0:
        return False, ["Data input kosong. Mohon isi minimal 1 baris data."], None

    missing_cols = [c for c in feature_order if c not in df.columns]
    if missing_cols:
        preview = ", ".join(missing_cols[:8])
        suffix = f" (+{len(missing_cols) - 8} lainnya)" if len(missing_cols) > 8 else ""
        return False, [f"Kolom fitur tidak lengkap. Kolom yang hilang: {preview}{suffix}."], None

    aligned = df[feature_order].copy()

    # Konversi ke numerik dan deteksi nilai non-numerik / kosong
    for col in feature_order:
        coerced = pd.to_numeric(aligned[col], errors="coerce")
        if coerced.isna().any():
            n_bad = int(coerced.isna().sum())
            errors.append(f"Fitur '{col}' memiliki {n_bad} nilai kosong atau bukan angka.")
        aligned[col] = coerced

    if errors:
        return False, errors, None

    # Validasi nilai tidak wajar (negatif atau proporsi > 1)
    if not np.isfinite(aligned.to_numpy(dtype=np.float64)).all():
        errors.append("Ditemukan nilai tak hingga (Inf/-Inf) pada input.")

    for col in feature_order:
        if (aligned[col] < 0).any():
            errors.append(f"Fitur '{col}' tidak boleh bernilai negatif.")
        if col.startswith("act_pct_") or col == "hrv_coverage_mean":
            if (aligned[col] > 1.0001).any():
                errors.append(f"Fitur proporsi '{col}' harus berada pada rentang 0 sampai 1.")
        if col == "sleep_overall_score" and (aligned[col] > 100.0).any():
            errors.append("Fitur 'sleep_overall_score' harus berada pada rentang 0 sampai 100.")

    if errors:
        return False, errors, None

    return True, [], aligned


def predict_anxiety(
    df_aligned: pd.DataFrame,
    preprocessor,
    mlp_model=None,
    rf_model=None,
) -> dict[str, np.ndarray]:
    """Menjalankan preprocessing train-only dan inferensi MLP (mode inference) & Random Forest."""
    X_ready = preprocessor.transform(df_aligned).astype(np.float32)
    outputs: dict[str, np.ndarray] = {}

    if mlp_model is not None:
        # Mode inference eksplisit (training=False -> Dropout nonaktif, sesuai PPT P07)
        raw_mlp = mlp_model(X_ready, training=False).numpy().ravel()
        outputs["mlp_raw"] = raw_mlp
        outputs["mlp_clipped"] = np.clip(raw_mlp, 0.0, 100.0)

    if rf_model is not None:
        raw_rf = np.asarray(rf_model.predict(X_ready), dtype=np.float64).ravel()
        outputs["rf_raw"] = raw_rf
        outputs["rf_clipped"] = np.clip(raw_rf, 0.0, 100.0)

    return outputs


def interpret_anxiety_band(score: float) -> tuple[str, str, str]:
    """Memetakan skor 0–100 ke indikator awal non-klinis (label, warna, catatan)."""
    if score <= 33.0:
        return (
            "Indikator Rendah (0–33)",
            "#2e7d32",
            "Skor prediksi berada di rentang rendah. Pertahankan kualitas tidur, pemulihan HRV, dan aktivitas fisik harian.",
        )
    if score <= 66.0:
        return (
            "Indikator Sedang (34–66)",
            "#ed6c02",
            "Skor prediksi berada di rentang sedang. Pertimbangkan pemantauan istirahat, jeda aktivitas, dan evaluasi beban harian.",
        )
    return (
        "Indikator Tinggi (67–100)",
        "#c62828",
        "Skor prediksi berada di rentang tinggi. Ini hanya indikator awal non-klinis; bila keluhan berlanjut, pertimbangkan berkonsultasi dengan layanan konseling/profesional.",
    )


def build_27_features_from_simple_inputs(
    sleep_score: float,
    deep_sleep_min: float,
    hrv_rmssd_mean: float,
    hrv_lf_hf_ratio: float,
    steps_total: float,
    mvpa_minutes: float,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Mengonversi 6 input sederhana (2 Tidur, 2 HRV, 2 Aktivitas) menjadi vektor 27 fitur lengkap
    secara proporsional menggunakan statistik median data latih agar ramah pengguna.
    """
    feature_order = metadata["feature_order"]
    stats = metadata["feature_stats_train"]

    def med(col: str) -> float:
        return float(stats[col]["median"])

    # Mulai dari median data latih untuk seluruh 27 fitur
    row = {col: med(col) for col in feature_order}

    # 1. Kelompok Tidur (2 fitur langsung)
    row["sleep_overall_score"] = float(np.clip(sleep_score, 0.0, 100.0))
    row["sleep_deep_minutes"] = max(0.0, float(deep_sleep_min))

    # 2. Kelompok HRV (2 input -> 10 fitur konsisten)
    base_rmssd = max(med("hrv_rmssd_mean"), 1e-6)
    rmssd_scale = max(float(hrv_rmssd_mean), 1.0) / base_rmssd
    row["hrv_rmssd_mean"] = max(0.0, float(hrv_rmssd_mean))
    row["hrv_rmssd_median"] = max(0.0, med("hrv_rmssd_median") * rmssd_scale)
    row["hrv_rmssd_min"] = max(0.0, med("hrv_rmssd_min") * rmssd_scale)
    row["hrv_rmssd_max"] = max(row["hrv_rmssd_mean"], med("hrv_rmssd_max") * rmssd_scale)
    row["hrv_rmssd_std"] = max(0.0, med("hrv_rmssd_std") * rmssd_scale)

    ratio_val = max(0.1, float(hrv_lf_hf_ratio))
    row["hrv_lf_hf_ratio_mean"] = ratio_val
    row["hrv_lf_mean"] = max(0.0, row["hrv_hf_mean"] * ratio_val)

    # 3. Kelompok Aktivitas Fisik (2 input -> 15 fitur konsisten)
    steps_val = max(0.0, float(steps_total))
    base_steps = max(med("steps_total"), 1.0)
    steps_ratio = max(steps_val / base_steps, 0.05) if steps_val > 0 else 0.0
    row["steps_total"] = steps_val
    row["steps_active_intervals"] = med("steps_active_intervals") * (steps_ratio ** 0.65) if steps_val > 0 else 0.0
    row["steps_mean_interval"] = med("steps_mean_interval") * (steps_ratio ** 0.35) if steps_val > 0 else 0.0
    row["steps_max_interval"] = med("steps_max_interval") * (steps_ratio ** 0.50) if steps_val > 0 else 0.0
    row["steps_std_interval"] = med("steps_std_interval") * (steps_ratio ** 0.40) if steps_val > 0 else 0.0

    mvpa_val = max(0.0, float(mvpa_minutes))
    mod_min = mvpa_val * 0.66
    very_min = mvpa_val * 0.34
    light_min = max(0.0, med("act_min_lightly_active") * (steps_ratio ** 0.30 if steps_val > 0 else 0.3))
    total_min = max(med("act_total_minutes"), light_min + mvpa_val + 60.0)
    active_min = min(total_min, light_min + mvpa_val)
    sed_min = max(0.0, total_min - active_min)

    row["act_min_lightly_active"] = light_min
    row["act_min_moderately_active"] = mod_min
    row["act_min_very_active"] = very_min
    row["act_min_mvpa"] = mvpa_val
    row["act_min_active_total"] = active_min
    row["act_min_sedentary"] = sed_min
    row["act_total_minutes"] = total_min
    row["act_pct_sedentary"] = float(np.clip(sed_min / total_min, 0.0, 1.0))
    row["act_pct_active"] = float(np.clip(active_min / total_min, 0.0, 1.0))
    row["act_pct_mvpa"] = float(np.clip(mvpa_val / total_min, 0.0, 1.0))

    return pd.DataFrame([[row[c] for c in feature_order]], columns=feature_order)
