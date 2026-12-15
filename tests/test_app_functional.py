"""Tahap 7 — Pengujian Fungsional (Black-Box Testing) untuk Prototipe Streamlit SSAQS.
Jalankan: python tests/test_app_functional.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from utils import (  # noqa: E402
    DISCLAIMER_TEXT,
    check_artifacts,
    interpret_anxiety_band,
    load_models_and_preprocessor,
    load_result_csv,
    predict_anxiety,
    validate_input_dataframe,
)

SAMPLE_FEATURES = [
    "sleep_overall_score", "sleep_deep_minutes",
    "hrv_rmssd_mean", "hrv_rmssd_std", "hrv_rmssd_min", "hrv_rmssd_max",
    "hrv_rmssd_median", "hrv_coverage_mean", "hrv_lf_mean", "hrv_hf_mean",
    "hrv_lf_hf_ratio_mean", "hrv_record_count",
    "steps_total", "steps_active_intervals", "steps_mean_interval",
    "steps_max_interval", "steps_std_interval",
    "act_min_lightly_active", "act_min_moderately_active",
    "act_min_sedentary", "act_min_very_active", "act_total_minutes",
    "act_pct_sedentary", "act_min_active_total", "act_pct_active",
    "act_min_mvpa", "act_pct_mvpa",
]


def _make_valid_row(features: list[str]) -> pd.DataFrame:
    row = {f: 10.0 for f in features}
    row["sleep_overall_score"] = 78.0
    row["sleep_deep_minutes"] = 75.0
    row["hrv_coverage_mean"] = 0.90
    row["act_pct_sedentary"] = 0.70
    row["act_pct_active"] = 0.30
    row["act_pct_mvpa"] = 0.08
    return pd.DataFrame([row])


def run_tests():
    results = []

    def record(tc_id: str, desc: str, passed: bool, detail: str = ""):
        status = "PASS" if passed else "FAIL"
        results.append((tc_id, desc, status, detail))
        print(f"[{status}] {tc_id} — {desc} {('| ' + detail) if detail else ''}")
        assert passed, f"{tc_id} gagal: {detail}"

    # TC-01: Disclaimer non-diagnosis klinis tersedia
    record(
        "TC-01",
        "Disclaimer non-diagnosis klinis tersedia",
        ("bukan alat diagnosis klinis" in DISCLAIMER_TEXT.lower()),
        "Teks disclaimer terverifikasi",
    )

    # TC-02: Validasi input normal lulus
    valid_df = _make_valid_row(SAMPLE_FEATURES)
    ok, errs, aligned = validate_input_dataframe(valid_df, SAMPLE_FEATURES)
    record("TC-02", "Validasi input normal (27 fitur)", ok and aligned is not None and aligned.shape == (1, 27), f"errors={errs}")

    # TC-03: Menolak kolom tidak lengkap
    incomplete_df = valid_df.drop(columns=["sleep_overall_score", "hrv_rmssd_mean"])
    ok_inc, errs_inc, _ = validate_input_dataframe(incomplete_df, SAMPLE_FEATURES)
    record("TC-03", "Menolak CSV/input dengan kolom hilang", (not ok_inc) and len(errs_inc) > 0, errs_inc[0])

    # TC-04: Menolak nilai kosong (NaN)
    nan_df = valid_df.copy()
    nan_df.loc[0, "steps_total"] = np.nan
    ok_nan, errs_nan, _ = validate_input_dataframe(nan_df, SAMPLE_FEATURES)
    record("TC-04", "Menolak input bernilai kosong (NaN)", (not ok_nan) and len(errs_nan) > 0, errs_nan[0])

    # TC-05: Menolak nilai negatif tidak wajar
    neg_df = valid_df.copy()
    neg_df.loc[0, "steps_total"] = -500.0
    ok_neg, errs_neg, _ = validate_input_dataframe(neg_df, SAMPLE_FEATURES)
    record("TC-05", "Menolak nilai negatif pada langkah", (not ok_neg) and len(errs_neg) > 0, errs_neg[0])

    # TC-06: Menolak proporsi > 1 dan skor tidur > 100
    bad_range_df = valid_df.copy()
    bad_range_df.loc[0, "act_pct_sedentary"] = 1.5
    bad_range_df.loc[0, "sleep_overall_score"] = 120.0
    ok_rng, errs_rng, _ = validate_input_dataframe(bad_range_df, SAMPLE_FEATURES)
    record("TC-06", "Menolak nilai di luar rentang wajar (>1 / >100)", (not ok_rng) and len(errs_rng) >= 2, f"{len(errs_rng)} pesan error")

    # TC-07: Pemetaan kategori indikator awal
    b1 = interpret_anxiety_band(20.0)[0]
    b2 = interpret_anxiety_band(50.0)[0]
    b3 = interpret_anxiety_band(80.0)[0]
    record("TC-07", "Kategori indikator awal (Rendah/Sedang/Tinggi)", ("Rendah" in b1 and "Sedang" in b2 and "Tinggi" in b3), f"{b1} | {b2} | {b3}")

    # TC-08 & TC-09: Uji pemuatan model & konsistensi prediksi terhadap notebook (jika artefak models/ sudah disalin)
    status = check_artifacts()
    if status["models_ready"]:
        mlp_model, rf_model, preprocessor, metadata = load_models_and_preprocessor()
        feat_order = metadata["feature_order"]
        sample_df = load_result_csv("sample_test_inputs.csv")
        test_pred_df = load_result_csv("test_predictions.csv")

        if sample_df is not None and len(sample_df) > 0:
            ok_s, errs_s, aligned_s = validate_input_dataframe(sample_df.head(5), feat_order)
            assert ok_s, errs_s
            preds = predict_anxiety(aligned_s, preprocessor, mlp_model=mlp_model, rf_model=rf_model)
            in_bounds = (
                np.all((preds["mlp_clipped"] >= 0) & (preds["mlp_clipped"] <= 100))
                and np.all((preds["rf_clipped"] >= 0) & (preds["rf_clipped"] <= 100))
            )
            record("TC-08", "Inferensi MLP & RF pada sampel data uji", in_bounds, f"MLP[0]={preds['mlp_clipped'][0]:.2f}, RF[0]={preds['rf_clipped'][0]:.2f}")

            if test_pred_df is not None and len(test_pred_df) >= 5:
                mlp_match = np.allclose(preds["mlp_raw"], test_pred_df["pred_mlp_tuned"].values[:5], atol=1e-2)
                rf_match = np.allclose(preds["rf_raw"], test_pred_df["pred_rf_tuned"].values[:5], atol=1e-2)
                record("TC-09", "Konsistensi prediksi Streamlit vs Notebook Colab", mlp_match and rf_match, f"MLP_match={mlp_match}, RF_match={rf_match}")
        else:
            print("[SKIP] TC-08 & TC-09 dilewati karena results/sample_test_inputs.csv belum disalin.")
    else:
        print("[SKIP] TC-08 & TC-09 dilewati karena folder models/ belum disalin dari Google Drive.")

    print(f"\nRingkasan: {len(results)} kasus uji selesai dengan status PASS.")


if __name__ == "__main__":
    run_tests()
