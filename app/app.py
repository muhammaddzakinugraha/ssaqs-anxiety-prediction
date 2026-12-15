"""Prototipe Aplikasi Web Streamlit — Sistem Prediksi Skor Kecemasan Harian Mahasiswa.
Proyek Tugas Akhir & UAS Pembelajaran Mendalam (IF1220038)
Desain A: Random Forest Regressor (Baseline ML) + Multilayer Perceptron / MLP Regressor (Deep Learning)
Dataset: SSAQS (Garcia-Ceja et al., 2026)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Pastikan folder app/ selalu ada di sys.path agar import utils selalu aman saat deploy
_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from utils import (
    DISCLAIMER_TEXT,
    FEATURE_LABELS,
    FIGURES_DIR,
    GROUP_LABELS,
    check_artifacts,
    interpret_anxiety_band,
    load_models_and_preprocessor,
    load_result_csv,
    predict_anxiety,
    validate_input_dataframe,
)

# ------------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Kecemasan Harian Mahasiswa (SSAQS)",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Memuat model MLP, Random Forest, dan preprocessor...")
def get_cached_models():
    return load_models_and_preprocessor()


def render_missing_artifacts_guide(status: dict):
    st.error(
        "Artefak model belum ditemukan di folder lokal `models/`. "
        "Silakan salin folder `models/` dan `results/` dari Google Drive "
        "`/content/drive/MyDrive/SSAQS_Processed/` ke folder proyek ini."
    )
    with st.expander("Lihat daftar berkas yang belum tersedia", expanded=True):
        if status["missing_models"]:
            st.markdown("**Berkas Model Wajib (`models/`):**")
            for f in status["missing_models"]:
                st.code(f)
        if status["missing_results"]:
            st.markdown("**Berkas Hasil Eksperimen (`results/`):**")
            for f in status["missing_results"]:
                st.code(f)
    st.info(
        "Setelah folder `models/` dan `results/` disalin ke direktori proyek "
        "(sejajar dengan folder `app/`), klik **Rerun** di pojok kanan atas."
    )


def render_disclaimer_box():
    st.warning(f"⚠️ **{DISCLAIMER_TEXT}**")


# ------------------------------------------------------------------------------
# SIDEBAR NAVIGASI & STATUS ARTEFAK
# ------------------------------------------------------------------------------
artifact_status = check_artifacts()

with st.sidebar:
    st.title("🧠 SSAQS Anxiety Monitor")
    st.caption("Random Forest Baseline + MLP Deep Learning")
    st.divider()

    page = st.radio(
        "Navigasi Halaman",
        options=[
            "1. Beranda & Ringkasan Model",
            "2. Prediksi Skor Kecemasan",
            "3. Perbandingan Skenario & Diagnosis C4",
            "4. Analisis Kontribusi Fitur",
        ],
    )

    st.divider()
    st.markdown("**Status Artefak Proyek**")
    if artifact_status["models_ready"]:
        st.success("Model & Preprocessor: Siap")
    else:
        st.error("Model & Preprocessor: Belum Lengkap")

    if artifact_status["results_ready"]:
        st.success("Hasil Eksperimen CSV: Siap")
    else:
        st.warning("Hasil Eksperimen CSV: Sebagian/Belum Ada")

    st.divider()
    st.caption(
        "**Pengusul:** Muhammad Dzaki Nugraha (23416255201139)  \n"
        "**Prodi:** Teknik Informatika — Data Sains/Mahadata  \n"
        "**Universitas Buana Perjuangan Karawang (2026)**"
    )
    st.warning("Bukan alat diagnosis klinis. Hanya indikator awal berbasis data wearable.")


# ------------------------------------------------------------------------------
# HALAMAN 1: BERANDA & RINGKASAN MODEL
# ------------------------------------------------------------------------------
if page == "1. Beranda & Ringkasan Model":
    st.title("Sistem Prediksi Skor Kecemasan Harian Mahasiswa")
    st.subheader("Pendekatan Data Science & Deep Learning (Random Forest Baseline + MLP Regressor)")
    render_disclaimer_box()

    comp_df = load_result_csv("scenario_comparison.csv")
    grp_df = load_result_csv("group_feature_importance.csv")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Partisipan Valid SSAQS", "32 Mahasiswa", "3 dieksklusi tanpa wearable")
    col2.metric("Master Dataset Harian", "1.505 Baris", "dari >2,58 juta baris sensor")
    col3.metric("Total Fitur Wearable", "27 Fitur", "2 Tidur • 10 HRV • 15 Aktivitas")
    col4.metric("Skema Split (Modul 05)", "70 / 15 / 15", "Temporal per partisipan")

    st.divider()

    if comp_df is not None:
        st.markdown("### Ringkasan Kinerja Model pada Hold-Out Test Set (Skenario Gabungan — 27 Fitur)")
        comb_sub = comp_df[comp_df["scenario"] == "combined"].set_index("model")
        c1, c2, c3, c4 = st.columns(4)
        if "MLP_Tuned" in comb_sub.index:
            mlp_t = comb_sub.loc["MLP_Tuned"]
            mlp_b = comb_sub.loc["MLP_Baseline"]
            c1.metric(
                "MLP Tuned — Test MAE",
                f"{mlp_t['test_MAE']:.2f}",
                f"{mlp_t['test_MAE'] - mlp_b['test_MAE']:+.2f} vs Baseline",
                delta_color="inverse",
            )
            c2.metric(
                "MLP Tuned — Test RMSE",
                f"{mlp_t['test_RMSE']:.2f}",
                f"{mlp_t['test_RMSE'] - mlp_b['test_RMSE']:+.2f} vs Baseline",
                delta_color="inverse",
            )
        if "RF_Tuned" in comb_sub.index:
            rf_t = comb_sub.loc["RF_Tuned"]
            c3.metric("RF Tuned (Baseline ML) — Test MAE", f"{rf_t['test_MAE']:.2f}")
            c4.metric("RF Tuned (Baseline ML) — Test RMSE", f"{rf_t['test_RMSE']:.2f}")

        # Highlight terbaik keseluruhan di Test
        best_overall = comp_df.loc[comp_df["test_MAE"].idxmin()]
        st.info(
            f"**Skor Hold-Out Test Terbaik Keseluruhan:** `{best_overall['model']}` pada "
            f"**{best_overall['scenario_label']}** — Test MAE = **{best_overall['test_MAE']:.2f}**, "
            f"Test RMSE = **{best_overall['test_RMSE']:.2f}**, Test R² = **{best_overall['test_R2']:.3f}**."
        )
    else:
        st.info("Salin `results/scenario_comparison.csv` dari Google Drive untuk menampilkan metrik otomatis.")

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown("### Alur Metodologi End-to-End (Selaras Sub-CPMK 11.2.1–11.3.2)")
        st.markdown(
            """
            1. **Audit & *Timezone Alignment* (Tahap 1–2):** Verifikasi 32 partisipan valid (>2,58 juta baris mentah), eksklusi `stress` (*candidate leakage*), serta koreksi zona waktu UTC-6 untuk `daily_questions`, `steps`, dan `activity_level`.
            2. **Temporal Split & Anti-Leakage:** *Within-Subject Temporal Split* (70% hari awal = Train, 15% tengah = Validation, 15% akhir = Test) per partisipan; `SimpleImputer(median)` + `StandardScaler` di-`fit` **hanya pada Train**.
            3. **Pemodelan Desain A:** Membandingkan **Random Forest Regressor** (*baseline* ML tabular) dengan **Multilayer Perceptron / MLP Regressor** (`64–32–1 linear`, `Adam`, `ModelCheckpoint`, `EarlyStopping`) pada 4 skenario fitur.
            4. **Diagnosis C4 & *Controlled Improvement*:** Diagnosis *generalization gap* → uji *single-factor controlled experiments* dengan *fair start* → **`Dropout(0.2)`** menekan *gap* hampir separuhnya dan memperbaiki Test MAE di semua 4 skenario.
            5. **Interpretabilitas:** Analisis **Permutation Importance** seragam pada MLP & RF yang diagregasikan ke 3 kelompok fitur (**Tidur, HRV, Aktivitas Fisik**).
            """
        )

    with col_right:
        st.markdown("### Kontribusi 3 Kelompok Fitur (Ringkasan)")
        if grp_df is not None:
            fig_pie = px.bar(
                grp_df,
                x="group_label",
                y=["mlp_test_pct", "rf_test_pct"],
                barmode="group",
                labels={"value": "Proporsi Kontribusi (%)", "group_label": "Kelompok Fitur", "variable": "Model"},
                color_discrete_sequence=["#1f77b4", "#2ca02c"],
            )
            fig_pie.for_each_trace(
                lambda t: t.update(
                    name="MLP Tuned (Perm. Imp. %)" if t.name == "mlp_test_pct" else "RF Tuned (Perm. Imp. %)"
                )
            )
            fig_pie.update_layout(height=340, legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("Salin `results/group_feature_importance.csv` untuk menampilkan grafik kontribusi fitur.")


# ------------------------------------------------------------------------------
# HALAMAN 2: PREDIKSI SKOR KECEMASAN HARIAN
# ------------------------------------------------------------------------------
elif page == "2. Prediksi Skor Kecemasan":
    st.title("Prediksi Skor Kecemasan Harian (Skala 0–100)")
    render_disclaimer_box()

    if not artifact_status["models_ready"]:
        render_missing_artifacts_guide(artifact_status)
        st.stop()

    mlp_model, rf_model, preprocessor, metadata = get_cached_models()
    feature_order = metadata["feature_order"]
    feature_groups = metadata["feature_groups"]
    feature_stats = metadata["feature_stats_train"]
    sample_df = load_result_csv("sample_test_inputs.csv")
    grp_df = load_result_csv("group_feature_importance.csv")

    col_m1, col_m2 = st.columns([1.2, 1])
    with col_m1:
        model_choice = st.selectbox(
            "Pilih Model Inferensi",
            options=[
                "Bandingkan Keduanya (MLP Deep Learning vs Random Forest)",
                "MLP Regressor (Deep Learning — Utama)",
                "Random Forest Regressor (Baseline ML)",
            ],
        )
    with col_m2:
        input_mode = st.radio(
            "Metode Input Data Harian",
            options=["Input Manual", "Pilih Sampel Data Uji", "Unggah Berkas CSV"],
            horizontal=True,
        )

    st.divider()

    input_df: pd.DataFrame | None = None
    actual_reference: float | None = None

    # --- MODE 1: INPUT MANUAL ---
    if input_mode == "Input Manual":
        st.markdown("Masukkan nilai fitur fisiologis harian. Nilai bawaan (*default*) menggunakan **median data latih** agar langsung siap diuji.")

        preset_row = None
        if sample_df is not None and len(sample_df) > 0:
            use_preset = st.checkbox("Isi otomatis formulir dari salah satu sampel data uji (untuk demo cepat)")
            if use_preset:
                idx_p = st.selectbox(
                    "Pilih indeks sampel uji",
                    options=list(range(len(sample_df))),
                    format_func=lambda i: (
                        f"Sampel #{i + 1} — Partisipan {int(sample_df.loc[i, 'participant_id'])} "
                        f"({sample_df.loc[i, 'date']}) | Aktual={sample_df.loc[i, 'anxiety']:.0f}"
                    ),
                )
                preset_row = sample_df.loc[idx_p]
                actual_reference = float(preset_row["anxiety"])

        with st.form("manual_input_form"):
            t_sleep, t_hrv, t_act = st.tabs([
                f"😴 Tidur ({len(feature_groups['sleep'])} fitur)",
                f"❤️ HRV ({len(feature_groups['hrv'])} fitur)",
                f"🏃 Aktivitas Fisik ({len(feature_groups['activity'])} fitur)",
            ])

            user_values = {}

            def render_group_inputs(tab_ctx, cols_list):
                with tab_ctx:
                    grid = st.columns(2)
                    for idx, col in enumerate(cols_list):
                        stats = feature_stats[col]
                        default_val = float(preset_row[col]) if preset_row is not None else float(stats["median"])
                        max_hint = max(float(stats["max"]) * 1.5, default_val * 1.2, 1.0)
                        if col.startswith("act_pct_") or col == "hrv_coverage_mean":
                            max_hint = 1.0
                        elif col == "sleep_overall_score":
                            max_hint = 100.0
                        step_val = 0.01 if (col.startswith("act_pct_") or col == "hrv_coverage_mean" or max_hint <= 10.0) else 1.0
                        label = FEATURE_LABELS.get(col, col)
                        with grid[idx % 2]:
                            user_values[col] = st.number_input(
                                label,
                                min_value=0.0,
                                max_value=float(round(max_hint, 4)),
                                value=float(round(default_val, 4)),
                                step=step_val,
                                help=f"Kolom: `{col}` | Rentang data latih: {stats['min']:.2f} – {stats['max']:.2f} (median {stats['median']:.2f})",
                            )

            render_group_inputs(t_sleep, feature_groups["sleep"])
            render_group_inputs(t_hrv, feature_groups["hrv"])
            render_group_inputs(t_act, feature_groups["activity"])

            submitted = st.form_submit_button("🔮 Jalankan Prediksi Skor Kecemasan", type="primary", use_container_width=True)

        if submitted:
            input_df = pd.DataFrame([user_values])

    # --- MODE 2: PILIH SAMPEL DATA UJI ---
    elif input_mode == "Pilih Sampel Data Uji":
        if sample_df is None or len(sample_df) == 0:
            st.warning("Berkas `results/sample_test_inputs.csv` belum tersedia. Gunakan mode Input Manual atau Unggah CSV.")
        else:
            selected_idx = st.selectbox(
                "Pilih baris dari Hold-Out Test Set (untuk memverifikasi konsistensi hasil terhadap notebook eksperimen)",
                options=list(range(len(sample_df))),
                format_func=lambda i: (
                    f"Sampel #{i + 1} | Partisipan {int(sample_df.loc[i, 'participant_id'])} | "
                    f"Tanggal {sample_df.loc[i, 'date']} | Skor Aktual = {sample_df.loc[i, 'anxiety']:.0f}"
                ),
            )
            row_df = sample_df.iloc[[selected_idx]].copy()
            actual_reference = float(row_df["anxiety"].iloc[0])
            st.dataframe(row_df[["participant_id", "date", "anxiety"] + feature_order[:8]], use_container_width=True)
            if st.button("🔮 Prediksi Sampel Uji Ini", type="primary", use_container_width=True):
                input_df = row_df[feature_order].copy()

    # --- MODE 3: UNGGAH CSV HARIAN ---
    else:
        st.markdown("Unggah berkas CSV yang memuat seluruh 27 kolom fitur harian sesuai skema pelatihan.")
        # Template CSV siap unduh
        template_row = {col: round(float(feature_stats[col]["median"]), 4) for col in feature_order}
        template_csv = pd.DataFrame([template_row]).to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Template CSV (27 Fitur)",
            data=template_csv,
            file_name="template_input_ssaqs.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Pilih berkas CSV harian", type=["csv"])
        if uploaded is not None:
            try:
                up_df = pd.read_csv(uploaded)
                st.write(f"Berkas terbaca: **{len(up_df)} baris × {up_df.shape[1]} kolom**")
                st.dataframe(up_df.head(5), use_container_width=True)
                if st.button("🔮 Jalankan Prediksi Batch CSV", type="primary", use_container_width=True):
                    input_df = up_df
            except Exception as exc:
                st.error(f"Gagal membaca berkas CSV: {exc}")

    # --- EKSEKUSI VALIDASI & INFERENSI ---
    if input_df is not None:
        is_valid, errs, aligned_df = validate_input_dataframe(input_df, feature_order)
        if not is_valid:
            st.error("Validasi input gagal. Mohon perbaiki kesalahan berikut:")
            for e in errs:
                st.markdown(f"- {e}")
        else:
            use_mlp = mlp_model if model_choice != "Random Forest Regressor (Baseline ML)" else None
            use_rf = rf_model if model_choice != "MLP Regressor (Deep Learning — Utama)" else None
            preds = predict_anxiety(aligned_df, preprocessor, mlp_model=use_mlp, rf_model=use_rf)

            st.subheader("Hasil Prediksi Skor Kecemasan Harian")

            if len(aligned_df) == 1:
                cols_res = st.columns(3 if (use_mlp and use_rf) else 2)
                idx_c = 0
                if "mlp_clipped" in preds:
                    score_mlp = float(preds["mlp_clipped"][0])
                    band_lbl, band_col, band_note = interpret_anxiety_band(score_mlp)
                    with cols_res[idx_c]:
                        st.metric("Prediksi MLP (Deep Learning)", f"{score_mlp:.2f} / 100")
                        st.markdown(f"<span style='color:{band_col};font-weight:700'>{band_lbl}</span>", unsafe_allow_html=True)
                        st.caption(band_note)
                    idx_c += 1

                if "rf_clipped" in preds:
                    score_rf = float(preds["rf_clipped"][0])
                    band_lbl, band_col, band_note = interpret_anxiety_band(score_rf)
                    with cols_res[idx_c]:
                        st.metric("Prediksi Random Forest (Baseline)", f"{score_rf:.2f} / 100")
                        st.markdown(f"<span style='color:{band_col};font-weight:700'>{band_lbl}</span>", unsafe_allow_html=True)
                        st.caption(band_note)
                    idx_c += 1

                if actual_reference is not None:
                    with cols_res[idx_c]:
                        st.metric("Skor Aktual (Data Uji)", f"{actual_reference:.2f} / 100")
                        if "mlp_clipped" in preds:
                            st.caption(f"Selisih absolut MLP: {abs(actual_reference - float(preds['mlp_clipped'][0])):.2f} poin")
                        if "rf_clipped" in preds:
                            st.caption(f"Selisih absolut RF: {abs(actual_reference - float(preds['rf_clipped'][0])):.2f} poin")

                # Visualisasi gauge skor utama
                primary_score = float(preds["mlp_clipped"][0]) if "mlp_clipped" in preds else float(preds["rf_clipped"][0])
                primary_name = "MLP Regressor (Deep Learning)" if "mlp_clipped" in preds else "Random Forest (Baseline)"
                fig_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=primary_score,
                        title={"text": f"Skor Prediksi — {primary_name}"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#1f77b4"},
                            "steps": [
                                {"range": [0, 33], "color": "#e8f5e9"},
                                {"range": [33, 66], "color": "#fff3e0"},
                                {"range": [66, 100], "color": "#ffebee"},
                            ],
                        },
                    )
                )
                fig_g.update_layout(height=280, margin=dict(t=50, b=10))
                st.plotly_chart(fig_g, use_container_width=True)

                if grp_df is not None:
                    st.markdown("**Kontribusi Relatif Kelompok Fitur pada Model Global (Permutation Importance)**")
                    fig_bar = px.bar(
                        grp_df,
                        x="group_label",
                        y="mlp_test_pct" if "mlp_clipped" in preds else "rf_test_pct",
                        text_auto=".1f",
                        labels={"group_label": "Kelompok Fitur", "mlp_test_pct": "Kontribusi (%)", "rf_test_pct": "Kontribusi (%)"},
                        color="group_label",
                    )
                    fig_bar.update_layout(height=260, showlegend=False)
                    st.plotly_chart(fig_bar, use_container_width=True)

            else:
                # Batch output
                out_df = input_df.copy()
                if "mlp_clipped" in preds:
                    out_df["pred_anxiety_mlp"] = preds["mlp_clipped"].round(2)
                    out_df["kategori_mlp"] = [interpret_anxiety_band(float(v))[0] for v in preds["mlp_clipped"]]
                if "rf_clipped" in preds:
                    out_df["pred_anxiety_rf"] = preds["rf_clipped"].round(2)
                    out_df["kategori_rf"] = [interpret_anxiety_band(float(v))[0] for v in preds["rf_clipped"]]

                show_cols = [c for c in ["participant_id", "date", "anxiety", "pred_anxiety_mlp", "kategori_mlp", "pred_anxiety_rf", "kategori_rf"] if c in out_df.columns]
                st.dataframe(out_df[show_cols], use_container_width=True)

                csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Unduh Hasil Prediksi (CSV)",
                    data=csv_bytes,
                    file_name="hasil_prediksi_kecemasan_ssaqs.csv",
                    mime="text/csv",
                )


# ------------------------------------------------------------------------------
# HALAMAN 3: PERBANDINGAN 4 SKENARIO & DIAGNOSIS C4 (UAS DL)
# ------------------------------------------------------------------------------
elif page == "3. Perbandingan Skenario & Diagnosis C4":
    st.title("Perbandingan 4 Skenario & Diagnosis Kinerja Model (C4)")
    st.caption("Bukti autentik evaluasi multi-metrik (MAE, RMSE, R²), kurva training–validation, controlled improvement, dan analisis residual.")

    comp_df = load_result_csv("scenario_comparison.csv")
    ctrl_df = load_result_csv("controlled_experiments.csv")
    hist_df = load_result_csv("training_history_mlp.csv")
    pred_df = load_result_csv("test_predictions.csv")

    if comp_df is None:
        st.warning("Berkas `results/scenario_comparison.csv` belum ditemukan di folder `results/`.")
    else:
        st.markdown("### 1. Perbandingan Kinerja 4 Skenario Fitur × 4 Model")
        metric_view = st.selectbox(
            "Pilih Metrik Grafik",
            options=["test_MAE", "test_RMSE", "test_R2", "val_MAE", "val_RMSE", "val_R2"],
            index=0,
        )
        fig_sc = px.bar(
            comp_df,
            x="scenario_label",
            y=metric_view,
            color="model",
            barmode="group",
            text_auto=".2f",
            labels={"scenario_label": "Skenario Fitur", metric_view: metric_view.replace("_", " "), "model": "Model"},
        )
        fig_sc.update_layout(height=420)
        st.plotly_chart(fig_sc, use_container_width=True)

        st.dataframe(
            comp_df[["scenario_label", "model", "val_MAE", "val_RMSE", "val_R2", "test_MAE", "test_RMSE", "test_R2"]].round(3),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("### 2. Diagnosis Kurva Training–Validation & *Controlled Improvement* MLP (PPT P09–P10)")

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        if hist_df is not None:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["loss"], mode="lines", name="Train Loss (MSE)"))
            fig_loss.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines", name="Val Loss (MSE)"))
            fig_loss.update_layout(
                title="Kurva Loss — MLP Tuned (Skenario Gabungan)",
                xaxis_title="Epoch",
                yaxis_title="MSE Loss",
                height=360,
            )
            st.plotly_chart(fig_loss, use_container_width=True)
        elif (FIGURES_DIR / "mlp_baseline_learning_curves.png").exists():
            st.image(str(FIGURES_DIR / "mlp_baseline_learning_curves.png"), caption="Kurva Training–Validation MLP Baseline")
        else:
            st.info("Berkas `results/training_history_mlp.csv` belum tersedia.")

    with col_h2:
        if hist_df is not None and "mae" in hist_df.columns:
            fig_mae = go.Figure()
            fig_mae.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["mae"], mode="lines", name="Train MAE"))
            fig_mae.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_mae"], mode="lines", name="Val MAE"))
            fig_mae.update_layout(
                title="Kurva MAE — MLP Tuned (Skenario Gabungan)",
                xaxis_title="Epoch",
                yaxis_title="MAE (skala 0–100)",
                height=360,
            )
            st.plotly_chart(fig_mae, use_container_width=True)

    if ctrl_df is not None:
        st.markdown("**Log *Single-Factor Controlled Experiments* (Skenario 4 — *Fair Start*, Keputusan Berbasis Validation Saja):**")
        st.dataframe(
            ctrl_df[["run_id", "changed_factor", "best_epoch", "stop_epoch", "train_MAE", "val_MAE", "gap_MAE", "val_RMSE", "val_R2", "status"]].round(3),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            "**Bounded Conclusion (C4):** Pada diagnosis awal, MLP Baseline (`64–32`, `Dropout=0`) menunjukkan *generalization gap* "
            "yang melebar setelah epoch terbaik (`gap_MAE = 4,11`). Intervensi terkontrol **`Dropout(0.2)`** menekan `gap_MAE` "
            "hampir separuhnya (`2,54`) dan memperbaiki Test MAE pada **seluruh 4 skenario fitur** dibanding MLP Baseline. "
            "Nilai R² harian yang moderat mencerminkan sifat ekologis kecemasan mahasiswa yang turut dipengaruhi faktor eksternal non-fisiologis (mis. jadwal ujian akhir)."
        )

    st.divider()
    st.markdown("### 3. Analisis Residual & *Prediction-Level Evidence* (Hold-Out Test Set)")
    if pred_df is not None:
        c_r1, c_r2 = st.columns(2)
        with c_r1:
            fig_p1 = px.scatter(
                pred_df,
                x="actual_anxiety",
                y="pred_mlp_tuned",
                opacity=0.65,
                title="Test: Actual vs Predicted — MLP Tuned",
                labels={"actual_anxiety": "Actual Anxiety (0–100)", "pred_mlp_tuned": "Predicted Anxiety"},
            )
            fig_p1.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color="red", dash="dash"))
            fig_p1.update_layout(height=360)
            st.plotly_chart(fig_p1, use_container_width=True)

        with c_r2:
            fig_p2 = px.scatter(
                pred_df,
                x="actual_anxiety",
                y="pred_rf_tuned",
                opacity=0.65,
                title="Test: Actual vs Predicted — RF Tuned",
                labels={"actual_anxiety": "Actual Anxiety (0–100)", "pred_rf_tuned": "Predicted Anxiety"},
                color_discrete_sequence=["#2ca02c"],
            )
            fig_p2.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color="red", dash="dash"))
            fig_p2.update_layout(height=360)
            st.plotly_chart(fig_p2, use_container_width=True)

        with st.expander("Lihat tabel lengkap Prediction-Level Evidence (`test_predictions.csv` — 0 error dihapus)"):
            st.dataframe(pred_df.round(2), use_container_width=True)
    else:
        st.info("Berkas `results/test_predictions.csv` belum tersedia.")


# ------------------------------------------------------------------------------
# HALAMAN 4: ANALISIS KONTRIBUSI FITUR (PERMUTATION IMPORTANCE)
# ------------------------------------------------------------------------------
elif page == "4. Analisis Kontribusi Fitur":
    st.title("Analisis Kontribusi Kelompok & Fitur Individual")
    st.caption("Menjawab Rumusan Masalah ke-2 menggunakan Permutation Importance (model-agnostic) lintas MLP dan Random Forest.")

    grp_df = load_result_csv("group_feature_importance.csv")
    fi_df = load_result_csv("feature_importance.csv")

    if grp_df is None or fi_df is None:
        st.warning("Berkas `results/group_feature_importance.csv` dan `results/feature_importance.csv` belum ditemukan di folder `results/`.")
    else:
        st.markdown("### 1. Agregasi Kontribusi 3 Kelompok Fitur Utama (Tidur, HRV, Aktivitas Fisik)")
        fig_grp = px.bar(
            grp_df,
            x="group_label",
            y=["mlp_test_pct", "rf_test_pct", "rf_mdi_pct"],
            barmode="group",
            text_auto=".1f",
            labels={"group_label": "Kelompok Fitur", "value": "Proporsi Kontribusi (%)", "variable": "Metode"},
        )
        rename_map = {
            "mlp_test_pct": "MLP Tuned — Perm. Imp. Test (%)",
            "rf_test_pct": "RF Tuned — Perm. Imp. Test (%)",
            "rf_mdi_pct": "RF Tuned — MDI (%)",
        }
        fig_grp.for_each_trace(lambda t: t.update(name=rename_map.get(t.name, t.name)))
        fig_grp.update_layout(height=400, legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_grp, use_container_width=True)

        st.dataframe(
            grp_df[["group_label", "n_features", "mlp_test_pct", "rf_test_pct", "mlp_val_pct", "rf_val_pct", "rf_mdi_pct"]].round(2),
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.markdown("### 2. Peringkat Fitur Individual Paling Berpengaruh")
        c_f1, c_f2, c_f3 = st.columns(3)
        with c_f1:
            sort_by = st.selectbox(
                "Urutkan berdasarkan",
                options=["mlp_test_imp", "rf_test_imp", "rf_mdi_imp"],
                format_func=lambda x: {
                    "mlp_test_imp": "MLP Tuned — Permutation Importance (ΔMAE)",
                    "rf_test_imp": "RF Tuned — Permutation Importance (ΔMAE)",
                    "rf_mdi_imp": "RF Tuned — MDI Importance",
                }[x],
            )
        with c_f2:
            grp_filter = st.multiselect(
                "Filter Kelompok Fitur",
                options=["sleep", "hrv", "activity"],
                default=["sleep", "hrv", "activity"],
                format_func=lambda g: GROUP_LABELS[g],
            )
        with c_f3:
            top_n = st.slider("Jumlah Top-N Fitur", min_value=5, max_value=len(fi_df), value=12)

        filtered = fi_df[fi_df["group"].isin(grp_filter)].sort_values(sort_by, ascending=False).head(top_n).copy()
        filtered["group_label"] = filtered["group"].map(GROUP_LABELS)

        fig_ind = px.bar(
            filtered.iloc[::-1],
            x=sort_by,
            y="feature",
            color="group_label",
            orientation="h",
            title=f"Top-{len(filtered)} Fitur Individual",
            labels={"feature": "Nama Fitur", sort_by: "Skor Kepentingan", "group_label": "Kelompok"},
        )
        fig_ind.update_layout(height=max(380, len(filtered) * 32))
        st.plotly_chart(fig_ind, use_container_width=True)

        with st.expander("Lihat tabel lengkap seluruh 27 fitur"):
            st.dataframe(fi_df.round(4), use_container_width=True, hide_index=True)

        st.info(
            "**Batasan Interpretasi Ilmiah:** Skor *Permutation Importance* menunjukkan **kontribusi prediktif** "
            "suatu fitur di dalam model ML/DL, bukan bukti hubungan sebab-akibat (*kausalitas*) klinis. "
            "Peringkat **HRV > Aktivitas Fisik > Tidur** konsisten di kedua model; kecilnya kontribusi Tidur "
            "juga berkaitan dengan jumlah fitur tidur pada berkas `sleep.csv` SSAQS yang hanya memuat 2 variabel ringkas (`overall_score` dan `deep_sleep_in_minutes`)."
        )
