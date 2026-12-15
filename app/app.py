"""Prototipe Aplikasi Web Streamlit (Versi Sederhana & Mudah Dipahami)
Sistem Prediksi Skor Kecemasan Harian Mahasiswa — Dataset SSAQS
Model: Multilayer Perceptron / MLP (Deep Learning) + Random Forest (Baseline ML)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Muat app/utils.py secara eksplisit agar bebas bentrok nama modul & cache hot-reload Streamlit Cloud
_UTILS_PATH = Path(__file__).resolve().parent / "utils.py"
_SPEC = importlib.util.spec_from_file_location("ssaqs_app_utils", _UTILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_utils = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_utils)

DISCLAIMER_TEXT = _utils.DISCLAIMER_TEXT
GROUP_LABELS = _utils.GROUP_LABELS
build_27_features_from_simple_inputs = _utils.build_27_features_from_simple_inputs
check_artifacts = _utils.check_artifacts
interpret_anxiety_band = _utils.interpret_anxiety_band
load_models_and_preprocessor = _utils.load_models_and_preprocessor
load_result_csv = _utils.load_result_csv
predict_anxiety = _utils.predict_anxiety
validate_input_dataframe = _utils.validate_input_dataframe

# ------------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Kecemasan Mahasiswa (SSAQS)",
    page_icon="🧠",
    layout="centered",
)


@st.cache_resource(show_spinner="Memuat model MLP & Random Forest...")
def get_cached_models():
    return load_models_and_preprocessor()


# ------------------------------------------------------------------------------
# HEADER SINGKAT & DISCLAIMER
# ------------------------------------------------------------------------------
st.title("🧠 Prediksi Skor Kecemasan Harian Mahasiswa")
st.caption(
    "Berdasarkan data wearable (Tidur, HRV, Aktivitas Fisik) — Dataset SSAQS • "
    "Model: **MLP (Deep Learning)** & **Random Forest (Baseline)**"
)
st.warning(f"⚠️ {DISCLAIMER_TEXT}")

artifact_status = check_artifacts()
if not artifact_status["models_ready"]:
    st.error("Folder `models/` belum lengkap. Pastikan 4 berkas model sudah ada di repositori.")
    st.stop()

mlp_model, rf_model, preprocessor, metadata = get_cached_models()
feature_order = metadata["feature_order"]
feature_stats = metadata["feature_stats_train"]

comp_df = load_result_csv("scenario_comparison.csv")
ctrl_df = load_result_csv("controlled_experiments.csv")
hist_df = load_result_csv("training_history_mlp.csv")
grp_df = load_result_csv("group_feature_importance.csv")
fi_df = load_result_csv("feature_importance.csv")
sample_df = load_result_csv("sample_test_inputs.csv")

# ------------------------------------------------------------------------------
# 3 TAB UTAMA YANG SEDERHANA & MUDAH DIJELASKAN
# ------------------------------------------------------------------------------
tab_pred, tab_eval, tab_feat = st.tabs([
    "🔮 1. Prediksi Kecemasan",
    "📊 2. Performa Model (MLP vs RF)",
    "🏆 3. Kontribusi Fitur",
])

# ==============================================================================
# TAB 1: PREDIKSI KECEMASAN (6 INPUT SEDERHANA + OPSI LANJUTAN TERSEMBUNYI)
# ==============================================================================
with tab_pred:
    st.subheader("Masukkan 6 Data Harian dari Jam Pintar (Wearable)")
    st.caption(
        "Cukup isi **6 indikator utama** (2 Tidur, 2 HRV, 2 Aktivitas). "
        "Sisa fitur turunan model (total 27 fitur) otomatis disesuaikan dari median data latih."
    )

    # Preset 1-klik untuk demo cepat
    if "simple_vals" not in st.session_state:
        st.session_state["simple_vals"] = {
            "sleep_score": 77.0,
            "deep_sleep": 78.0,
            "rmssd": 68.5,
            "lf_hf": 1.8,
            "steps": 8860.0,
            "mvpa": 65.0,
        }

    p1, p2, p3 = st.columns(3)
    if p1.button("😌 Contoh Kondisi Baik", use_container_width=True):
        st.session_state["simple_vals"] = {
            "sleep_score": 88.0,
            "deep_sleep": 110.0,
            "rmssd": 95.0,
            "lf_hf": 1.1,
            "steps": 13500.0,
            "mvpa": 110.0,
        }
        st.rerun()
    if p2.button("😐 Contoh Normal", use_container_width=True):
        st.session_state["simple_vals"] = {
            "sleep_score": 77.0,
            "deep_sleep": 78.0,
            "rmssd": 68.5,
            "lf_hf": 1.8,
            "steps": 8860.0,
            "mvpa": 65.0,
        }
        st.rerun()
    if p3.button("😟 Contoh Kurang Baik", use_container_width=True):
        st.session_state["simple_vals"] = {
            "sleep_score": 52.0,
            "deep_sleep": 35.0,
            "rmssd": 28.0,
            "lf_hf": 4.5,
            "steps": 2500.0,
            "mvpa": 10.0,
        }
        st.rerun()

    sv = st.session_state["simple_vals"]

    with st.form("simple_prediction_form"):
        c_tidur, c_hrv, c_akt = st.columns(3)

        with c_tidur:
            st.markdown("**😴 Tidur**")
            sleep_score = st.number_input(
                "Skor Tidur (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=float(sv["sleep_score"]),
                step=1.0,
                help="Nilai kualitas tidur dari Fitbit (normal: ~77).",
            )
            deep_sleep = st.number_input(
                "Tidur Dalam (menit)",
                min_value=0.0,
                max_value=300.0,
                value=float(sv["deep_sleep"]),
                step=5.0,
                help="Durasi deep sleep semalam dalam menit (normal: ~78 menit).",
            )

        with c_hrv:
            st.markdown("**❤️ HRV (Detak Jantung)**")
            rmssd = st.number_input(
                "HRV RMSSD (ms)",
                min_value=5.0,
                max_value=250.0,
                value=float(sv["rmssd"]),
                step=1.0,
                help="Makin tinggi umumnya makin rileks (normal mahasiswa: ~68 ms).",
            )
            lf_hf = st.number_input(
                "Rasio LF/HF",
                min_value=0.1,
                max_value=20.0,
                value=float(sv["lf_hf"]),
                step=0.1,
                help="Keseimbangan saraf otonom; makin tinggi cenderung makin tegang (normal: ~1,8).",
            )

        with c_akt:
            st.markdown("**🏃 Aktivitas Fisik**")
            steps = st.number_input(
                "Total Langkah / Hari",
                min_value=0.0,
                max_value=50000.0,
                value=float(sv["steps"]),
                step=500.0,
                help="Jumlah langkah harian (normal mahasiswa: ~8.800 langkah).",
            )
            mvpa = st.number_input(
                "Aktivitas Aktif (menit)",
                min_value=0.0,
                max_value=600.0,
                value=float(sv["mvpa"]),
                step=5.0,
                help="Durasi gerak sedang–berat/olahraga harian dalam menit (normal: ~65 menit).",
            )

        run_simple = st.form_submit_button("🔮 Prediksi Skor Kecemasan", type="primary", use_container_width=True)

    # Hasil Prediksi Mode Sederhana
    if run_simple:
        df_27 = build_27_features_from_simple_inputs(
            sleep_score=sleep_score,
            deep_sleep_min=deep_sleep,
            hrv_rmssd_mean=rmssd,
            hrv_lf_hf_ratio=lf_hf,
            steps_total=steps,
            mvpa_minutes=mvpa,
            metadata=metadata,
        )
        preds = predict_anxiety(df_27, preprocessor, mlp_model=mlp_model, rf_model=rf_model)
        score_mlp = float(preds["mlp_clipped"][0])
        score_rf = float(preds["rf_clipped"][0])
        band_lbl, band_col, band_note = interpret_anxiety_band(score_mlp)

        st.divider()
        st.subheader("Hasil Prediksi")

        m1, m2 = st.columns(2)
        with m1:
            st.metric("MLP Regressor (Deep Learning — Utama)", f"{score_mlp:.1f} / 100")
            st.markdown(f"<span style='color:{band_col};font-weight:700'>{band_lbl}</span>", unsafe_allow_html=True)
        with m2:
            st.metric("Random Forest (Baseline ML)", f"{score_rf:.1f} / 100")
            st.caption(f"Selisih MLP vs RF: {abs(score_mlp - score_rf):.1f} poin")

        st.info(band_note)

        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score_mlp,
                title={"text": "Skor Kecemasan Harian (MLP Deep Learning)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": band_col},
                    "steps": [
                        {"range": [0, 33], "color": "#e8f5e9"},
                        {"range": [33, 66], "color": "#fff3e0"},
                        {"range": [66, 100], "color": "#ffebee"},
                    ],
                },
            )
        )
        fig_g.update_layout(height=250, margin=dict(t=45, b=5))
        st.plotly_chart(fig_g, use_container_width=True)

    # Opsi Lanjutan (terlipat rapi agar layar utama tetap simpel)
    st.divider()
    with st.expander("⚙️ Opsi Lanjutan: Uji Sampel Data Asli & Unggah CSV (27 Fitur Lengkap)"):
        adv_tab1, adv_tab2 = st.tabs(["Uji Sampel Data Uji Asli", "Unggah CSV (Banyak Hari)"])

        with adv_tab1:
            if sample_df is not None and len(sample_df) > 0:
                idx_s = st.selectbox(
                    "Pilih sampel asli dari Hold-Out Test Set (27 fitur lengkap):",
                    options=list(range(len(sample_df))),
                    format_func=lambda i: (
                        f"Sampel #{i + 1} — Partisipan {int(sample_df.loc[i, 'participant_id'])} "
                        f"({sample_df.loc[i, 'date']}) | Aktual = {sample_df.loc[i, 'anxiety']:.0f}"
                    ),
                )
                if st.button("Prediksi Sampel Uji Asli", use_container_width=True):
                    row_27 = sample_df.iloc[[idx_s]][feature_order]
                    actual_val = float(sample_df.loc[idx_s, "anxiety"])
                    p_sample = predict_anxiety(row_27, preprocessor, mlp_model=mlp_model, rf_model=rf_model)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Prediksi MLP", f"{float(p_sample['mlp_clipped'][0]):.1f}")
                    c2.metric("Prediksi RF", f"{float(p_sample['rf_clipped'][0]):.1f}")
                    c3.metric("Skor Aktual", f"{actual_val:.1f}")
            else:
                st.info("Berkas `results/sample_test_inputs.csv` belum tersedia.")

        with adv_tab2:
            template_row = {col: round(float(feature_stats[col]["median"]), 4) for col in feature_order}
            template_csv = pd.DataFrame([template_row]).to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Unduh Template CSV (27 Fitur)",
                data=template_csv,
                file_name="template_input_ssaqs.csv",
                mime="text/csv",
            )
            uploaded = st.file_uploader("Unggah berkas CSV harian (27 kolom)", type=["csv"])
            if uploaded is not None:
                try:
                    up_df = pd.read_csv(uploaded)
                    ok, errs, aligned = validate_input_dataframe(up_df, feature_order)
                    if not ok:
                        for e in errs:
                            st.error(e)
                    else:
                        p_batch = predict_anxiety(aligned, preprocessor, mlp_model=mlp_model, rf_model=rf_model)
                        out_df = up_df.copy()
                        out_df["pred_mlp"] = p_batch["mlp_clipped"].round(2)
                        out_df["pred_rf"] = p_batch["rf_clipped"].round(2)
                        st.dataframe(out_df[["pred_mlp", "pred_rf"]], use_container_width=True)
                        st.download_button(
                            "⬇️ Unduh Hasil Prediksi CSV",
                            data=out_df.to_csv(index=False).encode("utf-8"),
                            file_name="hasil_prediksi_ssaqs.csv",
                            mime="text/csv",
                        )
                except Exception as exc:
                    st.error(f"Gagal membaca CSV: {exc}")


# ==============================================================================
# TAB 2: PERFORMA MODEL (RINGKAS & SIAP PRESENTASI UAS DL)
# ==============================================================================
with tab_eval:
    st.subheader("Ringkasan Hasil Evaluasi Model")
    k1, k2, k3 = st.columns(3)
    k1.metric("Dataset SSAQS", "1.505 Hari", "32 mahasiswa (70/15/15)")
    k2.metric("MLP Tuned (Test MAE)", "24,43", "-0,55 vs Baseline", delta_color="inverse")
    k3.metric("RF Tuned (Test MAE)", "24,71", "Baseline ML Tabular")

    if comp_df is not None:
        st.markdown("#### Perbandingan 4 Skenario Fitur (Hold-Out Test MAE — makin kecil makin baik)")
        sub_c = comp_df[comp_df["model"].isin(["RF_Tuned", "MLP_Baseline", "MLP_Tuned"])]
        fig_sc = px.bar(
            sub_c,
            x="scenario_label",
            y="test_MAE",
            color="model",
            barmode="group",
            text_auto=".2f",
            labels={"scenario_label": "Skenario", "test_MAE": "Test MAE (skala 0–100)", "model": "Model"},
        )
        fig_sc.update_layout(height=360, legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_sc, use_container_width=True)

    if hist_df is not None:
        st.markdown("#### Kurva Training vs Validation — MLP Tuned (`Dropout 0.2`)")
        fig_l = go.Figure()
        fig_l.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["loss"], mode="lines", name="Train Loss (MSE)"))
        fig_l.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines", name="Val Loss (MSE)"))
        fig_l.update_layout(height=300, xaxis_title="Epoch", yaxis_title="MSE Loss")
        st.plotly_chart(fig_l, use_container_width=True)

    st.info(
        "**Kesimpulan Singkat (C4):** Penambahan **`Dropout(0.2)`** pada MLP menekan *generalization gap* "
        "(`gap_MAE`: `4,11` → `2,54`) dan memperbaiki Test MAE pada **semua 4 skenario fitur** dibanding MLP Baseline."
    )

    with st.expander("Lihat Tabel Lengkap 4 Skenario & Eksperimen Terkontrol (Detail UAS DL)"):
        if comp_df is not None:
            st.markdown("**Tabel 4 Skenario × 4 Model:**")
            st.dataframe(
                comp_df[["scenario_label", "model", "val_MAE", "test_MAE", "test_RMSE", "test_R2"]].round(3),
                use_container_width=True,
                hide_index=True,
            )
        if ctrl_df is not None:
            st.markdown("**Log Controlled Experiments MLP (Fair Start):**")
            st.dataframe(
                ctrl_df[["run_id", "changed_factor", "val_MAE", "gap_MAE", "val_RMSE", "status"]].round(3),
                use_container_width=True,
                hide_index=True,
            )


# ==============================================================================
# TAB 3: KONTRIBUSI 3 KELOMPOK FITUR (JAWABAN RUMUSAN MASALAH TA)
# ==============================================================================
with tab_feat:
    st.subheader("Kelompok Fitur Mana yang Paling Berpengaruh?")

    if grp_df is not None:
        fig_grp = px.bar(
            grp_df,
            x="group_label",
            y=["mlp_test_pct", "rf_test_pct"],
            barmode="group",
            text_auto=".1f",
            labels={"group_label": "Kelompok Fitur", "value": "Kontribusi (%)", "variable": "Model"},
            color_discrete_sequence=["#1f77b4", "#2ca02c"],
        )
        fig_grp.for_each_trace(
            lambda t: t.update(name="MLP (Deep Learning)" if t.name == "mlp_test_pct" else "Random Forest (Baseline)")
        )
        fig_grp.update_layout(height=360, legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_grp, use_container_width=True)

        st.success(
            "**Urutan Kontribusi Konsisten di Kedua Model:**  \n"
            "1. **HRV (Heart Rate Variability):** `54,2%` (MLP) / `72,0%` (RF)  \n"
            "2. **Aktivitas Fisik:** `44,1%` (MLP) / `26,3%` (RF)  \n"
            "3. **Tidur:** `1,7%` (MLP) / `1,8%` (RF) *(berkas `sleep.csv` hanya memuat 2 fitur ringkas)*"
        )

    if fi_df is not None:
        st.markdown("#### 5 Fitur Individual Teratas (MLP Permutation Importance)")
        top5 = fi_df.head(5).copy()
        top5["Kelompok"] = top5["group"].map(GROUP_LABELS)
        st.dataframe(
            top5[["feature", "Kelompok", "mlp_test_imp", "rf_test_imp"]].rename(
                columns={"feature": "Fitur", "mlp_test_imp": "Skor MLP (ΔMAE)", "rf_test_imp": "Skor RF (ΔMAE)"}
            ).round(4),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "*Catatan: Permutation Importance menunjukkan kontribusi prediktif di dalam model, "
        "bukan bukti hubungan sebab-akibat (kausalitas) klinis.*"
    )

st.divider()
st.caption("Muhammad Dzaki Nugraha (23416255201139) • Teknik Informatika (Data Sains/Mahadata) • UBP Karawang (2026)")
