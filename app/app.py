"""Aplikasi Web Streamlit — Sistem Prediksi Skor Kecemasan Harian Mahasiswa
Dataset: SSAQS | Model: Multilayer Perceptron (MLP) & Random Forest
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Muat app/utils.py secara eksplisit agar bebas bentrok nama modul & cache hot-reload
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
# KONFIGURASI HALAMAN & GAYA MINIMALIS
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Kecemasan Mahasiswa (SSAQS)",
    layout="centered",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
            max-width: 860px;
        }
        .app-header {
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 0.85rem;
            margin-bottom: 1rem;
        }
        .app-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0;
            line-height: 1.25;
        }
        .app-subtitle {
            font-size: 0.92rem;
            color: #475569;
            margin-top: 0.3rem;
            margin-bottom: 0;
        }
        .disclaimer-box {
            background-color: #f8fafc;
            border-left: 3px solid #64748b;
            padding: 0.7rem 0.95rem;
            border-radius: 4px;
            font-size: 0.86rem;
            color: #334155;
            margin-bottom: 1.1rem;
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button {
            background-color: #1e3a5f;
            color: #ffffff;
            border: 1px solid #1e3a5f;
            border-radius: 6px;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover {
            background-color: #152b47;
            border-color: #152b47;
            color: #ffffff;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            color: #1e3a5f !important;
        }
        .footer-note {
            border-top: 1px solid #e2e8f0;
            margin-top: 2rem;
            padding-top: 0.8rem;
            font-size: 0.8rem;
            color: #64748b;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model...")
def get_cached_models():
    return load_models_and_preprocessor()


# ------------------------------------------------------------------------------
# HEADER & CATATAN BATASAN
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <p class="app-title">Prediksi Skor Kecemasan Harian Mahasiswa</p>
        <p class="app-subtitle">Berbasis data wearable (Tidur, HRV, Aktivitas Fisik) &bull; Dataset SSAQS &bull; MLP &amp; Random Forest</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(f'<div class="disclaimer-box"><strong>Catatan:</strong> {DISCLAIMER_TEXT}</div>', unsafe_allow_html=True)

artifact_status = check_artifacts()
if not artifact_status["models_ready"]:
    st.error("Folder `models/` belum lengkap. Pastikan 4 berkas model sudah tersedia di repositori.")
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
# 3 TAB UTAMA
# ------------------------------------------------------------------------------
tab_pred, tab_eval, tab_feat = st.tabs([
    "Prediksi",
    "Evaluasi Model",
    "Kontribusi Fitur",
])

# ==============================================================================
# TAB 1: PREDIKSI
# ==============================================================================
with tab_pred:
    st.markdown("#### Input Data Harian Wearable")
    st.caption(
        "Masukkan 6 nilai indikator utama di bawah ini. "
        "Fitur turunan lainnya (total 27 fitur) otomatis disesuaikan menggunakan median data latih."
    )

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
    if p1.button("Contoh: Kondisi Baik", use_container_width=True):
        st.session_state["simple_vals"] = {
            "sleep_score": 88.0,
            "deep_sleep": 110.0,
            "rmssd": 95.0,
            "lf_hf": 1.1,
            "steps": 13500.0,
            "mvpa": 110.0,
        }
        st.rerun()
    if p2.button("Contoh: Normal", use_container_width=True):
        st.session_state["simple_vals"] = {
            "sleep_score": 77.0,
            "deep_sleep": 78.0,
            "rmssd": 68.5,
            "lf_hf": 1.8,
            "steps": 8860.0,
            "mvpa": 65.0,
        }
        st.rerun()
    if p3.button("Contoh: Kurang Baik", use_container_width=True):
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
            st.markdown("**Tidur**")
            sleep_score = st.number_input(
                "Skor Tidur (0-100)",
                min_value=0.0,
                max_value=100.0,
                value=float(sv["sleep_score"]),
                step=1.0,
                help="Kualitas tidur dari Fitbit (nilai tengah mahasiswa: 77).",
            )
            deep_sleep = st.number_input(
                "Tidur Dalam (menit)",
                min_value=0.0,
                max_value=300.0,
                value=float(sv["deep_sleep"]),
                step=5.0,
                help="Durasi deep sleep semalam dalam menit (nilai tengah: 78 menit).",
            )

        with c_hrv:
            st.markdown("**HRV (Detak Jantung)**")
            rmssd = st.number_input(
                "HRV RMSSD (ms)",
                min_value=5.0,
                max_value=250.0,
                value=float(sv["rmssd"]),
                step=1.0,
                help="Variabilitas jeda detak jantung; nilai lebih tinggi umumnya lebih rileks (median: 68,5 ms).",
            )
            lf_hf = st.number_input(
                "Rasio LF/HF",
                min_value=0.1,
                max_value=20.0,
                value=float(sv["lf_hf"]),
                step=0.1,
                help="Perbandingan frekuensi rendah dan tinggi; nilai tinggi cenderung menandakan ketegangan (median: 1,8).",
            )

        with c_akt:
            st.markdown("**Aktivitas Fisik**")
            steps = st.number_input(
                "Total Langkah / Hari",
                min_value=0.0,
                max_value=50000.0,
                value=float(sv["steps"]),
                step=500.0,
                help="Jumlah langkah harian (median mahasiswa: 8.860 langkah).",
            )
            mvpa = st.number_input(
                "Aktivitas Aktif (menit)",
                min_value=0.0,
                max_value=600.0,
                value=float(sv["mvpa"]),
                step=5.0,
                help="Durasi aktivitas sedang hingga berat dalam menit (median: 65 menit).",
            )

        run_simple = st.form_submit_button("Hitung Prediksi", type="primary", use_container_width=True)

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
        st.markdown("#### Hasil Prediksi")

        m1, m2 = st.columns(2)
        with m1:
            st.metric("MLP (Model Utama)", f"{score_mlp:.1f} / 100")
            st.markdown(f"<span style='color:{band_col};font-weight:600'>{band_lbl}</span>", unsafe_allow_html=True)
        with m2:
            st.metric("Random Forest (Pembanding)", f"{score_rf:.1f} / 100")
            st.caption(f"Selisih kedua model: {abs(score_mlp - score_rf):.1f} poin")

        st.caption(band_note)

        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score_mlp,
                title={"text": "Skor Kecemasan Harian (0 - 100)", "font": {"size": 15}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1e3a5f"},
                    "steps": [
                        {"range": [0, 33], "color": "#eef6f0"},
                        {"range": [33, 66], "color": "#fef6e7"},
                        {"range": [66, 100], "color": "#fdecec"},
                    ],
                },
            )
        )
        fig_g.update_layout(height=230, margin=dict(t=40, b=5, l=20, r=20))
        st.plotly_chart(fig_g, use_container_width=True)

    with st.expander("Opsi Lanjutan: Uji Sampel Data Asli & Unggah CSV (27 Fitur)"):
        adv_tab1, adv_tab2 = st.tabs(["Sampel Data Uji", "Unggah CSV"])

        with adv_tab1:
            if sample_df is not None and len(sample_df) > 0:
                idx_s = st.selectbox(
                    "Pilih data dari hold-out test set (27 fitur lengkap):",
                    options=list(range(len(sample_df))),
                    format_func=lambda i: (
                        f"Sampel #{i + 1} - Partisipan {int(sample_df.loc[i, 'participant_id'])} "
                        f"({sample_df.loc[i, 'date']}) | Aktual: {sample_df.loc[i, 'anxiety']:.0f}"
                    ),
                )
                if st.button("Prediksi Sampel Uji", use_container_width=True):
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
                "Unduh Template CSV (27 Fitur)",
                data=template_csv,
                file_name="template_input_ssaqs.csv",
                mime="text/csv",
            )
            uploaded = st.file_uploader("Pilih berkas CSV harian", type=["csv"])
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
                            "Unduh Hasil Prediksi CSV",
                            data=out_df.to_csv(index=False).encode("utf-8"),
                            file_name="hasil_prediksi_ssaqs.csv",
                            mime="text/csv",
                        )
                except Exception as exc:
                    st.error(f"Gagal membaca CSV: {exc}")


# ==============================================================================
# TAB 2: EVALUASI MODEL
# ==============================================================================
with tab_eval:
    st.markdown("#### Ringkasan Evaluasi Model")
    k1, k2, k3 = st.columns(3)
    k1.metric("Data Harian SSAQS", "1.505 baris", "32 partisipan (split 70/15/15)")
    k2.metric("MLP Tuned (Test MAE)", "24,43", "-0,55 dari baseline", delta_color="inverse")
    k3.metric("RF Tuned (Test MAE)", "24,71", "Baseline tabular")

    if comp_df is not None:
        st.markdown("**Perbandingan 4 Skenario Fitur (Test MAE)**")
        sub_c = comp_df[comp_df["model"].isin(["RF_Tuned", "MLP_Baseline", "MLP_Tuned"])]
        fig_sc = px.bar(
            sub_c,
            x="scenario_label",
            y="test_MAE",
            color="model",
            barmode="group",
            text_auto=".2f",
            labels={"scenario_label": "Skenario", "test_MAE": "Test MAE", "model": "Model"},
            color_discrete_map={
                "RF_Tuned": "#0f766e",
                "MLP_Baseline": "#94a3b8",
                "MLP_Tuned": "#1e3a5f",
            },
        )
        fig_sc.update_layout(height=340, legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_sc, use_container_width=True)

    if hist_df is not None:
        st.markdown("**Kurva Loss Training vs Validation (MLP Tuned - Dropout 0,2)**")
        fig_l = go.Figure()
        fig_l.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df["loss"], mode="lines", name="Train Loss", line=dict(color="#1e3a5f"))
        )
        fig_l.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines", name="Val Loss", line=dict(color="#d97706"))
        )
        fig_l.update_layout(height=290, xaxis_title="Epoch", yaxis_title="MSE Loss")
        st.plotly_chart(fig_l, use_container_width=True)

    st.caption(
        "Penambahan Dropout 0,2 pada MLP menurunkan selisih error training-validation (gap MAE dari 4,11 menjadi 2,54) "
        "dan memperbaiki Test MAE pada seluruh skenario fitur dibanding MLP baseline."
    )

    with st.expander("Detail Tabel 4 Skenario & Log Eksperimen Terkontrol"):
        if comp_df is not None:
            st.markdown("**Perbandingan 4 Skenario x 4 Model**")
            st.dataframe(
                comp_df[["scenario_label", "model", "val_MAE", "test_MAE", "test_RMSE", "test_R2"]].round(3),
                use_container_width=True,
                hide_index=True,
            )
        if ctrl_df is not None:
            st.markdown("**Log Eksperimen Terkontrol MLP**")
            st.dataframe(
                ctrl_df[["run_id", "changed_factor", "val_MAE", "gap_MAE", "val_RMSE", "status"]].round(3),
                use_container_width=True,
                hide_index=True,
            )


# ==============================================================================
# TAB 3: KONTRIBUSI FITUR
# ==============================================================================
with tab_feat:
    st.markdown("#### Kontribusi Kelompok Fitur (Permutation Importance)")

    if grp_df is not None:
        fig_grp = px.bar(
            grp_df,
            x="group_label",
            y=["mlp_test_pct", "rf_test_pct"],
            barmode="group",
            text_auto=".1f",
            labels={"group_label": "Kelompok Fitur", "value": "Kontribusi (%)", "variable": "Model"},
            color_discrete_sequence=["#1e3a5f", "#0f766e"],
        )
        fig_grp.for_each_trace(
            lambda t: t.update(name="MLP" if t.name == "mlp_test_pct" else "Random Forest")
        )
        fig_grp.update_layout(height=340, legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_grp, use_container_width=True)

        st.markdown(
            "Urutan kontribusi prediktif konsisten pada kedua model: "
            "**HRV** (54,2% MLP / 72,0% RF), diikuti **Aktivitas Fisik** (44,1% / 26,3%), "
            "dan **Tidur** (1,7% / 1,8%). Rendahnya proporsi tidur turut dipengaruhi jumlah fitur pada berkas "
            "`sleep.csv` yang hanya berisi dua variabel ringkas."
        )

    if fi_df is not None:
        st.markdown("**5 Fitur Individual Paling Berpengaruh**")
        top5 = fi_df.head(5).copy()
        top5["Kelompok"] = top5["group"].map(GROUP_LABELS)
        st.dataframe(
            top5[["feature", "Kelompok", "mlp_test_imp", "rf_test_imp"]].rename(
                columns={"feature": "Fitur", "mlp_test_imp": "MLP (Delta MAE)", "rf_test_imp": "RF (Delta MAE)"}
            ).round(4),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "Nilai Permutation Importance menggambarkan kontribusi prediktif di dalam model, "
        "bukan bukti hubungan sebab-akibat klinis."
    )

st.markdown(
    '<div class="footer-note">Muhammad Dzaki Nugraha (23416255201139) &bull; Teknik Informatika, Universitas Buana Perjuangan Karawang (2026)</div>',
    unsafe_allow_html=True,
)
