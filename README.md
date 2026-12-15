# Sistem Prediksi Skor Kecemasan Harian Mahasiswa (SSAQS)

Proyek **Tugas Akhir (Data Sains / Mahadata)** dan **UAS Pembelajaran Mendalam (`IF1220038`)** — Universitas Buana Perjuangan Karawang (2026).

- **Pengusul:** Muhammad Dzaki Nugraha (`23416255201139`)
- **Desain Model (Desain A):** **Random Forest Regressor** (*Baseline* ML Tabular) + **Multilayer Perceptron (MLP) Regressor** (*Deep Learning* Utama)
- **Dataset:** SSAQS (*A Dataset of University Students' Stress and Anxiety Levels based on Questionnaires and Wearable Sensors*, Garcia-Ceja et al., 2026)

> **Batasan Penting:** Prototipe ini dirancang sebagai indikator awal berbasis data objektif *wearable*, **bukan alat diagnosis klinis** maupun pengganti tenaga kesehatan mental profesional.

---

## Ringkasan Eksperimen Utama
- **Data:** 32 partisipan valid (dari 35 folder; partisipan `3`, `12`, `14` dieksklusi), >2,58 juta baris sensor mentah → **1.505 baris harian × 27 fitur** (2 Tidur, 10 HRV, 15 Aktivitas Fisik), 0 *missing values*.
- **Skema Split:** *Within-Subject Temporal Split* (**70% Train / 15% Validation / 15% Test** per partisipan, `SEED=42`), bebas *temporal leakage* (`DC-01` s.d. `DC-06` **PASS**).
- **Controlled Improvement MLP (C4):** Penambahan **`Dropout(0.2)`** menekan `gap_MAE` hampir separuhnya (`4,11` → `2,54`) dan memperbaiki Test MAE pada **seluruh 4 skenario fitur** dibanding MLP Baseline.
- **Kontribusi 3 Kelompok Fitur (*Permutation Importance* — Konsisten di MLP & RF):**
  1. **HRV:** `54,20%` (MLP Test) | `71,96%` (RF Test) | `50,50%` (RF MDI)
  2. **Aktivitas Fisik:** `44,11%` (MLP Test) | `26,25%` (RF Test) | `44,69%` (RF MDI)
  3. **Tidur:** `1,69%` (MLP Test) | `1,78%` (RF Test) | `4,81%` (RF MDI)

---

## Struktur Proyek

```text
UAS_DL/
├── Documents/                                              # Rancangan TA & Modul Pembelajaran Mendalam
├── audit_ssaqs_colab.py                                    # Tahap 1: Skrip audit dataset SSAQS
├── tahap2_preprocessing_colab.ipynb                        # Tahap 2: Timezone alignment, rekayasa fitur, temporal split & DC-01..06
├── tahap3_4_5_modeling_dl_colab.ipynb                      # Tahap 3–5: RF Baseline, MLP DL, Diagnosis C4, Final Test & Importance
├── models/                                                 # Unduh dari Google Drive: SSAQS_Processed/models/
│   ├── mlp_anxiety_model.keras
│   ├── rf_anxiety_model.joblib
│   ├── preprocessor.joblib
│   └── model_metadata.json
├── results/                                                # Unduh dari Google Drive: SSAQS_Processed/results/
│   ├── scenario_comparison.csv
│   ├── controlled_experiments.csv
│   ├── feature_importance.csv
│   ├── group_feature_importance.csv
│   ├── training_history_mlp.csv
│   ├── test_predictions.csv
│   ├── sample_test_inputs.csv
│   └── figures/
├── app/
│   ├── app.py                                              # Aplikasi Web Streamlit (4 halaman)
│   └── utils.py                                            # Utilitas pemuatan artefak, validasi input, & inferensi
├── tests/
│   └── test_app_functional.py                              # Tahap 7: Skrip pengujian fungsional (black-box testing)
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan Aplikasi Web Streamlit Secara Lokal

### 1. Salin Artefak Hasil Google Colab
Unduh folder **`models/`** dan **`results/`** dari Google Drive `/content/drive/MyDrive/SSAQS_Processed/` lalu letakkan di direktori root proyek ini (sejajar dengan folder `app/`).

### 2. Instal Dependensi Python
Disarankan menggunakan *virtual environment* (`venv`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Jalankan Prototipe Streamlit

```powershell
streamlit run app/app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

### 4. Jalankan Pengujian Fungsional (Tahap 7 — Black-Box Testing)

```powershell
python tests/test_app_functional.py
```
