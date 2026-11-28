# Dashboard Peramalan ADRO dan Risiko

Aplikasi Flask untuk menampilkan evaluasi GRU dengan rasio train/test tetap **90:10**, meramalkan harga ADRO hingga lima hari perdagangan, dan menghitung Value at Risk (VaR) historis. Data dan artefak model dibaca langsung dari folder hasil Colab. Dashboard tidak menyediakan unggah CSV, pilihan rasio, atau pilihan variabel model.

## Struktur folder

Letakkan folder output berikut di dalam folder `Project`:

```text
Project\
├── app.py
├── templates\index.html
├── static\style.css
└── adro_gru_experiment_20261113_outputs\
    ├── data\
    │   ├── adro_usdidr.csv
    │   └── selected_models_summary.csv
    ├── deployment\
    │   ├── model.keras
    │   ├── input_scaler.joblib
    │   ├── target_scaler.joblib
    │   └── deployment_config.json
    ├── models\selected_S90_B.keras
    ├── scalers\
    │   ├── selected_S90_B_input_scaler.joblib
    │   └── selected_S90_B_target_scaler.joblib
    ├── histories\
    │   ├── selected_S90_A_history.csv
    │   └── selected_S90_B_history.csv
    └── predictions\
        ├── selected_S90_A_predictions.csv
        └── selected_S90_B_predictions.csv
```

Dataset, model, scaler, metrik evaluasi, histori training, dan prediksi data uji dibaca dari folder tersebut. Artefak model lokal diabaikan Git, jadi salin folder output Colab ke `Project` secara terpisah setelah clone/pull.

## Menjalankan aplikasi

Jalankan PowerShell dari folder proyek:

```powershell
cd "D:\Skripsi HQ\Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Buka `http://127.0.0.1:5000`. Aktifkan `.venv` sebelum memasang dependensi atau menjalankan Flask. TensorFlow diperlukan untuk membuat prediksi.

## Konfigurasi dan fitur

Rasio data ditetapkan 90:10. Model A adalah `S90_A_T5_U128_RMSPROP_B64` dengan fitur `ADRO_Close`; Model B adalah `S90_B_T5_U128_RMSPROP_B64` dengan fitur `ADRO_Close` dan `USDIDR_Close`. Dashboard menyediakan card evaluasi yang sepadan untuk kedua model: konfigurasi, RMSE, MAPE, grafik aktual vs prediksi, dan loss training. Grafik historis ADRO dan USD/IDR juga tersedia.

Antarmuka terdiri dari dua tab: **Dashboard** menampilkan ringkasan data, grafik historis ADRO dan USD/IDR, serta evaluasi model; **Input User** menampung pengaturan horizon ramalan, nominal investasi, hasil prediksi kedua model, dan VaR. Card prediksi Model A dan B menampilkan RMSE dan MAPE; tabel Model B juga mencantumkan kurs USD/IDR yang digunakan. Model B memprediksi harga ADRO, bukan nilai tukar; untuk langkah selanjutnya kurs diasumsikan tetap pada nilai terakhir. Ikon informasi menampilkan definisi singkat. Pengguna dapat mengubah horizon ramalan (1–5 hari perdagangan) dan nilai investasi untuk VaR; tingkat kepercayaan ditetapkan 95%. Horizon VaR mengikuti horizon ramalan dan memakai return kumulatif pada data uji 10%. Tombol prediksi dan VaR memperbarui hasil tanpa memuat ulang halaman.

Tanggal ramalan memakai perkiraan hari kerja dan belum menyesuaikan hari libur bursa.

## Catatan

- Aplikasi menggunakan model terlatih dan tidak melatih ulang GRU.
- Model A memakai harga ADRO sebagai fitur; model B memakai harga ADRO dan USD/IDR untuk memprediksi harga ADRO. Aplikasi tidak meramalkan nilai tukar USD/IDR.
- VaR adalah estimasi berbasis return historis, bukan jaminan kerugian maksimum atau rekomendasi investasi.
