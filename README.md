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
    ├── histories\selected_S90_A_history.csv
    └── predictions\selected_S90_A_predictions.csv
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

Rasio data ditetapkan 90:10. Model terpilih adalah `S90_A_T5_U128_RMSPROP_B64`, dengan fitur `ADRO_Close`, window 5, 128 unit GRU, RMSprop, batch size 64, 100 epoch, dropout 0,2, dan learning rate 0,001. Nilai evaluasi data uji ditampilkan sebagai RMSE dan MAPE. Grafik mencakup harga historis, aktual vs prediksi, serta loss training dan validasi.

Ikon informasi di samping fitur menampilkan definisi singkat yang dapat dibuka dan ditutup. Pengguna dapat mengubah horizon ramalan (1–5 hari perdagangan), tingkat investasi untuk VaR, dan—untuk VaR—tingkat kepercayaan ditetapkan 95%. Setiap harga ramalan disertai return prediksi terhadap harga hari sebelumnya. Horizon VaR mengikuti horizon ramalan dan memakai return kumulatif pada data uji 10%. Tombol prediksi dan VaR memperbarui hasil tanpa memuat ulang halaman.

Tanggal ramalan memakai perkiraan hari kerja dan belum menyesuaikan hari libur bursa.

## Catatan

- Aplikasi menggunakan model terlatih dan tidak melatih ulang GRU.
- Model terpilih memakai harga ADRO sebagai fitur. USD/IDR tersedia dalam dataset tetapi tidak digunakan sebagai fitur model tersebut.
- VaR adalah estimasi berbasis return historis, bukan jaminan kerugian maksimum atau rekomendasi investasi.

## Push perubahan ke GitHub

Jalankan perintah berikut dari PowerShell pada folder `Project` setelah meninjau perubahan:

```powershell
git status
git add -A
git status
git commit -m "Update dashboard skripsi ADRO"
git push origin main
```

Jika `git status` setelah `git add -A` menampilkan berkas yang tidak ingin dikirim, keluarkan berkas tersebut dari staging sebelum commit dengan `git restore --staged <nama-berkas>`. Folder model lokal tetap diabaikan oleh `.gitignore`.
