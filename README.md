# Dashboard Peramalan ADRO dan Risiko

Aplikasi web berbasis Flask untuk memproses data harga dari CSV, menampilkan analisis, menjalankan prediksi GRU yang sudah dilatih, dan menghitung Value at Risk (VaR) historis. Halaman dibuka tanpa data contoh. Data baru tampil setelah CSV diunggah.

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

Buka `http://127.0.0.1:5000`. Pastikan prompt PowerShell menunjukkan `(.venv)` sebelum menginstal dependensi. TensorFlow diperlukan untuk tombol prediksi; CSV, statistik, dan halaman VaR tidak melatih model.

## Format CSV

CSV harus memiliki kolom tanggal bernama `Date`, `Tanggal`, `Datetime`, atau `Time`, serta satu atau lebih kolom harga numerik. Gunakan tanggal ISO (`YYYY-MM-DD`) agar tanggal dibaca dengan konsisten. Contoh:

```csv
Date,ADRO_Close,USDIDR_Close
2024-01-02,2500,15400
2024-01-03,2520,15425
```

Kolom harga `ADRO_Close` atau `Close` dipilih otomatis jika tersedia. Nama kolom harga lain dapat ditulis pada formulir. Baris dengan tanggal atau harga tidak valid dibuang; tanggal duplikat diurutkan dan hanya nilai terakhir yang dipertahankan. Berkas dibatasi 16 MB.

## Fitur dashboard

Setelah CSV diproses, dashboard menampilkan rentang tanggal, harga terakhir, grafik 180 observasi terbaru, statistik deskriptif, pratinjau sepuluh baris, serta jumlah sliding window. Ukuran window awal adalah lima dan dapat diubah. Rasio train/test dipilih pada formulir: 70/30, 80/20, atau 90/10. Pembagian dilakukan berurutan berdasarkan waktu.

### Prediksi GRU

Setelah CSV diproses, klik **Buat Prediksi** pada halaman hasil. Aplikasi menggunakan lima atau sepuluh harga ADRO terakhir sesuai timestep model, lalu menampilkan ramalan t+1. Prediksi hanya didukung untuk kolom `ADRO_Close` atau `Close`; model A bersifat univariat dan tidak menggunakan `USDIDR_Close`. Model tidak dilatih ulang oleh aplikasi.

Model dipilih sesuai rasio yang dipilih:

| Rasio | Konfigurasi model | Berkas model |
|---|---|---|
| 70/30 | `S70_A_T10_U512_ADAM_B32` | `models/selected_S70_A.keras` |
| 80/20 | `S80_A_T5_U512_RMSPROP_B64` | `models/selected_S80_A.keras` |
| 90/10 | `S90_A_T5_U128_RMSPROP_B64` | `models/selected_S90_A.keras` |

Prediksi memerlukan TensorFlow dan berkas model serta scaler dari run Colab yang sama. Letakkan folder `adro_gru_experiment_20261113_outputs` di sebelah `app.py`. Untuk setiap konfigurasi, scaler berada di `scalers/` dengan akhiran `_input_scaler.joblib` dan `_target_scaler.joblib`, misalnya `selected_S90_A_input_scaler.joblib`. Jangan mencampur scaler dari rasio atau run yang berbeda. Artefak model dan scaler tidak disertakan dalam Git.

### Halaman VaR

Dari halaman hasil CSV, buka **Halaman VaR**. Tekan **Ambil Data Uji** untuk mengambil return harian dari bagian test berdasarkan rasio yang dipilih. Return dihitung sebagai:

```text
r_t = (P_t / P_(t-1)) - 1
```

Halaman menampilkan histogram return, jumlah data uji, dan tabel data return. Tabel menampilkan paling banyak 500 baris, sedangkan seluruh return valid tetap digunakan untuk perhitungan. Pilih tingkat kepercayaan 90%, 95%, atau 99%, masukkan nilai investasi, lalu tekan **Hitung VaR**. Metode yang digunakan adalah simulasi historis satu hari: ambang return adalah kuantil `1 - tingkat_kepercayaan`; estimasi kerugian rupiah dihitung dari ambang tersebut dan nilai investasi. VaR menggunakan return aktual pada data test, bukan harga ramalan GRU.

## Penyimpanan data

Berkas CSV asli tidak disimpan. Ringkasan, nilai yang dibutuhkan untuk prediksi, dan data return disimpan sementara di memori aplikasi agar halaman prediksi dan VaR dapat memakai CSV yang sama. Cache memuat paling banyak delapan unggahan dan akan hilang saat Flask dimulai ulang; setelah restart, unggah dan proses CSV kembali.

## Batasan

- Prediksi hanya berlaku untuk deret harga ADRO dengan model dan scaler yang sesuai.
- VaR dihitung dari return historis data uji dan bukan jaminan batas kerugian maksimum atau rekomendasi investasi.
- Aplikasi menggunakan server pengembangan Flask; jalankan hanya untuk penggunaan lokal.
