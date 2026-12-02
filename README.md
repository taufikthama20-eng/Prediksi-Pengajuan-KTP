# Sistem Prediksi Pengajuan KTP: ARIMA vs Holt-Winters

Aplikasi web berbasis Streamlit untuk memprediksi volume pengajuan KTP bulanan di Kantor Kecamatan Sanga-Sanga, dengan membandingkan metode **ARIMA** dan **Exponential Smoothing (Holt-Winters)**.

## Fitur

Aplikasi terdiri dari 9 langkah terpandu:

1. Data Historis
2. EDA (Exploratory Data Analysis)
3. Uji Stasioneritas (ADF)
4. ACF & PACF
5. Split Data (train/test)
6. Model ARIMA
7. Perbandingan Metode (ARIMA vs Holt-Winters)
8. Diagnostik Model (Ljung-Box)
9. Prediksi Masa Depan

Hasil analisis bisa diunduh dalam format Excel dan CSV.

## Struktur Folder

```
├── Stramper.py          # Halaman utama (upload data)
├── utils.py             # Fungsi bantu (pemodelan, evaluasi, tampilan)
├── pages/               # Halaman langkah 1–9
├── assets/              # Gambar pendukung
├── .streamlit/          # Konfigurasi tema Streamlit
└── requirements.txt     # Daftar library
```

## Cara Menjalankan

Dibutuhkan Python 3.10 atau lebih baru.

1. Clone repository ini, lalu masuk ke foldernya:
   ```bash
   git clone <url-repository>
   cd <nama-folder>
   ```
2. Install library:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   python -m streamlit run Stramper.py
   ```
4. Aplikasi akan terbuka di browser (`http://localhost:8501`). Upload file data KTP (Excel/CSV) di halaman utama, lalu ikuti langkah 1–9.

## Ketersediaan Data

Data pengajuan KTP yang digunakan dalam penelitian ini berasal dari Kantor Kecamatan Sanga-Sanga dan **tidak disertakan** dalam repository ini pak, Untuk mencoba aplikasi, siapkan file sendiri dengan format seperti tabel di bawah.

## Format Data

File Excel (`.xlsx`) atau CSV berisi data bulanan dengan kolom:

| Kolom | Keterangan |
|---|---|
| `No` | Nomor urut |
| `Bulan-Tahun` | Periode bulan (contoh: 2023-01-01) |
| `KTP` | Jumlah pengajuan KTP pada bulan tersebut |

## Penulis

Muhammad Taufik Pratama (NIM 246152026)
Teknik Informatika 