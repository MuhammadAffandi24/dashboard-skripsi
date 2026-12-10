# Dashboard IHSG-TFT

Dashboard hasil skripsi: prediksi multi-horizon IHSG dan insight 14 emiten big-cap dengan Temporal Fusion Transformer multimodal.
Dibuat dengan Next.js, semua halaman statis, siap di-deploy ke Vercel.

## Menjalankan di laptop

Perlu Node.js 20 atau lebih baru.

```
npm install
npm run dev
```

Buka http://localhost:3000

## Deploy ke Vercel

1. Upload folder ini ke repository GitHub (folder `node_modules` dan `.next` tidak perlu, sudah diabaikan `.gitignore`).
2. Di vercel.com pilih Add New, Project, lalu import repository itu.
3. Framework terdeteksi otomatis sebagai Next.js. Klik Deploy.

Bisa juga lewat terminal: `npm i -g vercel`, lalu `vercel` di folder ini.

## Struktur

| Folder | Isi |
|---|---|
| `app/` | Halaman. Satu folder satu halaman (21 halaman + 14 profil emiten). |
| `components/` | Sidebar, kartu angka, tabel, heatmap, grafik. |
| `data/` | Data halaman (JSON) yang dibaca saat build. |
| `public/data/` | Data besar yang dimuat saat dibuka: prediksi per target dan horizon, jalur ramalan, rezim harian. |
| `scripts/` | Script Python yang membuat semua JSON dan kalimat insight dari hasil penelitian. |

## Memperbarui data

Kalau hasil penelitian berubah, letakkan isi `dashboard/data` versi Streamlit (folder `tables`, `harga.parquet`,
`prediksi.parquet`, `jalur_ihsg`) di folder `sumber/`, lalu jalankan:

```
pip install pandas numpy pyarrow
python scripts/siapkan_data.py
```

Semua angka dan kalimat insight di dashboard dibentuk ulang dari tabel, jadi selalu sama dengan hasil penelitian.

Dashboard ini alat bantu analisis, bukan rekomendasi investasi.
