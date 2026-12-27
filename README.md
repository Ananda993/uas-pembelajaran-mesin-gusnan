# Klasifikasi sentimen ulasan busana · V1 dan V2

I Putu Agus Ananda Guna Prasetya · 2413231017 · Informatika · UHN I Gusti Bagus Sugriwa Denpasar

Tujuan proyek adalah membantu penjual memilah ulasan yang perlu diperiksa. Kelas 0 berarti negatif/netral sesuai laporan UTS dan kelas 1 berarti positif. CSV sumber hanya memuat label angka.

## PowerShell

Ekstrak paket ke folder tersendiri. Buka terminal di folder yang berisi train.py. Jika environment Python 3.12 proyek V1 masih aktif, gunakan langsung. Untuk instalasi baru jalankan perintah berikut.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements.txt
```

Model sudah disertakan. Jalankan pemeriksaan dan coba prediksi.

```powershell
python verify.py
python predict.py --versi semua "Tidak bagus sama sekali" "Ga nyesel beli disini"
python predict.py "Bajunya nyaman"
```

Untuk mereproduksi eksperimen, jalankan dua perintah ini. Training mengganti model dan output di folder paket ini.

```powershell
python train.py
python verify.py
```

Gunakan Python 3.12 (diuji dengan 3.12.16). Muat hanya model joblib tepercaya. Pertahankan preprocessing.py dan konteks.py agar fungsi pembersihan model dapat dimuat. Opsi --versi menerima V1, V2 atau semua. Default V2. Masukan tanpa fitur yang dikenal tidak diberi label oleh CLI.

## Berkas yang perlu dibaca

- [PERBANDINGAN.md](PERBANDINGAN.md) menjelaskan hasil, tiga contoh dan keterbatasan pada data asli.
- config.json memuat seed, rasio split, fold, ruang pencarian dan metrik. data/reviews.csv adalah data utama. data/diagnostik.csv hanya digunakan setelah pelatihan.
- preprocessing.py memuat aturan dasar V1. konteks.py menambahkan fitur V2. train.py menjalankan eksperimen. evaluation.py mengekspor hasil dan menguji penjumlahan kontribusi fitur. compare.py menyandingkan prediksi berdasarkan ID. verify.py memeriksa konsistensi.
- model/V1.joblib dan model/V2.joblib menyimpan pipeline lengkap. output/perbandingan.csv, pasangan_uji.csv dan diagnostik.csv berisi ringkasan, pasangan keputusan uji serta contoh tambahan.
- Di output/V1 dan output/V2 tersedia folds.csv, cv_results.csv, best_params.json, model_comparison.csv, evaluation_metrics.json, classification_report.csv, confusion_matrix.png, prediksi_test.csv, contoh_prediksi.csv, error_analysis.csv dan kontribusi_fitur.csv. ID sumber dimulai dari 1 sebelum deduplikasi. Kolom test_score di cv_results.csv adalah skor validasi internal scikit-learn.

## Sumber dan referensi

- [Indonesian Marketplace Product Reviews – Kaggle](https://www.kaggle.com/datasets/taqiyyaghazi/indonesian-marketplace-product-reviews)
- [Repositori proyek](https://github.com/Ananda993/uas-pembelajaran-mesin-gusnan)
- Laporan Project UTS Pembelajaran Mesin Tahun 2026.
- Materi perkuliahan Pembelajaran Mesin.

## Penggunaan AI

Selama pengerjaan proyek ini, saya menggunakan Claude (Anthropic) dan ChatGPT (OpenAI) untuk membantu penulisan kode, mencari solusi ketika terjadi error, mengembangkan metode preprocessing, serta menganalisis hasil prediksi model.

Saya menjalankan proses training dan testing secara mandiri di laptop saya. Selain menggunakan pengujian otomatis, saya juga menguji model secara manual dengan memasukkan beberapa ulasan baru, khususnya kalimat yang mengandung negasi dan sentimen campuran.

Dari pengujian tersebut, saya menemukan beberapa kesalahan klasifikasi pada model V1 yang kemudian menjadi dasar pengembangan model V2. Hasil kedua model dibandingkan menggunakan pembagian dataset yang sama agar perubahan performanya dapat dievaluasi secara konsisten.
