# Perbandingan V1 dan V2 pada ulasan busana

**V2 dipilih berdasarkan F1-macro validasi silang sebesar 94,69%.** Pada 166 ulasan uji, V2 memperbaiki enam keputusan V1, tetapi membuat tiga kesalahan baru. Jumlah prediksi benar naik dari 155 menjadi 158. Bagi penjual, dampaknya adalah dua ulasan negatif/netral tambahan masuk ke antrean pemeriksaan dan satu ulasan positif lebih sedikit ikut masuk.

[Petunjuk menjalankan proyek](README.md) · [Ringkasan hasil](output/perbandingan.csv) · [Prediksi berpasangan](output/pasangan_uji.csv)

## Rancangan eksperimen

Kedua versi melanjutkan proyek UTS dengan dataset, target biner dan Multinomial Naïve Bayes yang sama. Kelas 0 berarti negatif/netral dan kelas 1 positif sesuai definisi UTS. F1-macro menjadi metrik utama karena memberi bobot yang sama pada F1 kedua kelas.

- Dari 831 ulasan, satu duplikat dihapus. Pembagian terstratifikasi 80/20 dengan seed 42 menghasilkan 664 ulasan latih dan 166 ulasan uji.
- Kedua versi memakai lima fold StratifiedGroupKFold yang identik. Teks bersih V1 menjadi dasar pengelompokan. Pemeriksaan kedua versi tidak menemukan teks bersih identik yang melintasi fold atau batas latih dan uji.
- Pembersihan memakai aturan tetap. Pipeline mempelajari kosakata dan parameter model hanya dari bagian latih setiap fold. Tidak ada teks bersih kosong atau ulasan uji tanpa fitur. Data lengkap dan frekuensi kata nonnegatif tidak memerlukan imputasi atau scaling.
- GridSearchCV menguji empat nilai alpha (0,1, 0,5, 1 dan 2), tiga batas fitur (500, 1.000 dan 2.000) serta dua rentang n-gram. Setiap versi menjalani 24 kombinasi × 5 fold. Model terpilih dilatih ulang pada 664 ulasan, disimpan, lalu dimuat kembali untuk evaluasi.

## Perubahan prapemrosesan

V1 menyeragamkan huruf, mengganti tanda baca dengan spasi, mengurangi huruf berulang, menormalkan bahasa informal, menyaring stopword sambil mempertahankan negasi, lalu melakukan stemming dengan Sastrawi.

| Perubahan V2 | Alasan dan contoh |
|---|---|
| Normalisasi tambahan | “cpt” dan “cepet” menjadi “cepat” agar ejaan berbeda berbagi fitur. |
| Negasi dalam satu klausa | “tidak bagus” menghasilkan `neg_bagus` dan `isyarat_keluhan`. Aturan berlaku pada kata berikutnya yang dikenali kamus setelah pembersihan. |
| Isyarat sentimen | Kata pujian dan keluhan mendapat fitur kelompok sehingga kata berbeda dapat berbagi informasi. |
| Frasa dan kontras | “cepat rusak” menghasilkan `cepat_rusak`. Kata pertama setelah “tapi” mendapat penanda kontras. |

Fitur tambahan hanya berpengaruh jika masuk kosakata yang dipelajari. V2 juga memilih bigram melalui tuning. Selisih hasil mencerminkan gabungan perubahan prapemrosesan dan parameter.

## Validasi silang pada data latih

| Representasi | F1-macro V1 | F1-macro V2 |
|---|---:|---:|
| CountVectorizer awal, 1.000 fitur | 93,35% | 93,96% |
| TF-IDF, 1.000 fitur | 93,78% | 94,55% |
| **CountVectorizer setelah tuning** | **93,80%** | **94,69%** |

| Konfigurasi terpilih | V1 | V2 |
|---|---:|---:|
| Alpha | 1,0 | 0,1 |
| Maksimal fitur | 2.000 | 500 |
| Rentang n-gram | Unigram | Unigram dan bigram |
| Simpangan baku F1 antarfold | 1,93 poin | 1,69 poin |

TF-IDF menjadi pembanding validasi dengan parameter tetap. Selisihnya dengan CountVectorizer hasil tuning pada V2 hanya sekitar 0,14 poin persentase. Kolom `test_score` di masing-masing `cv_results.csv` merujuk pada fold validasi internal.

## Hasil pada 166 ulasan uji

| Metrik | V1 | V2 |
|---|---:|---:|
| **F1-macro** | **93,33%** | **95,15%** |
| Akurasi | 93,37% | 95,18% |
| Precision macro | 93,38% | 95,25% |
| Recall macro | 93,29% | 95,07% |
| Benar / salah | 155 / 11 | 158 / 8 |

F1-macro meningkat 1,81 poin persentase jika dihitung sebelum pembulatan. Kesalahan berkurang 3 dari 11 atau 27,27% secara relatif.

### Confusion matrix

| Label aktual | V1 prediksi 0 | V1 prediksi 1 | V2 prediksi 0 | V2 prediksi 1 |
|---|---:|---:|---:|---:|
| 0 · Negatif/Netral | 84 | 5 | 86 | 3 |
| 1 · Positif | 6 | 71 | 5 | 72 |

[Grafik V1](output/V1/confusion_matrix.png) · [Grafik V2](output/V2/confusion_matrix.png)

### Kinerja per kelas V2

| Kelas | Precision | Recall | F1 | Jumlah |
|---|---:|---:|---:|---:|
| Negatif/Netral | 94,51% | 96,63% | 95,56% | 89 |
| Positif | 96,00% | 93,51% | 94,74% | 77 |

Dari 166 keputusan berpasangan, 152 benar pada kedua versi, enam membaik, tiga memburuk dan lima tetap salah. Tiga ulasan negatif/netral yang diprediksi positif berpotensi luput dari pemeriksaan. Lima ulasan positif yang diprediksi negatif/netral menambah beban pemeriksaan.

## Contoh prediksi dan analisis kesalahan

[Tiga contoh dari data uji V2](output/V2/contoh_prediksi.csv) mencakup satu positif benar, satu positif palsu dan satu negatif palsu. Program memilih ulasan terpendek di setiap kelompok. Gunakan [daftar delapan kesalahan](output/V2/error_analysis.csv) dan [kontribusi fitur](output/V2/kontribusi_fitur.csv) untuk menelusuri keputusan berdasarkan `id_sumber`, yaitu urutan rekaman mulai dari 1 sebelum deduplikasi.

Tabel berikut memakai **contoh diagnostik tambahan** dari terminal. Angka menunjukkan skor kelas positif.

| Ulasan | V1 | V2 | Interpretasi |
|---|---:|---:|---|
| Tidak bagus sama sekali | 68,02% | 1,79% | V2 mengubah prediksi menjadi negatif/netral saat pujian didahului negasi. |
| Bagus sih tapi cepat rusak | 68,23% | <0,01% | V2 mengenali keluhan meskipun ulasan diawali pujian. |
| Sangat tidak recommended | 73,91% | 21,11% | V2 mengenali negasi pada istilah rekomendasi. |

## Keterbatasan dan reproduksi

V1 sesuai dengan 7 dari 10 acuan manual dan V2 sesuai dengan seluruhnya. Contoh tersebut ikut mengilhami aturan V2 sehingga hasil diagnostik tidak mengukur generalisasi. Skor positif belum dikalibrasi. Negasi berjarak, kosakata di luar kamus dan sentimen campuran masih dapat menimbulkan kesalahan.

Hasil ini berasal dari eksekusi di laptop penulis dengan Python 3.12. Verifikasi kedua versi lulus untuk 166 prediksi, 24 kombinasi per versi, kesamaan fold dan konsistensi diagnostik. Eksekusi sebelumnya di lingkungan lain memilih parameter V2 berbeda meski akurasinya sama. Penyebabnya belum dipastikan. Saat mengulang eksperimen, cocokkan parameter, skor validasi dan matriks kesalahan dengan hasil yang dihasilkan di lingkungan tersebut.

Data uji proyek sudah ditinjau sebelum pengembangan V2. Untuk mengukur kinerja pada ulasan yang benar-benar baru, bekukan aturan dan parameter lalu gunakan kumpulan berlabel lain yang belum pernah diperiksa.
