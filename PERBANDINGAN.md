# Perbandingan V1 dan V2 · Multinomial Naïve Bayes

**V2 dipilih di antara dua pipeline CountVectorizer.** Pada 166 ulasan uji, V2 mengenali tiga ulasan positif tambahan. Kedua versi masih melewatkan lima ulasan kelas negatif/netral. Bagi penjual, manfaat yang terlihat adalah berkurangnya ulasan positif yang ikut masuk antrean pemeriksaan.

## Rancangan sesuai UAS

Gunakan kasus, dataset, target biner dan algoritma UTS yang sama. Dari 831 rekaman, hapus satu duplikat persis. Split terstratifikasi 80/20 dengan seed 42 menghasilkan 664 latih dan 166 uji. Tidak ada ulasan kosong, teks bersih yang melintasi split, atau ulasan uji tanpa fitur. Frekuensi kata nonnegatif dapat digunakan langsung. Tidak diperlukan imputasi atau scaling.

Kedua versi memakai lima fold StratifiedGroupKFold identik berdasarkan teks bersih V1. Pemeriksaan di kedua versi memastikan teks bersih identik tidak melintasi fold. Aturan bahasa tetap tidak melakukan fitting. Pipeline mempelajari kosakata dan bobot model hanya dari bagian latih setiap fold. GridSearchCV per versi menguji 24 kombinasi (alpha 0,1/0,5/1/2, batas 500/1.000/2.000 fitur, unigram atau unigram bersama bigram). Model terbaik di-fit ulang pada 664 ulasan lalu disimpan, dimuat ulang dan diuji.

F1-macro menjadi metrik utama karena merata-ratakan F1 kedua kelas dengan bobot setara. Pemilihan konfigurasi menggunakan rerata validasi. Uji akhir dipakai untuk membandingkan prediksi per ulasan.

## Apa yang berubah

V1 memakai normalisasi huruf, spasi pengganti tanda baca, penyederhanaan huruf berulang, kamus slang, pemeliharaan negasi, stopword dan stemming Sastrawi. V2 menambahkan aturan berikut sebelum vektorisasi.

- Normalisasi variasi seperti “cpt” dan “cepet” menjadi “cepat”, serta “nyesel” menjadi “sesal” agar ejaan berbeda berbagi fitur.
- Fitur isyarat_pujian dan isyarat_keluhan menggabungkan kata dengan kecenderungan serupa. Jika negasi langsung mendahului kata dalam kamus, V2 membuat fitur negasi seperti neg_bagus dan membalik isyaratnya. Tanda baca membatasi jangkauan aturan.
- “cepat” di depan kata keluhan digabung dengan kata berikutnya agar tidak berdiri sendiri sebagai pujian. Kata pertama setelah “tapi” mendapat fitur kontras tambahan. Fitur hanya digunakan bila masuk kosakata latih. Keputusan akhir tetap berasal dari Naïve Bayes.

## Validasi dan pengujian

| Ukuran | V1 | V2 |
|---|---:|---:|
| Alpha terpilih | 1,0 | 0,5 |
| Maksimal fitur | 2.000 | 500 |
| N-gram terpilih | Unigram | Unigram |
| F1-macro CV dengan parameter V1 | 93,80% | 93,80% |
| F1-macro CV setelah tuning | 93,80% | 94,26% |
| Simpangan baku antarfold setelah tuning | 1,93 poin | 1,88 poin |
| Akurasi uji | 93,37% | 95,18% |
| Precision macro uji | 93,38% | 95,11% |
| Recall macro uji | 93,29% | 95,24% |
| F1-macro uji | 93,33% | 95,16% |
| Benar / salah | 155 / 11 | 158 / 8 |

Dengan alpha 1 dan 2.000 unigram, perubahan preprocessing saja menghasilkan skor validasi yang praktis sama. Kenaikan terlihat sesudah parameter disesuaikan. TF-IDF unigram 1.000 fitur sebagai pembanding di data latih mencapai 93,78% pada V1 dan 94,40% pada V2. Skor TF-IDF V2 sedikit lebih tinggi daripada Count V2. TF-IDF berada di luar grid Count yang ditetapkan untuk perbandingan utama dan tidak dievaluasi pada data uji.

| Aktual | V1 prediksi 0 | V1 prediksi 1 | V2 prediksi 0 | V2 prediksi 1 |
|---|---:|---:|---:|---:|
| 0 · Negatif/Netral | 84 | 5 | 84 | 5 |
| 1 · Positif | 6 | 71 | 3 | 74 |

Pada V2, precision, recall dan F1 kelas 0 berturut-turut 96,55%, 94,38% dan 95,45%. Untuk kelas 1 nilainya 93,67%, 96,10% dan 94,87%. ID 33, 466 dan 794 membaik. Sebanyak 155 prediksi tetap benar dan delapan tetap salah. Tidak ada prediksi yang berubah dari benar menjadi salah.

## Tiga contoh dari data uji V2

| ID | Kutipan | Aktual → prediksi | Skor positif |
|---|---|---|---:|
| 696 | Pngrmn cpt.bahan sesuai harga. | 1 → 1 | 99,87% |
| 558 | Pengiriman super lama / Bahan lumayan / Harga standar / Trims.. | 0 → 1 | 97,78% |
| 745 | Jeans nya bagus sii … bawahnya sobek² | 1 → 0 | 0,09% |

Contoh diambil dari ulasan terpendek untuk TP, FP dan FN. Kontribusi berikut adalah frekuensi fitur dikalikan selisih log probabilitas fitur antarkelas. Nilai positif mendukung kelas 1.

- ID 696. Normalisasi “cpt” menghasilkan “cepat” (+2,56) dan mendukung keputusan positif.
- ID 558. “super” (+2,99) mengalahkan “lama” (−0,65). Model belum menangkap fungsi kata penguat dalam keluhan ini.
- ID 745. “sobek” (−1,91) dan beberapa fitur lain mengarah ke kelas 0 meski label asli positif. Teks memuat pujian dan keluhan sehingga label tunggal sulit ditafsirkan. Label sumber dipertahankan.

## Batas kesimpulan

Sepuluh kalimat buatan menggunakan acuan manual. V1 sesuai pada 7 dan V2 pada 10. Contoh tersebut ikut mengilhami aturan, sehingga hasil ini hanya pemeriksaan perilaku. Skor positif belum dikalibrasi. Model dapat salah dengan skor tinggi.

Data uji yang sama sudah pernah ditinjau sebelum V2 dibuat. Selisih hanya berasal dari tiga keputusan. Hasil ini mendeskripsikan split proyek. Untuk mengukur kemampuan generalisasi, bekukan aturan dan uji pada ulasan baru berlabel yang belum pernah ditinjau. Kamus terbatas, negasi berjarak dan ulasan campuran tetap menjadi tantangan.
