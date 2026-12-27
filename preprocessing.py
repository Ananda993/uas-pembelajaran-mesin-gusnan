"""Pembersihan teks ulasan. Dipakai saat training dan prediksi."""
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Stemmer.CachedStemmer import CachedStemmer
from Sastrawi.Stemmer.Cache.ArrayCache import ArrayCache


# Kata yang mengubah makna sentimen, jadi TIDAK boleh dibuang
KATA_DIPERTAHANKAN = {"tidak", "tak", "belum", "bukan", "jangan", "kurang",
                      "tapi", "tetapi", "agak", "enggak", "nggak"}

# Penyeragaman slang
KAMUS_SLANG = {
    "ga": "tidak", "gak": "tidak", "gk": "tidak", "g": "tidak", "ngga": "tidak",
    "nggak": "tidak", "enggak": "tidak", "ngak": "tidak", "tdk": "tidak",
    "tp": "tapi", "tpi": "tapi", "bgt": "banget", "bngt": "banget",
    "bgs": "bagus", "bgus": "bagus", "brg": "barang", "yg": "yang",
    "dgn": "dengan", "udh": "sudah", "udah": "sudah", "blm": "belum",
    "krn": "karena", "krna": "karena", "jg": "juga", "jga": "juga",
    "dr": "dari", "sm": "sama", "bgd": "banget", "dtg": "datang",
}

# Gunakan kamus kata dasar Sastrawi yang sama dengan pencarian berbasis set.


class Kamus:
    def __init__(self):
        self.words = {w for w in StemmerFactory().get_words() if w.strip()}

    def contains(self, word):
        return word in self.words


_stemmer = CachedStemmer(ArrayCache(), Stemmer(Kamus()))
_stopwords = (set(StopWordRemoverFactory().get_stop_words())
              - KATA_DIPERTAHANKAN)


def bersihkan_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r"https?://\S+|www\.\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)       # tanda baca, angka, emoji -> spasi
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)    # bagusss -> bagus
    kata = [KAMUS_SLANG.get(k, k) for k in teks.split()]
    kata = [k for k in kata if k not in _stopwords]
    return _stemmer.stem(" ".join(kata))


def bersihkan_banyak(daftar_teks):
    return [bersihkan_teks(t) for t in daftar_teks]
