"""V2: normalisasi kontekstual berbasis aturan tetap, tanpa akses ke label."""
import re
from preprocessing import bersihkan_teks

SLANG = {
    "ngg": "tidak", "gakkk": "tidak", "ngak": "tidak", "engga": "tidak",
    "gk": "tidak", "gx": "tidak", "nda": "tidak", "ndak": "tidak",
    "nyesel": "sesal", "nyesal": "sesal", "cpt": "cepat", "cepet": "cepat",
    "bgs": "bagus", "mantul": "mantap", "recommended": "rekomendasi",
    "recomended": "rekomendasi", "rekomen": "rekomendasi", "worth": "layak",
    "tp": "tapi", "tpi": "tapi", "namun": "tapi", "tetapi": "tapi",
}
NEGASI = {"tidak", "tak", "bukan", "kurang", "belum"}
PUJIAN = set("bagus baik nyaman puas cocok sesuai rekomendasi layak mantap rapi halus awet pas suka kece keren indah cantik sempurna ramah lembut".split())
KELUHAN = set("buruk jelek kecewa sesal rusak cacat sobek luntur kotor salah bau pecah kasar gerah panas bolong lecet robek hancur parah".split())


def konteks(teks):
    fitur = []
    # Batasi negasi pada satu kata setelah pembersihan dalam klausa yang sama.
    for bagian in re.split(r"[.!?,;:\n]+", str(teks).lower()):
        normal = " ".join(SLANG.get(k, k) for k in re.findall("[a-z]+", bagian))
        kata = bersihkan_teks(normal).split()
        if not kata:
            continue
        for i, k in enumerate(kata):
            sebelum = kata[i-1] if i else ""
            sesudah = kata[i+1] if i+1 < len(kata) else ""
            if k in NEGASI and sesudah in PUJIAN | KELUHAN:
                fitur.append("neg_" + sesudah)
                continue
            if k == "cepat" and sesudah in KELUHAN:
                fitur.append("cepat_" + sesudah)
                continue
            if sebelum in NEGASI and k in PUJIAN | KELUHAN:
                fitur.append("isyarat_keluhan" if k in PUJIAN else "isyarat_pujian")
                continue
            fitur.append(k)
            if k in PUJIAN:
                fitur.append("isyarat_pujian")
            elif k in KELUHAN:
                fitur.append("isyarat_keluhan")
            if sebelum == "tapi":
                fitur.append("kontras_" + k)
    return " ".join(fitur)


def konteks_banyak(teks):
    return [konteks(t) for t in teks]
