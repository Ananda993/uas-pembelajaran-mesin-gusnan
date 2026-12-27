"""Periksa artefak secara terpisah tanpa melatih ulang model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split, ParameterGrid

from preprocessing import bersihkan_teks

ROOT = Path(__file__).resolve().parent



def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(version):
    OUT = ROOT / "output" / version
    cfg = json.loads((ROOT / "config.json").read_text())
    data = pd.read_csv(ROOT / cfg["data_path"]).drop_duplicates()
    train, test = train_test_split(data, test_size=cfg["test_size"],
                                   random_state=cfg["seed"], stratify=data.label)
    rows = pd.read_csv(OUT / "prediksi_test.csv", keep_default_na=False)
    np.testing.assert_array_equal(test.index+1, rows.id_sumber)
    np.testing.assert_array_equal(test.reviews, rows.ulasan)
    np.testing.assert_array_equal(test.label, rows.asli)
    check(not set(train.reviews).intersection(test.reviews), "Ulasan tumpang tindih")
    model = joblib.load(ROOT / "model" / f"{version}.joblib")
    np.testing.assert_array_equal(model.predict(test.reviews), rows.prediksi)
    np.testing.assert_allclose(model.predict_proba(test.reviews)[:, 1], rows.prob_positif)
    np.testing.assert_array_equal(model[0].transform(test.reviews), rows.teks_bersih)
    metrics = json.loads((OUT / "evaluation_metrics.json").read_text())
    np.testing.assert_array_equal(confusion_matrix(rows.asli, rows.prediksi),
                                  metrics["confusion_matrix"])
    np.testing.assert_allclose(accuracy_score(rows.asli, rows.prediksi), metrics["accuracy"])
    np.testing.assert_allclose(f1_score(rows.asli, rows.prediksi, average="macro"),
                               metrics["f1_macro"])
    folds = pd.read_csv(OUT / "folds.csv")
    np.testing.assert_array_equal(model[0].transform(train.reviews), folds.teks_bersih)
    np.testing.assert_array_equal(folds.id_sumber, train.index+1)
    check(folds.groupby("teks_bersih").fold_validasi.nunique().max() == 1, "Grup lintas fold")
    check(set(folds.teks_bersih).isdisjoint(rows.teks_bersih), "Teks bersih lintas split")
    errors = pd.read_csv(OUT / "error_analysis.csv")
    np.testing.assert_array_equal(rows[rows.asli != rows.prediksi].id_sumber, errors.id_sumber)
    sample = pd.read_csv(OUT / "contoh_prediksi.csv")
    check(len(sample) == 3 and sample.id_sumber.isin(rows.id_sumber).all(), "Contoh tidak sesuai")
    cv = pd.read_csv(OUT / "cv_results.csv")
    check(len(cv) == len(ParameterGrid({k: cfg[k] for k in
                                       ["alpha", "max_features", "ngram_range"]})), "Grid tidak lengkap")
    params = json.loads((OUT / "best_params.json").read_text())
    for key, value in params.items():
        check(model.get_params()[key] == (tuple(value) if isinstance(value, list) else value), key)
    check("tidak" in bersihkan_teks("ga bagus").split(), "Negasi hilang")
    check("rapicuman" not in bersihkan_teks("rapi,cuman"), "Tanda baca menyatukan kata")
    print(f"{version} LULUS | {len(rows)} prediksi, {len(errors)} kesalahan, {len(cv)} kombinasi")


if __name__ == "__main__":
    out = ROOT / "output"
    pair = pd.read_csv(out / "pasangan_uji.csv")
    diag = pd.read_csv(out / "diagnostik.csv")
    ref = pd.read_csv(ROOT / "data/diagnostik.csv")
    pd.testing.assert_frame_equal(diag[["acuan", "ulasan"]], ref)
    summary = pd.read_csv(out / "perbandingan.csv").set_index("versi")
    for v in ["V1", "V2"]:
        verify(v)
        f = pd.read_csv(out / v / "folds.csv")[["id_sumber", "fold_validasi"]]
        if v == "V1":
            first = f
        pd.testing.assert_frame_equal(first, f)
        test = pd.read_csv(out / v / "prediksi_test.csv")
        np.testing.assert_array_equal(pair.id_sumber, test.id_sumber)
        np.testing.assert_array_equal(pair.asli, test.asli)
        np.testing.assert_array_equal(pair[v], test.prediksi)
        np.testing.assert_allclose(summary.loc[v, "f1_macro"], f1_score(pair.asli, pair[v], average="macro"))
        model = joblib.load(ROOT / "model" / f"{v}.joblib")
        np.testing.assert_array_equal(model.predict(diag.ulasan), diag[v])
        np.testing.assert_allclose(model.predict_proba(diag.ulasan)[:, 1], diag["skor_"+v])
    print("LULUS | fold identik, perbandingan berpasangan dan diagnostik konsisten")
