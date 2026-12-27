"""Ringkas evaluasi berpasangan. Diagnostik dipisahkan dari uji proyek."""
import json
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


def compare():
    diag = pd.read_csv(ROOT / "data/diagnostik.csv")
    summary = []
    for version in ["V1", "V2"]:
        folder = OUT / version
        metrics = json.loads((folder / "evaluation_metrics.json").read_text())
        cv = pd.read_csv(folder / "model_comparison.csv").iloc[-1]
        test = pd.read_csv(folder / "prediksi_test.csv")
        if version == "V1":
            pair = test[["id_sumber", "ulasan", "asli"]].copy()
        pd.testing.assert_frame_equal(pair[["id_sumber", "ulasan", "asli"]],
                                      test[["id_sumber", "ulasan", "asli"]])
        pair[version] = test.prediksi
        model = joblib.load(ROOT / "model" / f"{version}.joblib")
        diag[version] = model.predict(diag.ulasan)
        diag["skor_"+version] = model.predict_proba(diag.ulasan)[:, 1]
        macro = metrics["report"]["macro avg"]
        summary.append(dict(versi=version, cv_f1=cv.f1_macro_cv, cv_std=cv["std"],
                            akurasi=metrics["accuracy"], f1_macro=metrics["f1_macro"],
                            precision_macro=macro["precision"], recall_macro=macro["recall"],
                            benar=int((test.asli == test.prediksi).sum())))
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "perbandingan.csv", index=False)
    pair["status"] = ["keduanya benar" if a == b == c else "keduanya salah" if b == c
                      else "membaik" if a == c else "memburuk"
                      for a,b,c in zip(pair.asli, pair.V1, pair.V2)]
    pair.to_csv(OUT / "pasangan_uji.csv", index=False)
    diag.to_csv(OUT / "diagnostik.csv", index=False)
    print(result.to_string(index=False))
    print(pair.status.value_counts())
    print(diag.to_string(index=False))
    print("Pilihan berdasarkan CV:", result.loc[result.cv_f1.idxmax(), "versi"])


if __name__ == "__main__":
    compare()
