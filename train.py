"""Eksperimen UAS. Seleksi parameter hanya memakai data latih."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from evaluation import evaluate, explain
from preprocessing import bersihkan_banyak
from konteks import konteks_banyak

ROOT = Path(__file__).resolve().parent



def run(version):
    OUT = ROOT / "output" / version
    MODEL = ROOT / "model" / (version + ".joblib")
    clean_fn = bersihkan_banyak if version == "V1" else konteks_banyak
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf8"))
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    raw = pd.read_csv(ROOT / cfg["data_path"])
    if raw.reviews.fillna("").str.strip().eq("").any() or set(raw.label) != {0, 1}:
        raise ValueError("Periksa ulasan kosong atau label di luar 0 dan 1.")
    df = raw.drop_duplicates().copy()
    df["label"] = df.label.astype(int)
    train, test = train_test_split(df, test_size=cfg["test_size"],
                                   random_state=cfg["seed"], stratify=df.label)
    print(f"Latih {len(train)}, uji {len(test)}", flush=True)
    # Aturan tetap tanpa fitting. Kosakata dipelajari ulang di setiap fold.
    groups = bersihkan_banyak(train.reviews)
    x = clean_fn(train.reviews)
    y = train.label
    splitter = StratifiedGroupKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    # Semua ulasan yang identik setelah pembersihan berada di fold yang sama.
    cv = list(splitter.split(x, y, groups=groups))
    fold_ids = np.zeros(len(x), dtype=int)
    for fold, (fit_idx, val_idx) in enumerate(cv, 1):
        fold_ids[val_idx] = fold
    if any(set(np.array(x)[a]) & set(np.array(x)[b]) for a, b in cv):
        raise ValueError("Teks identik lintas fold")
    pd.DataFrame(dict(id_sumber=train.index+1, fold_validasi=fold_ids,
                      teks_bersih=x, label=y.values)).to_csv(OUT / "folds.csv", index=False)
    pipe = Pipeline([("vec", CountVectorizer()), ("nb", MultinomialNB())])
    params = {"vec__ngram_range": [tuple(n) for n in cfg["ngram_range"]],
              "vec__max_features": cfg["max_features"], "nb__alpha": cfg["alpha"]}
    grid = GridSearchCV(pipe, params, cv=cv, scoring=cfg["scoring"], error_score="raise")
    grid.fit(x, y)
    results = pd.DataFrame(grid.cv_results_)
    cols = [c for c in results if c.startswith(("param_", "split"))]
    results[cols + ["mean_test_score", "std_test_score", "rank_test_score"]].sort_values(
        "rank_test_score").to_csv(OUT / "cv_results.csv", index=False)
    (OUT / "best_params.json").write_text(json.dumps(grid.best_params_, indent=2))
    comparison = []
    for name, vec in [("Count 1000", CountVectorizer(max_features=1000)),
                      ("TF-IDF", TfidfVectorizer(max_features=1000))]:
        scores = cross_val_score(Pipeline([("vec", vec), ("nb", MultinomialNB())]),
                                 x, y, cv=cv, scoring=cfg["scoring"], error_score="raise")
        comparison.append([name, scores.mean(), scores.std()])
    comparison.append(["Count tuning", grid.best_score_,
                       results.loc[grid.best_index_, "std_test_score"]])
    pd.DataFrame(comparison, columns=["metode", "f1_macro_cv", "std"]).to_csv(
        OUT / "model_comparison.csv", index=False)
    print(grid.best_params_, comparison, flush=True)

    # Estimator terbaik sudah di-fit ulang pada seluruh data latih oleh GridSearchCV.
    final = Pipeline([("bersih", FunctionTransformer(clean_fn)),
                      *grid.best_estimator_.steps])
    joblib.dump(final, MODEL)
    loaded = joblib.load(MODEL)
    clean = clean_fn(test.reviews)
    pred = loaded.predict(test.reviews)
    np.testing.assert_array_equal(pred, grid.predict(clean))
    overlap = set(x) & set(clean)
    audit = dict(raw=len(raw), duplicates=len(raw)-len(df), train=len(train),
                 test=len(test), overlap_clean=len(overlap), empty_clean=(x+clean).count(""),
                 test_no_features=int((loaded[:-1].transform(test.reviews).getnnz(axis=1)==0).sum()))
    print(audit)
    if overlap:
        raise ValueError("Teks bersih melintasi split. Tinjau duplikasi sebelum evaluasi.")
    explain(OUT, loaded, test)
    evaluate(OUT, test, clean, pred, loaded.predict_proba(test.reviews)[:, 1], audit)


if __name__ == "__main__":
    for version in ("V1", "V2"):
        run(version)
    from compare import compare
    compare()
