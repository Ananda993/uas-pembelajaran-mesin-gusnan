"""Ringkasan angka, contoh prediksi dan visualisasi untuk data uji."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

LABELS = ["Negatif/Netral", "Positif"]


def evaluate(out, test, clean, pred, scores, audit):
    cm = confusion_matrix(test.label, pred, labels=[0, 1])
    report = classification_report(test.label, pred, labels=[0, 1], target_names=LABELS,
                                   output_dict=True, zero_division=0)
    metrics = dict(data=audit, accuracy=report.pop("accuracy"),
                   f1_macro=report["macro avg"]["f1-score"], labels=LABELS,
                   confusion_matrix=cm.tolist(), report=report)
    print(json.dumps(metrics, indent=2))
    (out / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv", index_label="kelas")
    rows = pd.DataFrame(dict(id_sumber=test.index+1, ulasan=test.reviews.values,
                             teks_bersih=clean, asli=test.label.values, prediksi=pred,
                             prob_positif=scores))
    rows["hasil"] = ["TN" if a == p == 0 else "TP" if a == p == 1 else
                     "FP" if p == 1 else "FN" for a, p in zip(rows.asli, pred)]
    rows.to_csv(out / "prediksi_test.csv", index=False)
    rows[rows.asli != rows.prediksi].to_csv(out / "error_analysis.csv", index=False)
    # Pilih ulasan ringkas untuk mewakili prediksi benar dan dua arah kesalahan.
    ordered = rows.sort_values("ulasan", key=lambda s: s.str.len(), kind="stable")
    examples = ordered.drop_duplicates("hasil").set_index("hasil")
    keys = [k for k in ["TP", "FP", "FN", "TN"] if k in examples.index][:3]
    sample = examples.loc[keys].reset_index()
    if len(sample) < 3:
        sample = pd.concat([sample, ordered]).drop_duplicates("id_sumber").head(3)
    sample.to_csv(out / "contoh_prediksi.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.3, 4.7), layout="constrained")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=23,
                    weight="bold", color="white" if cm[i, j] > cm.max()*.55 else "#123251")
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set(xlabel="Prediksi model", ylabel="Label aktual")
    ax.set_title(f"Confusion matrix  •  {len(rows)} ulasan uji", pad=14, weight="bold")
    fig.savefig(out / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def explain(out, model, test):
    """Kontribusi setiap fitur ke log odds positif terhadap kelas 0."""
    import numpy as np
    vec, nb = model.named_steps["vec"], model.named_steps["nb"]
    names = vec.get_feature_names_out()
    delta = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    prior = nb.class_log_prior_[1] - nb.class_log_prior_[0]
    matrix = model[:-1].transform(test.reviews)
    records = []
    for i, source in enumerate(test.index):
        row = matrix.getrow(i)
        values = delta[row.indices] * row.data
        records.append([source+1, "(prior)", prior])
        for j in np.argsort(-np.abs(values)):
            records.append([source+1, names[row.indices[j]], values[j]])
    table = pd.DataFrame(records, columns=["id_sumber", "fitur", "kontribusi_log_odds"])
    odds = table.groupby("id_sumber", sort=False).kontribusi_log_odds.sum()
    logs = model.predict_log_proba(test.reviews)
    np.testing.assert_allclose(odds, logs[:, 1]-logs[:, 0], atol=1e-9)
    table.to_csv(out / "kontribusi_fitur.csv", index=False)
