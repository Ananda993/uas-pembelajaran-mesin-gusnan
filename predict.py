"""Gunakan V2 secara default atau bandingkan langsung dengan V1."""
import argparse
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
LABEL = ["Negatif/Netral", "Positif"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versi", choices=["V1", "V2", "semua"], default="V2")
    parser.add_argument("teks", nargs="*")
    args = parser.parse_args()
    versions = ["V1", "V2"] if args.versi == "semua" else [args.versi]
    models = {v: joblib.load(ROOT / "model" / f"{v}.joblib") for v in versions}
    for text in args.teks or [input("Masukkan ulasan: ")]:
        print(text)
        for version, model in models.items():
            if model[:-1].transform([text]).nnz == 0:
                print(version, "Tidak ada fitur yang dikenali.")
                continue
            label = model.predict([text])[0]
            score = model.predict_proba([text])[0, 1]
            print(f"{version} | {LABEL[label]} | skor positif {score:.3f}")


if __name__ == "__main__":
    main()
