import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, classification_report, confusion_matrix

from hasil_eksekusi import clean_text

RANDOM_SEED = 42
MODEL_VERSION = "v1.0"

LABEL_MAP = {
    "0": "Akademik & Perkuliahan",
    "1": "Skripsi, Tugas Akhir & Seminar",
    "2": "Administrasi & Keuangan",
    "3": "Fasilitas, Laboratorium & Akun Kampus",
    "4": "Informasi Umum & Lainnya",
}

def run_offline_pipeline(data_path="data/dataset_pertanyaan_fast.csv", version=MODEL_VERSION):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # 1. Load & cek kualitas data
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    # Simpan dataset bersih
    df[["clean_text", "label"]].to_csv("data/data_bersih.csv", index=False)

    # 2. Split Train (60%), Validation (20%), Test (20%) secara stratifikasi tanpa kebocoran data
    train_df, temp_df = train_test_split(
        df, test_size=0.40, random_state=RANDOM_SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df["label"]
    )

    # 3. Ekstraksi fitur TF-IDF (HANYA fit pada data train)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_df["clean_text"])
    X_val = vectorizer.transform(val_df["clean_text"])
    X_test = vectorizer.transform(test_df["clean_text"])

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    # 4. Pelatihan Model Baseline vs Pembanding & Seleksi via Validation
    candidates = {
        "Baseline_LogisticRegression": LogisticRegression(C=2.0, max_iter=1000, random_state=RANDOM_SEED),
        "Pembanding_LinearSVM": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=RANDOM_SEED), cv=3
        ),
    }

    best_name = None
    best_model = None
    best_val_f1 = -1.0
    eval_records = []

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        val_preds = clf.predict(X_val)
        val_macro_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
        eval_records.append({
            "model_version": version,
            "model_name": name,
            "split": "validation",
            "macro_f1": round(float(val_macro_f1), 4),
        })
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_name = name
            best_model = clf

    # 5. Evaluasi Akhir Model Terpilih pada Test Set
    test_preds = best_model.predict(X_test)
    test_macro_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, test_preds)

    eval_records.append({
        "model_version": version,
        "model_name": best_name,
        "split": "test",
        "macro_f1": round(float(test_macro_f1), 4),
    })

    pd.DataFrame(eval_records).to_csv("reports/hasil_evaluasi.csv", index=False)
    pd.DataFrame(cm).to_csv("reports/confusion_matrix.csv", index=False)

    # Simpan analisis prediksi salah pada test set
    test_analysis = test_df.copy()
    test_analysis["pred_label"] = test_preds
    test_analysis["true_topic"] = test_analysis["label"].astype(str).map(LABEL_MAP)
    test_analysis["pred_topic"] = test_analysis["pred_label"].astype(str).map(LABEL_MAP)
    test_analysis["is_correct"] = test_analysis["label"] == test_analysis["pred_label"]
    test_analysis.to_csv("reports/prediksi_test_detail.csv", index=False)

    # 6. Simpan Artefak Model ke models/
    joblib.dump(best_model, "models/model.joblib")
    joblib.dump(vectorizer, "models/tfidf.joblib")

    with open("models/label_map.json", "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2, ensure_ascii=False)

    config = {
        "project_name": "Klasifikasi Topik Pertanyaan Mahasiswa Chatbot FaST",
        "model_version": version,
        "selected_model": best_name,
        "random_seed": RANDOM_SEED,
        "split_ratio": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "dataset_counts": {
            "total_clean": int(len(df)),
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "validation_macro_f1": round(float(best_val_f1), 4),
        "test_macro_f1": round(float(test_macro_f1), 4),
        "confidence_threshold": 0.35,
    }
    with open("models/config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"[{version}] Model terpilih: {best_name}")
    print(f"[{version}] Validation Macro-F1: {best_val_f1:.4f} | Test Macro-F1: {test_macro_f1:.4f}")
    print("\nClassification Report (Test):\n")
    print(classification_report(y_test, test_preds, zero_division=0))

if __name__ == "__main__":
    run_offline_pipeline()
