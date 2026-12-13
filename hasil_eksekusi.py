
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ==========================================================
# 1. KONFIGURASI DIREKTORI
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_FILES = {
    "Train": [
        "train.csv",
        "dataset_train.csv",
        "data_train.csv"
    ],
    "Validation": [
        "validation.csv",
        "val.csv",
        "dataset_validation.csv",
        "data_validation.csv"
    ],
    "Test": [
        "test.csv",
        "dataset_test.csv",
        "data_test.csv"
    ]
}

MODEL_FILES = [
    "model.joblib",
    "best_model.joblib",
    "classifier.joblib"
]

VECTORIZER_FILES = [
    "tfidf.joblib",
    "tfidf_vectorizer.joblib",
    "vectorizer.joblib"
]


# ==========================================================
# 2. MEMUAT DATASET
# ==========================================================

def load_dataset(file_path):

    file_path = Path(file_path)

    empty_df = pd.DataFrame(
        columns=["text", "label"]
    )

    print(f"\nMembaca dataset: {file_path.name}")

    if not file_path.is_file():
        print("[PERINGATAN] File tidak ditemukan.")
        return empty_df, "text"

    try:
        try:
            df = pd.read_csv(
                file_path,
                encoding="utf-8"
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                file_path,
                encoding="latin-1"
            )

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        OSError
    ) as error:

        print(f"[PERINGATAN] Gagal membaca CSV: {error}")
        return empty_df, "text"

    if df.empty:
        print("[PERINGATAN] Dataset kosong.")
        return empty_df, "text"

    # Mencari kolom pertanyaan
    text_columns = [
        "text",
        "pertanyaan",
        "cleaned_text"
    ]

    text_column = next(
        (
            column for column in text_columns
            if column in df.columns
        ),
        None
    )

    # Memeriksa kolom wajib
    if text_column is None or "label" not in df.columns:

        print("[PERINGATAN] Kolom teks atau label tidak tersedia.")
        print("Kolom yang tersedia:", list(df.columns))

        return empty_df, "text"

    total_awal = len(df)

    # Membersihkan nilai kosong
    df = df.dropna(
        subset=[text_column, "label"]
    ).copy()

    df[text_column] = (
        df[text_column]
        .astype(str)
        .str.strip()
    )

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
    )

    # Menghapus baris kosong
    df = df[
        (df[text_column] != "") &
        (df["label"] != "") &
        (df[text_column].str.lower() != "nan") &
        (df["label"].str.lower() != "nan")
    ].copy()

    # Tidak menghapus data duplikat
    df = df.reset_index(drop=True)

    print(f"Data awal       : {total_awal}")
    print(f"Data digunakan  : {len(df)}")
    print(f"Data dibersihkan: {total_awal - len(df)}")

    if df.empty:
        print("[PERINGATAN] Tidak ada data valid.")

    return df, text_column


def find_dataset(split_name):

    candidates = DATASET_FILES[split_name]

    for filename in candidates:

        file_path = DATA_DIR / filename

        if file_path.is_file():
            return file_path

    print(
        f"\n[PERINGATAN] Dataset {split_name} "
        f"tidak ditemukan di {DATA_DIR}"
    )

    print("Nama file yang dicari:", candidates)

    return None


# ==========================================================
# 3. MEMUAT MODEL DAN TF-IDF
# ==========================================================

def find_artifact(directory, filenames):

    for filename in filenames:

        file_path = directory / filename

        if file_path.is_file():
            return file_path

    return None


def load_artifacts():

    print("\n" + "=" * 60)
    print("MEMUAT MODEL DAN VECTORIZER")
    print("=" * 60)

    model_path = find_artifact(
        MODEL_DIR,
        MODEL_FILES
    )

    vectorizer_path = find_artifact(
        MODEL_DIR,
        VECTORIZER_FILES
    )

    if model_path is None:
        raise FileNotFoundError(
            "Model tidak ditemukan di folder models."
        )

    if vectorizer_path is None:
        raise FileNotFoundError(
            "TF-IDF tidak ditemukan di folder models."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    print(f"Model      : {model_path.name}")
    print(f"Vectorizer : {vectorizer_path.name}")

    label_map_path = MODEL_DIR / "label_map.json"

    if label_map_path.is_file():

        try:
            with open(
                label_map_path,
                "r",
                encoding="utf-8"
            ) as file:

                label_map = json.load(file)

            print("Label map  : berhasil dibaca")

        except (json.JSONDecodeError, OSError) as error:

            label_map = None

            print(
                f"[PERINGATAN] Label map gagal dibaca: {error}"
            )

    else:

        label_map = None
        print("Label map  : tidak ditemukan")

    return model, vectorizer, label_map


# ==========================================================
# 4. PREDIKSI MODEL
# ==========================================================

def predict_model(texts, model, vectorizer):

    # Mendukung model dengan TF-IDF terpisah
    # dan model Pipeline yang menerima teks langsung.

    try:

        features = vectorizer.transform(texts)

        predictions = model.predict(features)

        return predictions

    except (TypeError, ValueError, AttributeError):

        # Alternatif jika model merupakan Pipeline
        predictions = model.predict(texts)

        return predictions


# ==========================================================
# 5. EVALUASI MODEL
# ==========================================================

def evaluate_model(
    name,
    df,
    text_column,
    model,
    vectorizer
):

    print("\n" + "=" * 60)
    print(f"EVALUASI DATASET {name.upper()}")
    print("=" * 60)

    if df is None or df.empty:

        print(
            f"[PERINGATAN] Dataset {name} kosong. "
            "Evaluasi dilewati."
        )

        return None

    start_time = time.time()

    X = df[text_column].astype(str).tolist()
    y_true = df["label"].astype(str).tolist()

    try:

        y_pred = predict_model(
            X,
            model,
            vectorizer
        )

        y_pred = [str(value) for value in y_pred]

    except Exception as error:

        print("[ERROR] Prediksi model gagal.")
        print(f"Keterangan: {error}")

        return None

    if len(y_true) != len(y_pred):

        print("[ERROR] Jumlah prediksi tidak sesuai jumlah data.")
        return None

    # Menghitung metrik
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    labels = sorted(
        set(y_true) | set(y_pred)
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    duration = time.time() - start_time

    # Menampilkan hasil
    print(f"Jumlah data : {len(df)}")
    print(f"Accuracy    : {accuracy:.4f}")
    print(f"F1-Score    : {f1:.4f}")
    print(f"Waktu       : {duration:.4f} detik")

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=labels,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    # Menyimpan confusion matrix
    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_df.index.name = "Aktual"

    matrix_file = (
        REPORT_DIR /
        f"confusion_matrix_{name.lower()}.csv"
    )

    matrix_df.to_csv(matrix_file)

    # Menyimpan detail prediksi
    detail_df = df.copy()

    detail_df["prediksi"] = y_pred

    detail_df["hasil"] = [
        "Benar" if actual == predicted else "Salah"
        for actual, predicted in zip(y_true, y_pred)
    ]

    detail_file = (
        REPORT_DIR /
        f"prediksi_{name.lower()}_detail.csv"
    )

    detail_df.to_csv(
        detail_file,
        index=False
    )

    print(f"\nLaporan matrix : {matrix_file.name}")
    print(f"Detail prediksi: {detail_file.name}")

    return {
        "Dataset": name,
        "Jumlah Data": len(df),
        "Accuracy": accuracy,
        "F1-Score": f1,
        "Waktu (detik)": duration
    }


# ==========================================================
# 6. PREDIKSI PERTANYAAN BARU
# ==========================================================

def predict_question(
    question,
    model,
    vectorizer
):

    if not isinstance(question, str) or not question.strip():

        print("[PERINGATAN] Pertanyaan tidak boleh kosong.")
        return None

    prediction = predict_model(
        [question.strip()],
        model,
        vectorizer
    )

    return str(prediction[0])


def show_online_result(model, vectorizer):

    print("\n" + "=" * 60)
    print("PREDIKSI PERTANYAAN BARU")
    print("=" * 60)

    question = (
        "Bagaimana cara mengurus surat "
        "keterangan aktif mahasiswa?"
    )

    print("Pertanyaan:")
    print(question)

    try:

        result = predict_question(
            question,
            model,
            vectorizer
        )

        if result is not None:

            print("\nHasil klasifikasi:")
            print(f"Topik: {result}")

    except Exception as error:

        print("[PERINGATAN] Prediksi pertanyaan gagal.")
        print(f"Keterangan: {error}")


# ==========================================================
# 7. PROGRAM UTAMA
# ==========================================================

def main():

    print("\n" + "=" * 60)
    print("SISTEM EVALUASI MODEL KLASIFIKASI TOPIK")
    print("CHATBOT PERTANYAAN MAHASISWA FaST")
    print("=" * 60)

    print(f"Direktori project: {BASE_DIR}")

    # Memuat model
    try:

        model, vectorizer, label_map = load_artifacts()

    except Exception as error:

        print("\n[ERROR] Gagal memuat model.")
        print(f"Keterangan: {error}")

        return

    # Memuat dataset
    datasets = {}

    print("\n" + "=" * 60)
    print("MEMUAT DATASET")
    print("=" * 60)

    for split_name in ["Train", "Validation", "Test"]:

        file_path = find_dataset(split_name)

        if file_path is None:

            datasets[split_name] = (
                pd.DataFrame(columns=["text", "label"]),
                "text"
            )

            continue

        datasets[split_name] = load_dataset(
            file_path
        )

    # Evaluasi semua dataset yang tersedia
    results = []

    for split_name in ["Train", "Validation", "Test"]:

        df, text_column = datasets[split_name]

        result = evaluate_model(
            split_name,
            df,
            text_column,
            model,
            vectorizer
        )

        if result is not None:
            results.append(result)

    # Simpan ringkasan evaluasi
    if results:

        summary_df = pd.DataFrame(results)

        summary_file = REPORT_DIR / "hasil_evaluasi.csv"

        summary_df.to_csv(
            summary_file,
            index=False
        )

        print("\n" + "=" * 60)
        print("RINGKASAN HASIL EVALUASI")
        print("=" * 60)

        print(
            summary_df.to_string(
                index=False
            )
        )

        print(f"\nRingkasan disimpan: {summary_file}")

    else:

        print(
            "\n[PERINGATAN] Tidak ada dataset valid "
            "yang berhasil dievaluasi."
        )

    # Prediksi pertanyaan baru
    show_online_result(
        model,
        vectorizer
    )

    print("\n" + "=" * 60)
    print("PROSES SELESAI")
    print("=" * 60)

    print(f"Folder laporan: {REPORT_DIR}")


# ==========================================================
# 8. EKSEKUSI PROGRAM
# ==========================================================

if __name__ == "__main__":
    main()
