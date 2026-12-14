
import json
import random
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# ==========================================================
# 1. KONFIGURASI
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

INPUT_FILE = DATA_DIR / "dataset_pertanyaan_fast.csv"
FALLBACK_INPUT_FILE = DATA_DIR / "raw" / "dataset_pertanyaan_fast.csv"

OUTPUT_DIR = DATA_DIR / "processed"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_FILE = OUTPUT_DIR / "dataset_bersih.csv"
TRAIN_FILE = OUTPUT_DIR / "train.csv"
VAL_FILE = OUTPUT_DIR / "validation.csv"
TEST_FILE = OUTPUT_DIR / "test.csv"

SUMMARY_FILE = REPORT_DIR / "data_cleaning_summary.json"

RANDOM_STATE = 42

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

SIMILARITY_THRESHOLD = 0.92

STRICT_NEAR_DUPLICATE_ERROR = False


if not abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-9:
    raise ValueError(
        "Total rasio train, validation, dan test harus 1.0."
    )


# ==========================================================
# 2. NORMALISASI SINGKATAN DAN IDENTITAS
# ==========================================================

SLANG_MAP = {
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "tdk": "tidak",
    "gk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "krn": "karena",
    "jd": "jadi",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "bgt": "banget",
    "gmn": "bagaimana",
    "knp": "kenapa",
    "dmn": "di mana",
    "brp": "berapa",
    "sy": "saya",
    "sya": "saya",
    "mhs": "mahasiswa",
    "akd": "akademik",
    "mk": "mata kuliah",
    "krs": "kartu rencana studi",
    "uts": "ujian tengah semester",
    "uas": "ujian akhir semester",
}

# Isi daftar jika identitas tertentu diketahui ada di dataset.
KNOWN_NAMES: list[str] = []
KNOWN_IDENTIFIERS: list[str] = []


# ==========================================================
# 3. ANONIMISASI DATA PRIBADI
# ==========================================================

def anonymize_pii(text: str) -> str:
    """
    Menyamarkan email, nomor telepon, NIM,
    dan identitas yang terdaftar.
    """

    text = str(text)

    # Anonimisasi email.
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        " TOKENEMAIL ",
        text,
        flags=re.IGNORECASE
    )

    # Anonimisasi nomor telepon Indonesia.
    text = re.sub(
        r"(?<!\w)(?:\+62|62|0)8[0-9][\d\s-]{6,15}(?!\w)",
        " TOKENTELEPON ",
        text
    )

    # Anonimisasi NIM dengan pola 10 digit.
    text = re.sub(
        r"(?<!\d)\d{10}(?!\d)",
        " TOKENNIM ",
        text
    )

    # Anonimisasi identitas yang diketahui.
    for identifier in KNOWN_IDENTIFIERS:

        if identifier:

            text = re.sub(
                re.escape(str(identifier)),
                " TOKENIDENTITAS ",
                text,
                flags=re.IGNORECASE
            )

    # Anonimisasi nama yang diketahui.
    for name in KNOWN_NAMES:

        if name:

            pattern = (
                r"(?<!\w)"
                + re.escape(str(name))
                + r"(?!\w)"
            )

            text = re.sub(
                pattern,
                " TOKENNAMA ",
                text,
                flags=re.IGNORECASE
            )

    return text


# ==========================================================
# 4. PREPROCESSING DAN TOKENISASI
# ==========================================================

def clean_text(text: str) -> str:
    """
    Membersihkan teks melalui:
    1. Anonimisasi informasi pribadi.
    2. Case folding.
    3. Penghapusan URL.
    4. Penghapusan tanda baca dan simbol.
    5. Perapian spasi.
    """

    text = anonymize_pii(text)

    # Case folding.
    text = text.lower()

    # Menghapus URL.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Mempertahankan huruf, angka, dan spasi.
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    # Merapikan spasi.
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def normalize_words(text: str) -> str:
    """
    Menormalkan singkatan dan kata tidak baku
    berdasarkan SLANG_MAP.
    """

    normalized_tokens = []

    for token in text.split():

        replacement = SLANG_MAP.get(
            token,
            token
        )

        normalized_tokens.extend(
            replacement.split()
        )

    return " ".join(normalized_tokens)


def preprocess_text(text: str) -> str:
    """
    Pipeline preprocessing lengkap:
    1. Membersihkan teks.
    2. Menormalkan singkatan.
    """

    cleaned_text = clean_text(text)

    normalized_text = normalize_words(
        cleaned_text
    )

    return normalized_text


# ==========================================================
# 5. MEMBACA DATASET
# ==========================================================

def load_dataset():
    """
    Membaca dataset CSV dan menyeragamkan
    nama kolom menjadi text dan label.
    """

    if INPUT_FILE.exists():

        input_file = INPUT_FILE

    elif FALLBACK_INPUT_FILE.exists():

        input_file = FALLBACK_INPUT_FILE

    else:

        raise FileNotFoundError(
            "Dataset tidak ditemukan. Periksa lokasi berikut:\n"
            f"- {INPUT_FILE}\n"
            f"- {FALLBACK_INPUT_FILE}"
        )

    try:

        df = pd.read_csv(
            input_file,
            encoding="utf-8-sig",
            sep=None,
            engine="python"
        )

    except Exception as error:

        raise RuntimeError(
            f"Gagal membaca file CSV: {error}"
        ) from error

    if df.empty:

        raise ValueError(
            "Dataset tidak memiliki baris data."
        )

    # Menyeragamkan nama kolom.
    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    if "pertanyaan" in df.columns:

        question_column = "pertanyaan"

    elif "text" in df.columns:

        question_column = "text"

    else:

        raise ValueError(
            "Kolom pertanyaan tidak ditemukan. "
            "Gunakan 'text' atau 'pertanyaan'. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    if "label" not in df.columns:

        raise ValueError(
            "Kolom 'label' tidak ditemukan. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    df = df[
        [question_column, "label"]
    ].copy()

    df.rename(
        columns={
            question_column: "text"
        },
        inplace=True
    )

    print(
        f"Dataset dibaca dari: {input_file}"
    )

    return df, input_file


# ==========================================================
# 6. PEMERIKSAAN MISSING VALUE
# ==========================================================

def check_missing(df: pd.DataFrame):
    """
    Menghapus baris dengan pertanyaan
    atau label kosong.
    """

    df = df.copy()

    missing_values = {
        column: int(df[column].isna().sum())
        for column in ["text", "label"]
    }

    before = len(df)

    df.dropna(
        subset=["text", "label"],
        inplace=True
    )

    df["text"] = (
        df["text"]
        .astype(str)
        .str.strip()
    )

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
    )

    df = df[
        (df["text"] != "") &
        (df["label"] != "")
    ].copy()

    removed = before - len(df)

    return (
        df.reset_index(drop=True),
        missing_values,
        removed
    )


# ==========================================================
# 7. PREPROCESSING DATASET
# ==========================================================

def preprocess_dataset(df: pd.DataFrame):
    """
    Menerapkan preprocessing yang sama
    pada setiap pertanyaan.
    """

    df = df.copy()

    df["text"] = df["text"].apply(
        preprocess_text
    )

    before = len(df)

    df = df[
        df["text"].str.strip() != ""
    ].copy()

    removed_empty = before - len(df)

    return (
        df.reset_index(drop=True),
        removed_empty
    )


# ==========================================================
# 8. PEMERIKSAAN DUPLIKAT DAN KONFLIK LABEL
# ==========================================================

def check_duplicates(df: pd.DataFrame):
    """
    Memeriksa teks identik.

    Teks identik dengan label berbeda
    menyebabkan proses dihentikan.

    Duplikat identik dengan label sama
    disimpan satu kali.
    """

    df = df.copy()

    label_counts = (
        df.groupby("text")["label"]
        .nunique()
    )

    conflicts = label_counts[
        label_counts > 1
    ]

    if not conflicts.empty:

        examples = conflicts.index.tolist()[:10]

        raise ValueError(
            "Ditemukan pertanyaan identik dengan label berbeda. "
            "Periksa label pada dataset sumber.\n"
            f"Contoh pertanyaan: {examples}"
        )

    before = len(df)

    df = df.drop_duplicates(
        subset=["text"],
        keep="first"
    ).reset_index(drop=True)

    removed = before - len(df)

    return df, removed


# ==========================================================
# 9. PEMERIKSAAN PERTANYAAN SANGAT MIRIP
# ==========================================================

def check_near_duplicates(df: pd.DataFrame):
    """
    Mendeteksi kemiripan leksikal
    menggunakan TF-IDF karakter dan cosine similarity.

    Pasangan di atas ambang dilaporkan
    untuk pemeriksaan manual.
    """

    if len(df) < 2:

        return []

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        dtype=float
    )

    matrix = vectorizer.fit_transform(
        df["text"]
    )

    neighbors = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    neighbors.fit(matrix)

    distances, indices = neighbors.radius_neighbors(
        matrix,
        radius=(1.0 - SIMILARITY_THRESHOLD) + 1e-12,
        return_distance=True
    )

    similar_pairs = []

    seen_pairs = set()

    for row_index, (
        row_distances,
        row_indices
    ) in enumerate(zip(distances, indices)):

        for distance, neighbor_index in zip(
            row_distances,
            row_indices
        ):

            if row_index == neighbor_index:

                continue

            pair = tuple(
                sorted(
                    (
                        int(row_index),
                        int(neighbor_index)
                    )
                )
            )

            if pair in seen_pairs:

                continue

            seen_pairs.add(pair)

            similarity = 1.0 - float(distance)

            if similarity >= SIMILARITY_THRESHOLD:

                similar_pairs.append({

                    "baris_1": pair[0] + 1,

                    "baris_2": pair[1] + 1,

                    "kemiripan": round(
                        similarity,
                        4
                    ),

                    "pertanyaan_1": df.iloc[pair[0]]["text"],

                    "label_1": df.iloc[pair[0]]["label"],

                    "pertanyaan_2": df.iloc[pair[1]]["text"],

                    "label_2": df.iloc[pair[1]]["label"]

                })

    return similar_pairs


# ==========================================================
# 10. PEMBAGIAN DATASET STRATIFIKASI
# ==========================================================

def calculate_split_counts(total: int):
    """
    Menghitung jumlah data setiap split
    dengan pembulatan terkontrol.
    """

    if total < 3:

        raise ValueError(
            "Setiap kategori minimal memiliki 3 data unik "
            "agar dapat masuk ke train, validation, dan test."
        )

    raw_counts = [
        total * TRAIN_RATIO,
        total * VAL_RATIO,
        total * TEST_RATIO
    ]

    counts = [
        int(value)
        for value in raw_counts
    ]

    remainder = total - sum(counts)

    fractions = [
        raw_counts[index] - counts[index]
        for index in range(3)
    ]

    order = sorted(
        range(3),
        key=lambda index: fractions[index],
        reverse=True
    )

    for index in order[:remainder]:

        counts[index] += 1

    for index in range(3):

        if counts[index] == 0:

            donor = max(
                range(3),
                key=lambda item: counts[item]
            )

            if counts[donor] <= 1:

                raise ValueError(
                    "Jumlah data per kategori "
                    "tidak cukup untuk tiga split."
                )

            counts[donor] -= 1

            counts[index] += 1

    return counts


def split_dataset(df: pd.DataFrame):
    """
    Membagi dataset secara stratifikasi
    berdasarkan label.
    """

    if df.empty:

        raise ValueError(
            "Dataset kosong dan tidak dapat dibagi."
        )

    class_counts = df["label"].value_counts()

    insufficient = class_counts[
        class_counts < 3
    ]

    if not insufficient.empty:

        raise ValueError(
            "Kategori berikut memiliki kurang dari 3 data unik:\n"
            f"{insufficient.to_dict()}\n"
            "Tambahkan data atau tinjau kembali kategori tersebut."
        )

    rng = random.Random(RANDOM_STATE)

    train_records = []
    val_records = []
    test_records = []

    for _, group in df.groupby(
        "label",
        sort=True
    ):

        records = group.to_dict("records")

        rng.shuffle(records)

        n_train, n_val, n_test = calculate_split_counts(
            len(records)
        )

        train_records.extend(
            records[:n_train]
        )

        val_records.extend(
            records[n_train:n_train + n_val]
        )

        test_records.extend(
            records[n_train + n_val:n_train + n_val + n_test]
        )

    train_df = pd.DataFrame(
        train_records,
        columns=df.columns
    )

    val_df = pd.DataFrame(
        val_records,
        columns=df.columns
    )

    test_df = pd.DataFrame(
        test_records,
        columns=df.columns
    )

    train_df = train_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    val_df = val_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    test_df = test_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Memastikan tidak ada teks identik
    # yang masuk ke lebih dari satu split.
    train_text = set(train_df["text"])

    val_text = set(val_df["text"])

    test_text = set(test_df["text"])

    if train_text & val_text:

        raise RuntimeError(
            "Data identik ditemukan pada train dan validation."
        )

    if train_text & test_text:

        raise RuntimeError(
            "Data identik ditemukan pada train dan test."
        )

    if val_text & test_text:

        raise RuntimeError(
            "Data identik ditemukan pada validation dan test."
        )

    if (
        len(train_df) +
        len(val_df) +
        len(test_df)
    ) != len(df):

        raise RuntimeError(
            "Jumlah data hasil split tidak sesuai."
        )

    return train_df, val_df, test_df


# ==========================================================
# 11. MENYIMPAN DATASET DAN LAPORAN
# ==========================================================

def save_results(
    df,
    total_awal,
    missing_values,
    removed_missing,
    removed_empty,
    removed_duplicates,
    near_duplicate_pairs,
    input_file,
    train_df,
    val_df,
    test_df
):
    """
    Menyimpan dataset bersih, hasil split,
    dan laporan data cleaning.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    train_df.to_csv(
        TRAIN_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    val_df.to_csv(
        VAL_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    test_df.to_csv(
        TEST_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    def split_info(split_df):

        return {

            "jumlah": int(len(split_df)),

            "persentase": round(
                len(split_df) / len(df) * 100,
                2
            ),

            "distribusi_label": {

                str(label): int(count)

                for label, count in (
                    split_df["label"]
                    .value_counts()
                    .sort_index()
                    .items()
                )

            }

        }

    summary = {

        "nama_proyek": (
            "Klasifikasi Topik Pertanyaan Mahasiswa FaST"
        ),

        "input_file": str(input_file),

        "total_data_awal": int(total_awal),

        "missing_values": missing_values,

        "baris_kosong_dihapus": int(removed_missing),

        "pertanyaan_kosong_setelah_preprocessing": int(removed_empty),

        "duplikat_identik_dihapus": int(removed_duplicates),

        "total_data_akhir": int(len(df)),

        "jumlah_kategori": int(df["label"].nunique()),

        "distribusi_kategori": {

            str(label): int(count)

            for label, count in (
                df["label"]
                .value_counts()
                .sort_index()
                .items()
            )

        },

        "rasio_split_target": {

            "train": TRAIN_RATIO,

            "validation": VAL_RATIO,

            "test": TEST_RATIO

        },

        "pembagian_dataset": {

            "train": split_info(train_df),

            "validation": split_info(val_df),

            "test": split_info(test_df)

        },

        "preprocessing": [

            "anonimisasi informasi pribadi",

            "case folding",

            "penghapusan URL",

            "penghapusan tanda baca dan simbol tidak relevan",

            "normalisasi singkatan",

            "tokenisasi berbasis pemisahan spasi"

        ],

        "pemeriksaan_kemiripan": {

            "metode": (
                "TF-IDF karakter dengan cosine similarity"
            ),

            "ambang": SIMILARITY_THRESHOLD,

            "pasangan_di_atas_ambang": int(
                len(near_duplicate_pairs)
            ),

            "contoh_pasangan": near_duplicate_pairs[:20]

        },

        "random_state": RANDOM_STATE

    }

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Menampilkan ringkasan.
    print("\n" + "=" * 60)

    print("HASIL PEMBERSIHAN DATASET")

    print("=" * 60)

    print(f"Data awal                    : {total_awal}")

    print(
        f"Missing values               : "
        f"{sum(missing_values.values())}"
    )

    print(
        f"Baris kosong dihapus         : {removed_missing}"
    )

    print(
        f"Kosong setelah preprocessing : {removed_empty}"
    )

    print(
        f"Duplikat identik dihapus     : {removed_duplicates}"
    )

    print(
        f"Pasangan sangat mirip        : {len(near_duplicate_pairs)}"
    )

    print(
        f"Data akhir                   : {len(df)}"
    )

    print(
        f"Jumlah kategori              : {df['label'].nunique()}"
    )

    print("\nDistribusi kategori:")

    print(
        df["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nPembagian dataset:")

    print(
        f"Train      : {len(train_df)} "
        f"({len(train_df) / len(df) * 100:.2f}%)"
    )

    print(
        f"Validation : {len(val_df)} "
        f"({len(val_df) / len(df) * 100:.2f}%)"
    )

    print(
        f"Test       : {len(test_df)} "
        f"({len(test_df) / len(df) * 100:.2f}%)"
    )

    print("\nFile berhasil disimpan:")

    print(f"Dataset bersih : {OUTPUT_FILE}")

    print(f"Train          : {TRAIN_FILE}")

    print(f"Validation     : {VAL_FILE}")

    print(f"Test           : {TEST_FILE}")

    print(f"Laporan JSON   : {SUMMARY_FILE}")


# ==========================================================
# 12. PROGRAM UTAMA
# ==========================================================

def main():

    print("=" * 60)

    print("PIPELINE OFFLINE - DATA CLEANING")

    print(
        "KLASIFIKASI TOPIK PERTANYAAN MAHASISWA FaST"
    )

    print("=" * 60)

    # Tahap 1: membaca dataset.
    df, input_file = load_dataset()

    total_awal = len(df)

    print(
        f"\n[1/7] Dataset berhasil dibaca: {total_awal} baris"
    )

    # Tahap 2: pemeriksaan missing value.
    df, missing_values, removed_missing = check_missing(df)

    print(
        "[2/7] Pemeriksaan missing value selesai"
    )

    # Tahap 3: anonimisasi dan preprocessing.
    df, removed_empty = preprocess_dataset(df)

    print(
        "[3/7] Anonimisasi dan preprocessing selesai"
    )

    if df.empty:

        raise ValueError(
            "Tidak ada data tersisa setelah preprocessing."
        )

    # Tahap 4: pemeriksaan duplikat identik.
    df, removed_duplicates = check_duplicates(df)

    print(
        "[4/7] Pemeriksaan duplikat identik selesai"
    )

    if df.empty:

        raise ValueError(
            "Tidak ada data tersisa setelah pemeriksaan duplikat."
        )

    # Tahap 5: deteksi pertanyaan sangat mirip.
    near_duplicate_pairs = check_near_duplicates(df)

    if near_duplicate_pairs:

        print(
            f"\n[!] Ditemukan {len(near_duplicate_pairs)} "
            "pasangan pertanyaan sangat mirip:"
        )

        for pair in near_duplicate_pairs[:20]:

            print(
                f"    - Kemiripan {pair['kemiripan']:.2%}: "
                f"{pair['pertanyaan_1']} <-> "
                f"{pair['pertanyaan_2']}"
            )

        if STRICT_NEAR_DUPLICATE_ERROR:

            raise ValueError(
                f"Ditemukan {len(near_duplicate_pairs)} "
                "pasangan pertanyaan yang sangat mirip. "
                "Periksa dataset sumber, lalu jalankan ulang."
            )

    else:

        print(
            "[5/7] Tidak ditemukan pasangan "
            "di atas ambang kemiripan."
        )

    # Tahap 6: pembagian data secara stratifikasi.
    train_df, val_df, test_df = split_dataset(df)

    print(
        "[6/7] Split train, validation, dan test selesai"
    )

    # Tahap 7: menyimpan hasil.
    save_results(
        df=df,
        total_awal=total_awal,
        missing_values=missing_values,
        removed_missing=removed_missing,
        removed_empty=removed_empty,
        removed_duplicates=removed_duplicates,
        near_duplicate_pairs=near_duplicate_pairs,
        input_file=input_file,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df
    )

    print(
        "\n[7/7] Pipeline data cleaning berhasil dijalankan."
    )


# ==========================================================
# 13. EKSEKUSI PROGRAM
# ==========================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\n" + "!" * 60)

        print("PIPELINE DATA CLEANING GAGAL")

        print(
            f"Jenis error: {type(error).__name__}"
        )

        print(
            f"Penyebab: {error}"
        )

        print("!" * 60)

        raise
