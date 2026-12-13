
import pandas as pd
import re
import json
from pathlib import Path


# ==========================================
# 1. KONFIGURASI DIREKTORI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "raw" / "dataset_pertanyaan_fast.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_FILE = OUTPUT_DIR / "dataset_bersih.csv"
SUMMARY_FILE = REPORT_DIR / "data_cleaning_summary.json"


# ==========================================
# 2. MEMBUAT DIREKTORI
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. ANONIMISASI INFORMASI PRIBADI
# ==========================================

def anonymize_pii(text):

    text = str(text)

    # Anonimisasi email
    text = re.sub(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        '[EMAIL]',
        text
    )

    # Anonimisasi nomor telepon Indonesia
    text = re.sub(
        r'(?<!\w)(?:\+62|62|0)8[0-9]{7,12}(?!\w)',
        '[NOMOR_TELEPON]',
        text
    )

    return text


# ==========================================
# 4. PREPROCESSING DASAR
# ==========================================

def clean_text(text):

    text = str(text)

    # Case folding
    text = text.lower()

    # Menghapus URL
    text = re.sub(
        r'https?://\S+|www\.\S+',
        ' ',
        text
    )

    # Menghapus karakter yang tidak diperlukan
    text = re.sub(
        r'[^a-zA-Z0-9\s\[\]]',
        ' ',
        text
    )

    # Menghapus spasi berlebihan
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# ==========================================
# 5. MEMBACA DATASET
# ==========================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = ['pertanyaan', 'label']

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Kolom {column} tidak ditemukan."
            )

    return df


# ==========================================
# 6. PEMERIKSAAN DATA KOSONG
# ==========================================

def check_missing(df):

    missing = df[
        ['pertanyaan', 'label']
    ].isnull().sum().to_dict()

    df = df.dropna(
        subset=['pertanyaan', 'label']
    ).copy()

    return df, missing


# ==========================================
# 7. PEMERIKSAAN DUPLIKAT
# ==========================================

def check_duplicates(df):

    df['pertanyaan'] = (
        df['pertanyaan'].astype(str).str.strip()
    )

    df['label'] = (
        df['label'].astype(str).str.strip()
    )

    # Identifikasi pertanyaan yang memiliki label berbeda
    conflicts = (
        df.groupby('pertanyaan')['label'].nunique()
    )

    conflicts = conflicts[conflicts > 1]

    if not conflicts.empty:
        raise ValueError(
            "Terdapat pertanyaan dengan label berbeda. "
            "Periksa dataset sebelum melanjutkan: "
            + str(conflicts.index.tolist())
        )

    before = len(df)

    df = df.drop_duplicates(
        subset=['pertanyaan', 'label'],
        keep='first'
    ).copy()

    removed = before - len(df)

    return df, removed


# ==========================================
# 8. PEMBERSIHAN DAN PRIVASI
# ==========================================

def preprocess_data(df):

    df['pertanyaan'] = (
        df['pertanyaan'].apply(anonymize_pii)
    )

    df['pertanyaan'] = (
        df['pertanyaan'].apply(clean_text)
    )

    # Menghapus pertanyaan kosong setelah cleaning
    df = df[
        df['pertanyaan'].str.strip() != ''
    ].copy()

    return df


# ==========================================
# 9. MENYIMPAN HASIL
# ==========================================

def save_results(df, missing, duplicates, total_awal):

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding='utf-8-sig'
    )

    summary = {
        'total_data_awal': int(total_awal),
        'missing_values': {
            key: int(value)
            for key, value in missing.items()
        },
        'duplikat_dihapus': int(duplicates),
        'total_data_akhir': int(len(df)),
        'jumlah_kategori': int(df['label'].nunique()),
        'distribusi_kategori': {
            str(key): int(value)
            for key, value in df['label'].value_counts().items()
        }
    }

    with open(
        SUMMARY_FILE,
        'w',
        encoding='utf-8'
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n=== HASIL PEMBERSIHAN DATA ===")
    print(f"Data awal       : {total_awal}")
    print(f"Duplikat dihapus: {duplicates}")
    print(f"Data akhir      : {len(df)}")
    print(f"Jumlah kategori : {df['label'].nunique()}")
    print("\nDistribusi kategori:")
    print(df['label'].value_counts())

    print("\nDataset disimpan:", OUTPUT_FILE)
    print("Laporan disimpan:", SUMMARY_FILE)


# ==========================================
# 10. PROGRAM UTAMA
# ==========================================

def main():

    print("=" * 55)
    print("PIPELINE OFFLINE")
    print("KLASIFIKASI TOPIK PERTANYAAN MAHASISWA FaST")
    print("=" * 55)

    df = load_dataset()

    total_awal = len(df)

    df, missing = check_missing(df)

    df, duplicates = check_duplicates(df)

    df = preprocess_data(df)

    save_results(
        df,
        missing,
        duplicates,
        total_awal
    )

    print("\nProses persiapan data selesai.")


if __name__ == "__main__":
    main()
