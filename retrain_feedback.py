import pandas as pd
from train_offline import run_offline_pipeline

def apply_feedback_cycle():
    """Mengambil koreksi pengguna dari log_demo.csv, menambahkannya ke dataset, dan melatih model v1.1."""
    base_df = pd.read_csv("data/dataset_pertanyaan_fast.csv")
    log_df = pd.read_csv("logs/log_demo.csv")

    corrections = log_df[log_df["corrected_label"].notna() & (log_df["corrected_label"].astype(str).str.strip() != "")]
    if len(corrections) == 0:
        print("Tidak ada koreksi label baru pada log.")
        return

    new_rows = pd.DataFrame({
        "text": corrections["anonymized_query"],
        "label": corrections["corrected_label"].astype(int),
    })

    updated_df = pd.concat([base_df, new_rows], ignore_index=True)
    updated_df.to_csv("data/dataset_pertanyaan_fast_v1_1.csv", index=False)

    print(f"Menambahkan {len(new_rows)} data koreksi umpan balik. Melatih ulang model v1.1...")
    run_offline_pipeline(data_path="data/dataset_pertanyaan_fast_v1_1.csv", version="v1.1")

if __name__ == "__main__":
    apply_feedback_cycle()
