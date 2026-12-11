# Klasifikasi Topik Pertanyaan Mahasiswa pada Chatbot Fakultas Sains dan Teknologi (FaST)

Proyek UAS Individu Mata Kuliah **Pemrosesan Bahasa Alami (MKP04)** — Program Studi Informatika, Fakultas Sains dan Teknologi, Universitas Hindu Negeri I Gusti Bagus Sugriwa Denpasar.

- **Nama:** I Wayan Edlyn Arsanta Putra
- **NIM:** 2313231018
- **Kelas:** IF23B
- **Dosen Pengampu:** I Made Anom Mahartha Dinata, S.Kom., M.Kom.

## Struktur Repositori

| Berkas / Folder | Fungsi dan Kegunaan |
| :--- | :--- |
| `data/dataset_pertanyaan_fast.csv` | Dataset pertanyaan mahasiswa FaST (bebas data pribadi sensitif). |
| `src/preprocessing.py` | Fungsi pembersihan teks, normalisasi singkatan kampus, dan anonimisasi PII. |
| `src/train_offline.py` | Pipeline *offline*: split data, ekstraksi fitur TF-IDF (fit hanya pada `train`), pelatihan model *baseline* & *pembanding*, evaluasi *macro-F1* & *confusion matrix*, dan penyimpanan artefak. |
| `src/app_online.py` | Pipeline *online*: memuat artefak model, validasi input (termasuk input kosong), inferensi topik, pencatatan log anonim, dan umpan balik pengguna. |
| `src/retrain_feedback.py` | Demonstrasi satu siklus perbaikan model dari log koreksi pengguna (`v1.0` -> `v1.1`). |
| `models/` | Artefak terlatih: `model.joblib`, `tfidf.joblib`, `label_map.json`, `config.json`. |
| `reports/` | Hasil evaluasi metrik (`hasil_evaluasi.csv`, `confusion_matrix.csv`, `prediksi_test_detail.csv`). |
| `logs/log_demo.csv` | Catatan log anonim, waktu respons (*latency*), dan umpan balik pengguna. |
| `requirements.txt` | Daftar dependensi pustaka Python. |

## Cara Instalasi dan Menjalankan (Tanpa Pelatihan Ulang)

1. **Clone repositori dan masuk ke direktori proyek:**
   ```bash
   git clone <URL_REPOSITORI_GITHUB_ANDA>
   cd <NAMA_FOLDER_REPO>
   ```

2. **Pasang dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan pipeline online (memuat artefak model tersimpan tanpa melatih ulang):**
   ```bash
   python src/app_online.py
   ```

4. *(Opsional)* **Melatih ulang pipeline offline dan siklus umpan balik:**
   ```bash
   python src/train_offline.py
   python src/retrain_feedback.py
   ```

## Contoh Input dan Output

- **Input Kosong:** `"   "`  
  **Output:** `INVALID_INPUT` — *"Input kosong. Silakan masukkan pertanyaan Anda."*
- **Input Normal:** `"Kapan jadwal pendaftaran seminar proposal dibuka?"`  
  **Output:** `SUCCESS` — *"Topik pertanyaan Anda masuk ke kategori: Skripsi, Tugas Akhir & Seminar"*

## Lisensi & Sumber
- Kode dan dataset simulasi disusun untuk keperluan akademik mata kuliah Pemrosesan Bahasa Alami (MKP04) UHN I Gusti Bagus Sugriwa Denpasar (Lisensi MIT).
