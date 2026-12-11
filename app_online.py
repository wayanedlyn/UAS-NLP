
import os
import csv
import json
import time
from datetime import datetime

import joblib
import numpy as np

try:
    from .preprocessing import clean_text, anonymize_pii
except ImportError:
    from preprocessing import clean_text, anonymize_pii  # type: ignore[import-not-found]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_PATH = os.path.join(BASE_DIR, "logs", "log_demo.csv")


class ChatbotTopicClassifier:

    def __init__(self, model_dir=MODEL_DIR):

        model_path = os.path.join(model_dir, "model.joblib")
        vectorizer_path = os.path.join(model_dir, "tfidf.joblib")
        label_path = os.path.join(model_dir, "label_map.json")
        config_path = os.path.join(model_dir, "config.json")

        required_files = [
            model_path,
            vectorizer_path,
            label_path,
            config_path
        ]

        for file_path in required_files:
            if not os.path.isfile(file_path):
                raise FileNotFoundError(
                    f"File tidak ditemukan: {file_path}"
                )

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

        with open(label_path, "r", encoding="utf-8") as f:
            self.label_map = json.load(f)

        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.threshold = float(
            self.config.get("confidence_threshold", 0.35)
        )

        self.version = self.config.get(
            "model_version", "v1.0"
        )

    def validate_input(self, raw_text: str):

        if raw_text is None or not isinstance(raw_text, str):
            return False, "Input tidak valid (harus berupa teks)."

        stripped = raw_text.strip()

        if not stripped:
            return False, "Input kosong. Silakan masukkan pertanyaan Anda."

        cleaned = clean_text(stripped)

        if not isinstance(cleaned, str) or len(cleaned.strip()) < 3:
            return False, "Pertanyaan terlalu pendek atau hanya berisi simbol."

        return True, cleaned

    def predict(self, raw_text: str):

        start_time = time.perf_counter()

        is_valid, result = self.validate_input(raw_text)

        if not is_valid:
            latency_ms = round(
                (time.perf_counter() - start_time) * 1000, 3
            )

            return {
                "status": "INVALID_INPUT",
                "message": result,
                "predicted_id": None,
                "predicted_topic": None,
                "confidence": 0.0,
                "latency_ms": latency_ms,
                "model_version": self.version
            }

        try:
            # Transformasi teks menggunakan TF-IDF
            X_input = self.vectorizer.transform([result])

            # Prediksi probabilitas
            probs = self.model.predict_proba(X_input)[0]

            if len(probs) == 0 or not np.all(np.isfinite(probs)):
                raise ValueError("Probabilitas prediksi tidak valid.")

            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])

            # Mengambil label kelas model
            predicted_class = self.model.classes_[pred_idx]
            predicted_id = int(predicted_class)

            topic_name = self.label_map.get(
                str(predicted_id),
                "Kategori tidak diketahui"
            )

            # Menghitung waktu pemrosesan
            latency_ms = round(
                (time.perf_counter() - start_time) * 1000, 3
            )

            if confidence < self.threshold:

                status = "LOW_CONFIDENCE"

                message = (
                    f"Topik terdeteksi: {topic_name} "
                    f"(keyakinan rendah: {confidence:.2%}). "
                    "Mohon perjelas pertanyaan Anda."
                )

            else:

                status = "SUCCESS"

                message = (
                    f"Topik pertanyaan Anda masuk ke kategori: "
                    f"{topic_name} ({confidence:.2%})."
                )

            return {
                "status": status,
                "message": message,
                "predicted_id": predicted_id,
                "predicted_topic": topic_name,
                "confidence": round(confidence, 4),
                "latency_ms": latency_ms,
                "model_version": self.version
            }

        except Exception as e:

            latency_ms = round(
                (time.perf_counter() - start_time) * 1000, 3
            )

            return {
                "status": "PREDICTION_ERROR",
                "message": f"Terjadi kesalahan prediksi: {str(e)}",
                "predicted_id": None,
                "predicted_topic": None,
                "confidence": 0.0,
                "latency_ms": latency_ms,
                "model_version": self.version
            }

    def log_interaction(
        self,
        raw_text: str,
        prediction_result: dict,
        user_feedback: str = "",
        corrected_label: str = ""
    ):

        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

        file_exists = (
            os.path.exists(LOG_PATH)
            and os.path.getsize(LOG_PATH) > 0
        )

        anon_query = (
            anonymize_pii(raw_text.strip())
            if isinstance(raw_text, str)
            else ""
        )

        with open(
            LOG_PATH,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            if not file_exists:
                writer.writerow([
                    "timestamp",
                    "model_version",
                    "anonymized_query",
                    "status",
                    "predicted_id",
                    "predicted_topic",
                    "confidence",
                    "latency_ms",
                    "user_feedback",
                    "corrected_label"
                ])

            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                prediction_result.get("model_version"),
                anon_query,
                prediction_result.get("status"),
                prediction_result.get("predicted_id"),
                prediction_result.get("predicted_topic"),
                prediction_result.get("confidence"),
                prediction_result.get("latency_ms"),
                user_feedback,
                corrected_label
            ])


def run_demo():

    try:
        classifier = ChatbotTopicClassifier()

    except Exception as e:
        print(f"Gagal memuat model: {e}")
        return

    print(
        f"=== DEMO PIPELINE ONLINE CHATBOT FaST "
        f"(Model {classifier.version}) ===\n"
    )

    # 1. Pengujian input kosong
    empty_input = "   "

    res_empty = classifier.predict(empty_input)

    classifier.log_interaction(
        empty_input,
        res_empty,
        user_feedback="Validasi input kosong"
    )

    print(
        f"[Uji Input Kosong] "
        f"{res_empty['status']} | "
        f"{res_empty['message']} | "
        f"{res_empty['latency_ms']} ms"
    )

    # 2. Pengujian pertanyaan
    sample_queries = [
        (
            "Kapan jadwal pendaftaran seminar proposal dibuka?",
            "Sesuai",
            ""
        ),
        (
            "Bagaimana cara reset password SIAKAD yang lupa?",
            "Sesuai",
            ""
        ),
        (
            "Saya mau bayar UKT sekaligus minta surat izin penelitian dan reset Edlink",
            "Kurang tepat (multi-topik)",
            "2"
        )
    ]

    for idx, (query, feedback, corrected_label) in enumerate(
        sample_queries, start=1
    ):

        result = classifier.predict(query)

        classifier.log_interaction(
            query,
            result,
            user_feedback=feedback,
            corrected_label=corrected_label
        )

        print(f"\n[Uji Input #{idx}] {query}")

        print(f"Status     : {result['status']}")
        print(f"Topik      : {result['predicted_topic']}")
        print(f"Confidence : {result['confidence']}")
        print(f"Latency    : {result['latency_ms']} ms")

        print(f"Hasil      : {result['message']}")

    print("\nPengujian selesai.")
    print(f"Log tersimpan di: {LOG_PATH}")


if __name__ == "__main__":
    run_demo()
