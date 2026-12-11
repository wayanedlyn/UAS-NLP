import re

SLANG_MAP = {
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "tdk": "tidak",
    "gk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "krn": "karena",
    "jd": "jadi",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "bisa": "bisa",
    "gimana": "bagaimana",
    "gmn": "bagaimana",
    "dmn": "dimana",
    "kpn": "kapan",
    "brp": "berapa",
    "sks": "sks",
    "krs": "krs",
    "ukt": "ukt",
    "ta": "tugas akhir",
    "sempro": "seminar proposal",
    "semhas": "seminar hasil",
    "dospem": "dosen pembimbing",
    "ktm": "kartu tanda mahasiswa",
    "tu": "tata usaha",
    "lab": "laboratorium",
}

def anonymize_pii(text: str) -> str:
    """Menyamarkan informasi pribadi sensitif (email, nomor telepon, NIM 10 digit)."""
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", "[EMAIL]", text)
    text = re.sub(r"\b(?:\+62|62|0)8[1-9][0-9]{7,11}\b", "[TELEPON]", text)
    text = re.sub(r"\b\d{9,12}\b", "[NIM]", text)
    return text

def clean_text(text: str) -> str:
    """Membersihkan dan menormalisasi teks pertanyaan mahasiswa FaST."""
    if not isinstance(text, str):
        return ""
    text = anonymize_pii(text)
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    normalized = [SLANG_MAP.get(tok, tok) for tok in tokens]
    return " ".join(normalized)
