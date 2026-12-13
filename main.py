from flask import Flask, request, jsonify, render_template
import json
import re
import random
import joblib

from rapidfuzz import process, fuzz
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)

app = Flask(__name__)

# ==========================================
# 1. LOAD MODEL
# ==========================================

model = joblib.load("model/chatbot_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")


# ==========================================
# 2. LOAD DATA INTENT
# ==========================================

with open("data/intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# ==========================================
# 3. SASTRAWI
# ==========================================

factory = StemmerFactory()
stemmer = factory.create_stemmer()

stop_factory = StopWordRemoverFactory()
stopword = stop_factory.create_stop_word_remover()


# ==========================================
# 4. RULE-BASED
# ==========================================

KEYWORD_RULES = {
    "jadwal_kuliah": [
        "jadwal kuliah",
        "jadwal perkuliahan",
        "semester baru"
    ],

    "jadwal_uts": [
        "jadwal uts",
        "ujian tengah semester"
    ],

    "jadwal_uas": [
        "jadwal uas",
        "ujian akhir semester"
    ],

    "syarat_wisuda": [
        "syarat wisuda",
        "persyaratan wisuda",
        "syarat ikut wisuda",
        "revisi skripsi sebelum wisuda"
    ],

    "daftar_wisuda": [
        "daftar wisuda",
        "pendaftaran wisuda",
        "registrasi wisuda",
        "website wisuda",
        "link wisuda"
    ],

    "cuti_kuliah": [
        "cuti kuliah",
        "cuti semester",
        "berhenti kuliah sementara"
    ],

    "izin_kuliah": [
        "izin kuliah",
        "ijin kuliah",
        "izin tidak masuk",
        "tidak bisa hadir kuliah",
        "tidak bisa masuk kuliah",
        "berhalangan hadir kuliah"
    ],

    "poin_sispema": [
        "sispema",
        "poin sispema",
        "sertifikat sispema"
    ]
}

# ==========================================
# 5. MEMBUAT KAMUS KOREKSI TYPO
# ==========================================

vocabulary = set()

# Mengambil kata dari pola pertanyaan dataset
for intent in data["intents"]:
    for pattern in intent.get("patterns", []):
        words = re.findall(
            r"[a-zA-Z]+",
            pattern.lower()
        )
        vocabulary.update(words)

# Mengambil kata dari aturan keyword
for keywords in KEYWORD_RULES.values():
    for phrase in keywords:
        words = re.findall(
            r"[a-zA-Z]+",
            phrase.lower()
        )
        vocabulary.update(words)

# Kata penting yang perlu dikenali
vocabulary.update([
    "kuliah",
    "jadwal",
    "wisuda",
    "syarat",
    "pendaftaran",
    "cuti",
    "izin",
    "ujian",
    "tengah",
    "semester",
    "sispema"
])


# ==========================================
# 6. KOREKSI TYPO
# ==========================================

def correct_typo(text):
    words = text.lower().split()
    corrected_words = []

    for word in words:

        # Kata pendek tidak dikoreksi otomatis
        if len(word) < 4:
            corrected_words.append(word)
            continue

        # Kata yang sudah ada di kamus tidak diubah
        if word in vocabulary:
            corrected_words.append(word)
            continue

        # Mencari kata paling mirip
        result = process.extractOne(
            word,
            vocabulary,
            scorer=fuzz.ratio,
            score_cutoff=88
        )

        if result:
            corrected_words.append(result[0])
        else:
            corrected_words.append(word)

    return " ".join(corrected_words)


# ==========================================
# 7. PREPROCESSING
# Harus konsisten dengan train.py
# ==========================================

def preprocess_text(text):
    text = text.lower()

    # Koreksi typo sederhana
    typo_corrections = {
    # Jadwal kuliah
    "jadwla": "jadwal",
    "jadal": "jadwal",
    "tangal": "tanggal",
    "tnggal": "tanggal",
    "semseter": "semester",
    "semster": "semester",
    "perkuliahn": "perkuliahan",
    "perkuliahaan": "perkuliahan",
    "kuliha": "kuliah",
    "kuliahh": "kuliah",

    # UTS dan UAS
    "tenggah": "tengah",
    "tngah": "tengah",
    "ujiaan": "ujian",
    "ujin": "ujian",
    "akhr": "akhir",
    "akir": "akhir",
    "akhri": "akhir",
    "uass": "uas",
    "uats": "uas",

    # Wisuda dan pendaftaran
    "wisdua": "wisuda",
    "wsiuda": "wisuda",
    "wisudaa": "wisuda",
    "wisud": "wisuda",
    "pendaftran": "pendaftaran",
    "pendaftarn": "pendaftaran",
    "pendafataran": "pendaftaran",
    "pendaptaran": "pendaftaran",
    "mendafatar": "mendaftar",
    "registarsi": "registrasi",
    "regitrasi": "registrasi",
    "regestrasi": "registrasi",
    "registras": "registrasi",
    "webiste": "website",
    "websit": "website",
    "weebsite": "website",

    # Syarat wisuda
    "persayratan": "persyaratan",
    "persyaratn": "persyaratan",
    "persyratan": "persyaratan",
    "persaratan": "persyaratan",
    "syart": "syarat",
    "syrat": "syarat",
    "syaarat": "syarat",
    "skirpsi": "skripsi",
    "skrips": "skripsi",
    "skripsii": "skripsi",
    "revsisi": "revisi",
    "revis": "revisi",

    # Cuti kuliah
    "cutii": "cuti",
    "sementra": "sementara",
    "semntara": "sementara",
    "pengajuaan": "pengajuan",
    "prosedurr": "prosedur",
    "gimna": "gimana",
    "bagaimna": "bagaimana",

    # Skripsi dan tugas akhir
    "skirpsi": "skripsi",
    "skirpsi": "skripsi",
    "skripsii": "skripsi",
    "revsisi": "revisi",
    "revis": "revisi",
    "tugass": "tugas",
    "akhirr": "akhir",

    # Izin dan cuti
    "ijinn": "izin",
    "ijin": "izin",
    "izinn": "izin",
    "cutii": "cuti",
    "perijinan": "perizinan",
    "gak": "tidak",
    "ga": "tidak",
    "ngga": "tidak",
    "engga": "tidak",
    "enggak": "tidak",
    "berhalngan": "berhalangan",
    "hdir": "hadir",
    "ngga": "tidak",
    "engga": "tidak",
    "enggak": "tidak",
    "gak": "tidak",
    "gk": "tidak",

    # Sispema
    "sispemaa": "sispema",
    "sispeema": "sispema",
    "sispemma": "sispema",
    "sispemaah": "sispema",
    "poin": "poin",
    "point": "poin",
    "poiin": "poin",

    # Kata umum
    "bagaimna": "bagaimana",
    "bagaimna": "bagaimana",
    "gimna": "gimana",
    "gimana": "gimana",
    "dimna": "dimana",
    "dmana": "dimana",
    "apaka": "apakah",
    "apkh": "apakah",
    "mahasisa": "mahasiswa",
    "mahasisw": "mahasiswa",
    "mahaiswa": "mahasiswa",
    "akademik": "akademik",
    "adminitrasi": "administrasi",
    "administrsi": "administrasi",
    "dokumn": "dokumen",
    "dokumen": "dokumen",
    "webiste": "website",
    "websit": "website",
    "weebsite": "website",
    "onlien": "online",
    "onine": "online"
}

    words = text.split()
    words = [typo_corrections.get(word, word) for word in words]
    text = " ".join(words)

    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = stopword.remove(text)
    text = stemmer.stem(text)

    return text


# ==========================================
# 8. DETEKSI KEYWORD
# ==========================================

def detect_keyword_intent(text):
    text = text.lower()

    for intent, keywords in KEYWORD_RULES.items():
        for keyword in keywords:

            # Pencocokan frasa secara utuh
            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, text):
                return intent

    return None


# ==========================================
# 9. MENCARI RESPONSE
# ==========================================

def get_response(intent_tag):
    for intent in data["intents"]:
        if intent["tag"] == intent_tag:
            return random.choice(intent["responses"])

    return "Maaf, saya belum memahami pertanyaan tersebut."


# ==========================================
# 10. LOGIKA CHATBOT
# ==========================================

def chatbot(user_input):

    # Koreksi kemungkinan typo
    corrected_input = correct_typo(user_input)

    # Periksa aturan berdasarkan teks yang dikoreksi
    keyword_intent = detect_keyword_intent(corrected_input)

    if keyword_intent:
        return {
            "intent": keyword_intent,
            "response": get_response(keyword_intent),
            "confidence": 1.0,
            "corrected_text": corrected_input
        }

    # Preprocessing
    processed_input = preprocess_text(corrected_input)

    if not processed_input:
        return {
            "intent": "tidak_dikenali",
            "response": "Silakan masukkan pertanyaan yang ingin kamu tanyakan.",
            "confidence": 0.0,
            "corrected_text": corrected_input
        }

    # TF-IDF
    input_vector = vectorizer.transform([processed_input])

    # Prediksi intent
    predicted_intent = model.predict(input_vector)[0]

    probabilities = model.predict_proba(input_vector)[0]
    confidence = float(max(probabilities))

    threshold = 0.50

    # Jika prediksi kurang meyakinkan
    if confidence < threshold:
        return {
            "intent": "tidak_dikenali",
            "response": "Maaf, saya belum memahami pertanyaan tersebut.",
            "confidence": confidence,
            "corrected_text": corrected_input
        }

    # Ambil respons
    return {
        "intent": predicted_intent,
        "response": get_response(predicted_intent),
        "confidence": confidence,
        "corrected_text": corrected_input
    }


# ==========================================
# 11. ROUTE FLASK
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():

    data_input = request.get_json(silent=True) or {}
    user_message = data_input.get("message", "")

    if not isinstance(user_message, str) or not user_message.strip():
        return jsonify({
            "response": "Silakan masukkan pertanyaan."
        }), 400

    result = chatbot(user_message)

    return jsonify(result)


# ==========================================
# 12. MENJALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)