from flask import Flask, request, jsonify, render_template
import os
import json
import re
import random
import joblib

# Koreksi typo/singkatan dan preprocessing dari text_utils.py (sama dengan train.py)
from text_utils import (
    build_vocabulary,
    clean_and_correct_text,
    preprocess_text
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# LOAD MODEL
model = joblib.load(os.path.join(BASE_DIR, "model", "chatbot_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl"))

KEYWORD_RULES = {
    "jadwal_kuliah": [
        "semester baru mulai kapan",
        "semester baru dimulai kapan",
        "semester baru tanggal berapa",
        "kapan semester baru dimulai"
    ],
    "jadwal_uts": [
        "uts", "ujian tengah semester"
    ],
    "jadwal_uas": [
        "uas", "ujian akhir semester"
    ],
    "syarat_wisuda": [
        "syarat wisuda",
        "persyaratan wisuda",
        "memenuhi syarat wisuda",
        "syarat ikut wisuda"
    ],
    "izin_kuliah": [
        "tidak bisa masuk kuliah",
        "tidak bisa hadir kuliah",
        "tidak bisa ikut kuliah",
        "tidak bisa ikut kelas",
        "tidak hadir kuliah",
        "berhalangan hadir kuliah"
    ],
    "cuti_kuliah": [
        "cuti kuliah",
        "cuti semester",
        "berhenti kuliah sementara",
        "berhenti sementara dari kuliah"
    ],
    "poin_sispema": [
        "sispema"
    ]
}

# LOAD INTENT
with open(os.path.join(BASE_DIR, "data", "intents.json"), "r", encoding="utf-8") as file:
    data = json.load(file)

# Kamus untuk koreksi typo
vocabulary = build_vocabulary(data, KEYWORD_RULES)


# Baca hasil evaluasi dari train.py
def load_evaluasi():
    try:
        with open(os.path.join(BASE_DIR, "model", "evaluasi.json"), "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def teks_evaluasi():
    e = load_evaluasi()
    if not e:
        return "File evaluasi belum ada. Jalankan train.py terlebih dahulu."

    return "\n".join([
        "HASIL EVALUASI MODEL",
        f"Akurasi pengujian (80:20): {e.get('akurasi_pengujian')}%",
        f"Validasi 5-fold: {e.get('validasi_rata2')}%",
    ])


def detect_keyword_intent(text):
    for intent, keywords in KEYWORD_RULES.items():
        for keyword in keywords:
            # harus kata utuh, supaya "puas" tidak terbaca "uas"
            if re.search(r"\b" + re.escape(keyword) + r"\b", text):
                return intent

    return None

# 5. FUNGSI MENCARI RESPONSE
def get_response(intent_tag):
    for intent in data["intents"]:
        if intent["tag"] == intent_tag:
            return random.choice(
                intent["responses"]
            )

    return "Maaf, saya belum memahami pertanyaan tersebut."

# 6. FUNGSI CHATBOT
def chatbot(user_input):
    # BARU: perintah khusus untuk menampilkan akurasi dan validasi
    if user_input.lower().strip() in ["evaluasi", "akurasi", "/evaluasi"]:
        return {
            "intent": "evaluasi",
            "response": teks_evaluasi(),
            "confidence": 1.0
        }

    # Betulkan typo dan singkatan dulu
    corrected_input = clean_and_correct_text(user_input, vocabulary=vocabulary)

    #cek keyword dulu
    keyword_intent = detect_keyword_intent(corrected_input)

    if keyword_intent:
        return {
            "intent": keyword_intent,
            "response": get_response(keyword_intent),
            "confidence": 1.0,
            "corrected_text": corrected_input
        }

    # Preprocessing pertanyaan
    processed_input = preprocess_text(corrected_input, vocabulary=vocabulary)

    # Mengubah pertanyaan menjadi TF-IDF
    input_vector = vectorizer.transform([processed_input])

    # Memprediksi intent
    predicted_intent = model.predict(input_vector)[0]
    confidence = float(max(model.predict_proba(input_vector)[0]))

    threshold = 0.50

    # confident terlalu rendah
    if confidence < threshold:
        return {
            "intent": "tidak_dikenali",
            "response": "Maaf, saya belum memahami pertanyaan tersebut.",
            "confidence": confidence,
            "corrected_text": corrected_input
        }

    # confident cukup tinggi
    return {
        "intent": predicted_intent,
        "response": get_response(predicted_intent),
        "confidence": confidence,
        "corrected_text": corrected_input
    }

@app.route("/")
def home():
    return render_template("index.html")

# endpoint untuk melihat evaluasi di browser (http://127.0.0.1:5000/evaluasi)
@app.route("/evaluasi")
def evaluasi():
    hasil = load_evaluasi()
    if not hasil:
        return jsonify({"error": "evaluasi.json belum ada, jalankan train.py dulu."}), 404
    return jsonify(hasil)


@app.route("/chat", methods=["POST"])
def chat():
    data_input = request.get_json()
    user_message = data_input.get("message", "")

    if not user_message:
        return jsonify({
            "response": "silahkan masukan pertanyaan."
        })

    result = chatbot(user_message)

    # sertakan akurasi dan validasi di setiap balasan
    evaluasi_model = load_evaluasi()
    result["akurasi"] = evaluasi_model.get("akurasi_pengujian")
    result["validasi"] = evaluasi_model.get("validasi_rata2")

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)
