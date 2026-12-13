from flask import Flask, request, jsonify, render_template
import os
import json
import re
import random
import joblib

from text_utils import (
    build_vocabulary,
    clean_and_correct_text,
    preprocess_text
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load model & dataset dengan path absolut
model = joblib.load(os.path.join(BASE_DIR, "model", "chatbot_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl"))

with open(os.path.join(BASE_DIR, "data", "intents.json"), "r", encoding="utf-8") as file:
    data = json.load(file)

KEYWORD_RULES = {
    "jadwal_kuliah": ["jadwal kuliah", "jadwal perkuliahan", "mulai kuliah"],
    "jadwal_uts": ["jadwal uts", "ujian tengah semester"],
    "jadwal_uas": ["jadwal uas", "ujian akhir semester"],
    "syarat_wisuda": ["syarat wisuda", "persyaratan wisuda", "syarat ikut wisuda", "revisi skripsi sebelum wisuda"],
    "daftar_wisuda": ["daftar wisuda", "pendaftaran wisuda", "registrasi wisuda", "website wisuda", "link wisuda"],
    "cuti_kuliah": ["cuti kuliah", "cuti semester", "berhenti kuliah sementara"],
    "izin_kuliah": ["izin kuliah", "izin tidak masuk", "tidak bisa hadir kuliah", "tidak bisa masuk kuliah", "berhalangan hadir kuliah"],
    "poin_sispema": ["sispema", "poin sispema", "sertifikat sispema"]
}

vocabulary = build_vocabulary(data, KEYWORD_RULES)


def detect_keyword_intent(text):
    for intent, keywords in KEYWORD_RULES.items():
        for keyword in keywords:
            if re.search(r"\b" + re.escape(keyword) + r"\b", text):
                return intent
    return None


def get_response(intent_tag):
    for intent in data["intents"]:
        if intent["tag"] == intent_tag:
            return random.choice(intent["responses"])
    return "Maaf, saya belum memahami pertanyaan tersebut."


def chatbot(user_input):
    corrected_input = clean_and_correct_text(user_input, vocabulary=vocabulary)

    # Prioritas 1: Keyword eksak
    keyword_intent = detect_keyword_intent(corrected_input)
    if keyword_intent:
        return {
            "intent": keyword_intent,
            "response": get_response(keyword_intent),
            "confidence": 1.0,
            "corrected_text": corrected_input
        }

    # Prioritas 2: Prediksi Machine Learning
    processed_input = preprocess_text(corrected_input, vocabulary=vocabulary)
    if not processed_input:
        return {
            "intent": "tidak_dikenali",
            "response": "Silakan masukkan pertanyaan yang ingin kamu tanyakan.",
            "confidence": 0.0,
            "corrected_text": corrected_input
        }

    input_vector = vectorizer.transform([processed_input])
    predicted_intent = model.predict(input_vector)[0]
    probabilities = model.predict_proba(input_vector)[0]
    confidence = float(max(probabilities))

    if confidence < 0.45:
        return {
            "intent": "tidak_dikenali",
            "response": "Maaf, saya belum memahami pertanyaan tersebut.",
            "confidence": confidence,
            "corrected_text": corrected_input
        }

    return {
        "intent": predicted_intent,
        "response": get_response(predicted_intent),
        "confidence": confidence,
        "corrected_text": corrected_input
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data_input = request.get_json(silent=True) or {}
    user_message = data_input.get("message", "")

    if not isinstance(user_message, str) or not user_message.strip():
        return jsonify({"response": "Silakan masukkan pertanyaan."}), 400

    return jsonify(chatbot(user_message))


if __name__ == "__main__":
    app.run(debug=True)