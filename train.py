import json
import os
import datetime
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Preprocessing (termasuk typo/singkatan) dari text_utils.py, sama dengan main.py
from text_utils import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")


# TF-IDF kata + n-gram karakter, didefinisikan sekali
def buat_tfidf():
    return FeatureUnion([
        ("kata", TfidfVectorizer(ngram_range=(1, 2))),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)))
    ])


# 3. MEMBACA DATASET intents.json
with open(os.path.join(BASE_DIR, "data", "intents.json"), "r", encoding="utf-8") as file:
    data = json.load(file)

# 4. MENGAMBIL PATTERNS DAN TAGS
patterns = []
tags = []

for intent in data["intents"]:

    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])


print("======================================")
print("      TRAINING CHATBOT AKADEMIK")
print("======================================")

print("Jumlah pertanyaan :", len(patterns))
print("Jumlah intent     :", len(set(tags)))

# 5. PREPROCESSING SEMUA PERTANYAAN
processed_patterns = []

for pattern in patterns:
    processed = preprocess_text(pattern)
    processed_patterns.append(processed)

# VALIDASI SILANG
pipeline = Pipeline([
    ("tfidf", buat_tfidf()),
    ("clf", LogisticRegression(max_iter=1000, C=10))
])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(
    pipeline,
    processed_patterns,
    tags,
    cv=skf,
    scoring="accuracy"
)

print("\nAkurasi tiap fold:", scores)
print(f"Rata-rata validasi: {scores.mean():.2%} (±{scores.std():.2%})")

print("\nContoh preprocessing:")

for i in range(min(5, len(patterns))):
    print(f"Asli : {patterns[i]}")
    print(f"Hasil: {processed_patterns[i]}")
    print()

# 6. MEMBAGI DATA TRAINING DAN TESTING
X_train_text, X_test_text, y_train, y_test = train_test_split(
    processed_patterns,
    tags,
    test_size=0.2,
    random_state=42,
    stratify=tags
)

# 7. TF-IDF (dipelajari dari data training saja, supaya data uji tidak bocor)
vectorizer = buat_tfidf()
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

print("Ukuran data TF-IDF:", X_train.shape)
print("\nPembagian data:")
print("Data training:", X_train.shape[0])
print("Data testing :", X_test.shape[0])

# 8. MEMBUAT MODEL MACHINE LEARNING
model = LogisticRegression(
    max_iter=1000,
    C=10
)

# 9. MELATIH MODEL
print("\nTraining model...")

model.fit(X_train, y_train)

print("Training selesai.")

# 10. PREDIKSI DATA TESTING
y_pred = model.predict(X_test)

# 11. EVALUASI MODEL
accuracy = accuracy_score(y_test, y_pred)

print("\n======================================")
print("           HASIL EVALUASI")
print("======================================")

print(f"Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# 12. CONFUSION MATRIX
print("Confusion Matrix:")

cm = confusion_matrix(y_test, y_pred)

print(cm)

# 13. MEMBUAT FOLDER MODEL
os.makedirs(MODEL_DIR, exist_ok=True)

# BARU: SIMPAN HASIL EVALUASI KE model/evaluasi.json (dibaca chatbot di main.py)
laporan = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

evaluasi = {
    "tanggal_latih": datetime.datetime.now().strftime("%d-%m-%Y %H:%M"),
    "jumlah_data": len(patterns),
    "jumlah_intent": len(set(tags)),
    "data_latih": int(X_train.shape[0]),
    "data_uji": int(X_test.shape[0]),
    "akurasi_pengujian": round(float(accuracy) * 100, 2),
    "validasi_per_fold": [round(float(s) * 100, 2) for s in scores],
    "validasi_rata2": round(float(scores.mean()) * 100, 2),
    "validasi_std": round(float(scores.std()) * 100, 2),
    "macro_f1": round(float(laporan["macro avg"]["f1-score"]), 2),
    "per_intent": {
        tag: {
            "precision": round(float(laporan[tag]["precision"]), 2),
            "recall": round(float(laporan[tag]["recall"]), 2),
            "f1": round(float(laporan[tag]["f1-score"]), 2),
            "support": int(laporan[tag]["support"]),
        }
        for tag in sorted(set(tags))
    },
}

with open(os.path.join(MODEL_DIR, "evaluasi.json"), "w", encoding="utf-8") as f:
    json.dump(evaluasi, f, ensure_ascii=False, indent=2)

# 14. LATIH MODEL FINAL DENGAN 100% DATA, LALU SIMPAN
vectorizer = buat_tfidf()
X_full = vectorizer.fit_transform(processed_patterns)

model = LogisticRegression(max_iter=1000, C=10)
model.fit(X_full, tags)

joblib.dump(model, os.path.join(MODEL_DIR, "chatbot_model.pkl"))

# Menyimpan TF-IDF vectorizer
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

# 15. MENYIMPAN DATA INTENT
joblib.dump(
    sorted(set(tags)),
    os.path.join(MODEL_DIR, "intent_tags.pkl")
)


print("\n======================================")
print("Model berhasil disimpan!")
print("======================================")

print("model/chatbot_model.pkl")
print("model/tfidf_vectorizer.pkl")
print("model/intent_tags.pkl")
print("model/evaluasi.json")

# UJI KALIMAT BARU
kalimat_uji = [
    "uas mulai tanggal berapa",
    "wisuda kapan daftarnya",
    "mau cuti semester gimana caranya",
    "ipk minimal buat wisuda berapa",
    "poin sispema saya kurang",
    "saya tidak bisa masuk kuliah karena sakit",
]

for k in kalimat_uji:
    vektor = vectorizer.transform([preprocess_text(k)])
    prediksi = model.predict(vektor)[0]
    proba = model.predict_proba(vektor).max()
    print(f"{k} -> {prediksi} ({proba:.2f})")
