import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from text_utils import preprocess_text

with open("data/intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

processed_patterns = [preprocess_text(p) for p in patterns]

# Evaluasi akurasi
X_train_text, X_test_text, y_train, y_test = train_test_split(
    processed_patterns, tags, test_size=0.2, random_state=42, stratify=tags
)

eval_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X_train = eval_vectorizer.fit_transform(X_train_text)
X_test = eval_vectorizer.transform(X_test_text)

eval_model = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
eval_model.fit(X_train, y_train)
y_pred = eval_model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Training final pada seluruh dataset untuk dipakai Flask
final_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X_full = final_vectorizer.fit_transform(processed_patterns)

final_model = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
final_model.fit(X_full, tags)

os.makedirs("model", exist_ok=True)
joblib.dump(final_model, "model/chatbot_model.pkl")
joblib.dump(final_vectorizer, "model/tfidf_vectorizer.pkl")
joblib.dump(sorted(set(tags)), "model/intent_tags.pkl")
print("Model berhasil disimpan!")