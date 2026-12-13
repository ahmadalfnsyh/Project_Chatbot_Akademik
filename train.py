import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from text_utils import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "data", "intents.json"), "r", encoding="utf-8") as file:
    data = json.load(file)

patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

processed_patterns = [preprocess_text(p) for p in patterns]

# 1. Evaluasi akurasi pada split data testing
X_train_text, X_test_text, y_train, y_test = train_test_split(
    processed_patterns, tags, test_size=0.2, random_state=42, stratify=tags
)

eval_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X_train = eval_vectorizer.fit_transform(X_train_text)
X_test = eval_vectorizer.transform(X_test_text)

eval_model = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
eval_model.fit(X_train, y_train)
y_pred = eval_model.predict(X_test)

print("======================================")
print("           HASIL EVALUASI")
print("======================================")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 2. Training final pada 100% dataset untuk produksi Flask
final_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X_full = final_vectorizer.fit_transform(processed_patterns)

final_model = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
final_model.fit(X_full, tags)

model_dir = os.path.join(BASE_DIR, "model")
os.makedirs(model_dir, exist_ok=True)
joblib.dump(final_model, os.path.join(model_dir, "chatbot_model.pkl"))
joblib.dump(final_vectorizer, os.path.join(model_dir, "tfidf_vectorizer.pkl"))
joblib.dump(sorted(set(tags)), os.path.join(model_dir, "intent_tags.pkl"))

print("\nModel final berhasil disimpan di folder model/!")