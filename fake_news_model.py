"""
Fake News Detection Model
Uses TF-IDF + Logistic Regression classifier to detect fake vs real news.
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline


def load_data(data_path="data.csv"):
    df = pd.read_csv(data_path)
    return df[["text", "label"]].dropna()


def build_fake_news_pipeline():
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            stop_words="english",
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])
    return pipeline


def train_fake_news_model(data_path="data.csv", model_path="fake_news_model.pkl"):
    df = load_data(data_path)
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = build_fake_news_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[FakeNews] Accuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred))

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[FakeNews] Model saved → {model_path}")
    return model


def load_fake_news_model(model_path="fake_news_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train first.")
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_fake_news(text: str, model=None, model_path="fake_news_model.pkl") -> dict:
    """
    Returns:
        {
          "label": "fake" | "real",
          "confidence": float (0-1),
          "fake_prob": float,
          "real_prob": float
        }
    """
    if model is None:
        model = load_fake_news_model(model_path)

    proba = model.predict_proba([text])[0]
    classes = model.classes_.tolist()

    fake_prob = proba[classes.index("fake")] if "fake" in classes else 0.0
    real_prob = proba[classes.index("real")] if "real" in classes else 0.0
    label = "fake" if fake_prob > real_prob else "real"
    confidence = max(fake_prob, real_prob)

    return {
        "label": label,
        "confidence": round(float(confidence), 4),
        "fake_prob": round(float(fake_prob), 4),
        "real_prob": round(float(real_prob), 4),
    }


if __name__ == "__main__":
    train_fake_news_model()
    result = predict_fake_news("Scientists discover new miracle cure for all cancers overnight")
    print("Prediction:", result)
