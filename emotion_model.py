"""
Emotion Detection Model
Uses TF-IDF + Multinomial Naive Bayes to classify emotions in social text.
Emotions: joy, anger, fear, disgust, neutral
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


EMOTIONS = ["joy", "anger", "fear", "disgust", "neutral"]

EMOTION_COLORS = {
    "joy":     "#F59E0B",
    "anger":   "#EF4444",
    "fear":    "#8B5CF6",
    "disgust": "#10B981",
    "neutral": "#6B7280",
}

EMOTION_EMOJI = {
    "joy":     "😊",
    "anger":   "😡",
    "fear":    "😨",
    "disgust": "🤢",
    "neutral": "😐",
}


def load_data(data_path="data.csv"):
    df = pd.read_csv(data_path).dropna(subset=["text", "emotion"])
    df["emotion"] = df["emotion"].str.lower().str.strip()
    df = df[df["emotion"].isin(EMOTIONS)]
    return df


def build_emotion_pipeline():
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=4000,
            stop_words="english",
            sublinear_tf=True,
            min_df=1,
        )),
        ("clf", MultinomialNB(alpha=0.5))
    ])
    return pipeline


def train_emotion_model(data_path="data.csv", model_path="emotion_model.pkl"):
    df = load_data(data_path)
    X = df["text"]
    y = df["emotion"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = build_emotion_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[Emotion] Accuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred))

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Emotion] Model saved → {model_path}")
    return model


def load_emotion_model(model_path="emotion_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train first.")
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_emotion(text: str, model=None, model_path="emotion_model.pkl") -> dict:
    """
    Returns:
        {
          "emotion": str,
          "confidence": float,
          "emoji": str,
          "color": str,
          "all_scores": {emotion: probability}
        }
    """
    if model is None:
        model = load_emotion_model(model_path)

    proba = model.predict_proba([text])[0]
    classes = model.classes_.tolist()

    all_scores = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}

    # Fill in any missing emotions with 0
    for e in EMOTIONS:
        if e not in all_scores:
            all_scores[e] = 0.0

    top_emotion = max(all_scores, key=all_scores.get)
    confidence  = all_scores[top_emotion]

    return {
        "emotion":    top_emotion,
        "confidence": round(confidence, 4),
        "emoji":      EMOTION_EMOJI.get(top_emotion, "❓"),
        "color":      EMOTION_COLORS.get(top_emotion, "#6B7280"),
        "all_scores": all_scores,
    }


if __name__ == "__main__":
    train_emotion_model()
    result = predict_emotion("I am so happy the community raised money for the shelter!")
    print("Prediction:", result)
