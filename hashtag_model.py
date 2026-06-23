"""
Hashtag Detection & Relevance Model
Uses TF-IDF + Ridge Regression to score hashtag relevance and suggest tags.
"""

import pandas as pd
import numpy as np
import pickle
import os
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler


# ── helpers ──────────────────────────────────────────────────────────────────

def extract_hashtags(text: str) -> list[str]:
    """Pull #tags from raw text."""
    return re.findall(r"#\w+", text.lower())


def hashtag_relevance_score(text: str, hashtags: str) -> float:
    """
    Simple overlap-based relevance score (0-1) used as regression target.
    Compares content words to hashtag words.
    """
    content_words = set(re.sub(r"[^a-z\s]", "", text.lower()).split())
    tag_words = set(re.sub(r"#", "", hashtags.lower()).split())
    if not tag_words:
        return 0.0
    overlap = len(content_words & tag_words) / len(tag_words)
    return min(1.0, overlap * 2)          # amplify and cap


# ── data ─────────────────────────────────────────────────────────────────────

def load_data(data_path="data.csv"):
    df = pd.read_csv(data_path).dropna(subset=["text", "hashtags"])
    df["relevance_score"] = df.apply(
        lambda r: hashtag_relevance_score(r["text"], r["hashtags"]), axis=1
    )
    return df


# ── model ────────────────────────────────────────────────────────────────────

def build_hashtag_pipeline():
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=3000,
        stop_words="english",
    )
    regressor = Ridge(alpha=1.0)
    return vectorizer, regressor


def train_hashtag_model(data_path="data.csv", model_path="hashtag_model.pkl"):
    df = load_data(data_path)

    # Build all unique hashtags vocabulary from dataset
    all_tags = []
    for h in df["hashtags"]:
        all_tags.extend(extract_hashtags(h))
    tag_counts = Counter(all_tags)

    X_text = df["text"]
    y = df["relevance_score"]

    vectorizer, regressor = build_hashtag_pipeline()
    X = vectorizer.fit_transform(X_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    regressor.fit(X_train, y_train)

    y_pred = regressor.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)
    print(f"[Hashtag] MSE={mse:.4f}  R²={r2:.4f}")

    bundle = {
        "vectorizer": vectorizer,
        "regressor": regressor,
        "tag_counts": tag_counts,
        "all_tags": sorted(set(all_tags)),
    }
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[Hashtag] Model saved → {model_path}")
    return bundle


def load_hashtag_model(model_path="hashtag_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train first.")
    with open(model_path, "rb") as f:
        return pickle.load(f)


# ── inference ─────────────────────────────────────────────────────────────────

def predict_hashtags(text: str, bundle=None, model_path="hashtag_model.pkl", top_k=5) -> dict:
    """
    Returns:
        {
          "suggested_hashtags": [str, ...],
          "relevance_score": float,
          "existing_tags": [str, ...],
          "tag_scores": {tag: score}
        }
    """
    if bundle is None:
        bundle = load_hashtag_model(model_path)

    vectorizer = bundle["vectorizer"]
    regressor  = bundle["regressor"]
    all_tags   = bundle["all_tags"]
    tag_counts = bundle["tag_counts"]

    X = vectorizer.transform([text])
    relevance = float(np.clip(regressor.predict(X)[0], 0, 1))

    # Score each known tag by keyword overlap with post text
    text_lower = text.lower()
    text_words = set(re.sub(r"[^a-z\s]", "", text_lower).split())
    tag_scores = {}
    for tag in all_tags:
        word = tag.lstrip("#")
        score = 0.0
        if word in text_lower:
            score += 0.6
        score += 0.3 * (len(set(word.split("_")) & text_words) > 0)
        score += 0.1 * (tag_counts.get(tag, 0) / max(tag_counts.values()))
        tag_scores[tag] = round(score, 4)

    suggested = sorted(tag_scores, key=tag_scores.get, reverse=True)[:top_k]

    # Also surface any #tags already in the text
    existing = extract_hashtags(text)

    return {
        "suggested_hashtags": suggested,
        "relevance_score": round(relevance, 4),
        "existing_tags": existing,
        "tag_scores": {t: tag_scores[t] for t in suggested},
    }


if __name__ == "__main__":
    bundle = train_hashtag_model()
    result = predict_hashtags(
        "Community volunteers helped clean up the local beach and removed tons of plastic waste"
    )
    print("Prediction:", result)
