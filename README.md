<<<<<<< HEAD
# 🔍 Social Media Intelligence Platform

A Streamlit-based web application that analyzes social media posts in real time using three ML models — **Fake News Detection**, **Emotion Recognition**, and **Hashtag Analysis**.

---

## 📁 Project Structure

```
social-media-intelligence/
│
├── app.py                  # Main Streamlit dashboard
├── fake_news_model.py      # Fake news detection model (TF-IDF + Logistic Regression)
├── emotion_model.py        # Emotion classification model (TF-IDF + Naive Bayes)
├── hashtag_model.py        # Hashtag relevance model (TF-IDF + Ridge Regression)
├── data.csv                # Training dataset (50 labeled posts)
├── requirements.txt        # Python dependencies
│
├── fake_news_model.pkl     # ← auto-generated on first run
├── hashtag_model.pkl       # ← auto-generated on first run
└── emotion_model.pkl       # ← auto-generated on first run
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.9 or higher
- pip

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` includes:

| Package | Purpose |
|---|---|
| `streamlit` | Web dashboard UI |
| `scikit-learn` | ML models and pipelines |
| `pandas` | Data loading and preprocessing |
| `numpy` | Numerical computations |
| `plotly` | Interactive charts and gauges |

### 3. Run the App

```bash
streamlit run app.py
```

The app **auto-trains all three models on first launch** if `.pkl` files are not already present. Trained models are cached and reused on subsequent runs.

---

## 🧠 ML Models

### 1. 🗞️ Fake News Detection (`fake_news_model.py`)

Detects whether a post/headline is **real** or **fake**.

| Detail | Value |
|---|---|
| Algorithm | Logistic Regression |
| Feature Extraction | TF-IDF (unigrams + bigrams, max 5000 features) |
| Target Labels | `fake`, `real` |
| Train/Test Split | 75% / 25% |
| Class Handling | `class_weight="balanced"` |

**Output:**
```python
{
  "label": "fake",           # or "real"
  "confidence": 0.87,        # probability of the predicted label
  "fake_prob": 0.87,
  "real_prob": 0.13
}
```

---

### 2. 🎭 Emotion Detection (`emotion_model.py`)

Classifies the **emotional tone** of a post into one of five emotions.

| Detail | Value |
|---|---|
| Algorithm | Multinomial Naive Bayes |
| Feature Extraction | TF-IDF (unigrams + bigrams, max 4000 features, sublinear TF) |
| Supported Emotions | `joy`, `anger`, `fear`, `disgust`, `neutral` |
| Train/Test Split | 75% / 25% |

**Emotion Reference:**

| Emotion | Emoji | Color |
|---|---|---|
| Joy | 😊 | `#F59E0B` (Amber) |
| Anger | 😡 | `#EF4444` (Red) |
| Fear | 😨 | `#8B5CF6` (Purple) |
| Disgust | 🤢 | `#10B981` (Green) |
| Neutral | 😐 | `#6B7280` (Gray) |

**Output:**
```python
{
  "emotion": "joy",
  "confidence": 0.72,
  "emoji": "😊",
  "color": "#F59E0B",
  "all_scores": {
    "joy": 0.72, "anger": 0.05,
    "fear": 0.10, "disgust": 0.03, "neutral": 0.10
  }
}
```

---

### 3. 🏷️ Hashtag Analysis (`hashtag_model.py`)

Scores **hashtag relevance** and suggests the most appropriate hashtags for a post.

| Detail | Value |
|---|---|
| Algorithm | Ridge Regression |
| Feature Extraction | TF-IDF (unigrams + bigrams, max 3000 features) |
| Scoring Logic | Keyword overlap between post text and hashtag words |
| Train/Test Split | 75% / 25% |

The relevance score is computed using word overlap between post content and hashtag words, amplified and capped at 1.0.

**Output:**
```python
{
  "suggested_hashtags": ["#community", "#volunteer", "#beach"],
  "relevance_score": 0.65,
  "existing_tags": ["#cleanup"],       # hashtags already in the post
  "tag_scores": {
    "#community": 0.85,
    "#volunteer": 0.70,
    "#beach": 0.60
  }
}
```

---

## 📊 Dataset (`data.csv`)

The training data contains **50 hand-labeled social media posts** with four columns:

| Column | Description | Example |
|---|---|---|
| `text` | The post content | `"Local school wins national science fair"` |
| `label` | Fake or real | `real` / `fake` |
| `emotion` | Emotional tone | `joy`, `anger`, `fear`, `disgust`, `neutral` |
| `hashtags` | Associated hashtags | `#education #science #students` |

**Dataset Distribution (approximate):**
- ~50% real posts, ~50% fake posts
- Emotions: joy (most common), anger, fear, disgust, neutral
- All posts cover topics like health, politics, community, environment, science

> ⚠️ **Note:** The dataset is intentionally small (50 rows) for demonstration. For production use, replace `data.csv` with a larger, more diverse dataset.

---

## 🖥️ Dashboard Features (`app.py`)

### Sidebar Controls
- **Hashtag Suggestions slider** — Choose how many hashtags to suggest (3–10)
- **Show raw model scores** — Toggle to display raw JSON output from all three models
- **Sample Posts** — Preloaded example posts to quickly test the platform:

| Sample | Expected Result |
|---|---|
| 😊 Positive Real | Joy emotion, Real label |
| 😡 Fake Outrage | Anger emotion, Fake label |
| 😨 Fear-Fake | Fear emotion, Fake label |
| 😐 Neutral Real | Neutral emotion, Real label |
| 🤢 Disgusting-Fake | Disgust emotion, Fake label |

### Analysis Output (after clicking "Analyse Post")

**Row 1 — KPI Cards:**
- Credibility Verdict (✅ Real / 🚨 Fake) with confidence %
- Detected Emotion with emoji and confidence %
- Top 3 suggested hashtag pills with relevance score

**Row 2 — Charts:**
- **Fake News Gauge** — Plotly gauge chart (0–100%) + Real vs Fake bar chart
- **Emotion Breakdown** — Bar chart for all 5 emotions + Radar/polar chart
- **Hashtag Relevance** — Horizontal bar chart of top-k hashtag scores + full suggestion list

---

## ⚙️ Model Lifecycle

```
App Starts
    │
    ▼
.pkl files exist? ──NO──▶ train_*_model() called for each model
    │                             │
   YES                            ▼
    │                     Model trained on data.csv
    │                     Saved as .pkl
    ▼
load_*_model() — loaded into memory via @st.cache_resource
    │
    ▼
User submits post ──▶ predict_*() called ──▶ Results displayed
```

---

## 🔧 Retraining Models

To force retrain, delete the `.pkl` files and restart the app:

```bash
rm fake_news_model.pkl emotion_model.pkl hashtag_model.pkl
streamlit run app.py
```

Or train individual models directly:

```bash
python fake_news_model.py
python emotion_model.py
python hashtag_model.py
```

---

## 📌 Known Limitations

- **Small dataset (50 rows):** Accuracy may be low on diverse or complex inputs. Replace `data.csv` with a richer dataset for better results.
- **No persistence between sessions:** Results are not stored; each analysis is stateless.
- **Hashtag scoring is rule-based:** The keyword overlap scoring in hashtag suggestions is heuristic, not learned end-to-end.
- **Single-language support:** Models are trained on English text only.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| ML | scikit-learn (Naive Bayes, Logistic Regression, Ridge) |
| Feature Engineering | TF-IDF Vectorizer |
| Visualization | Plotly (gauge, bar, radar charts) |
| Data | pandas, numpy |
| Fonts | Google Fonts — Inter, Space Grotesk |

---

## 📄 License

This project is open-source and intended for educational/research purposes.
=======
# Social-Media-Intelligence-Project
>>>>>>> 20e611f027fc1dad221f7a4fa5b32ebb8d8326a1
