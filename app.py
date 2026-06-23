"""
Social Media Intelligence Platform
app.py — Streamlit dashboard that trains models on startup (if needed)
         and provides real-time analysis of user-submitted posts.
"""

import os
import sys
import time
import pickle
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ── ensure project root is on path ───────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from fake_news_model  import train_fake_news_model,  load_fake_news_model,  predict_fake_news
from hashtag_model    import train_hashtag_model,    load_hashtag_model,    predict_hashtags
from emotion_model    import train_emotion_model,    load_emotion_model,    predict_emotion
from emotion_model    import EMOTION_COLORS, EMOTION_EMOJI

DATA_PATH   = str(ROOT / "data.csv")
FN_MODEL    = str(ROOT / "fake_news_model.pkl")
HT_MODEL    = str(ROOT / "hashtag_model.pkl")
EM_MODEL    = str(ROOT / "emotion_model.pkl")

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Social Media Intelligence Platform",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* dark gradient header */
  .hero-banner {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2.5rem 2rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    text-align: center;
  }
  .hero-banner h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: #fff;
    margin: 0 0 .4rem;
    letter-spacing: -0.5px;
  }
  .hero-banner p { color: #a5b4fc; font-size: 1rem; margin: 0; }

  /* metric cards */
  .metric-card {
    background: #1e1b4b;
    border: 1px solid #312e81;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    text-align: center;
  }
  .metric-card .label  { color: #818cf8; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; margin-bottom: .3rem; }
  .metric-card .value  { font-size: 2rem; font-weight: 700; color: #fff; font-family: 'Space Grotesk', sans-serif; }
  .metric-card .sub    { color: #6366f1; font-size: .82rem; margin-top: .25rem; }

  /* verdict chips */
  .verdict-fake { background:#fef2f2; color:#b91c1c; border:1.5px solid #fca5a5; border-radius:8px; padding:.5rem 1.2rem; font-weight:600; display:inline-block; }
  .verdict-real { background:#f0fdf4; color:#15803d; border:1.5px solid #86efac; border-radius:8px; padding:.5rem 1.2rem; font-weight:600; display:inline-block; }

  /* section headers */
  .section-title {
    font-family:'Space Grotesk',sans-serif;
    font-size:1.15rem; font-weight:600;
    color:#6366f1; margin-bottom:.8rem;
    border-left:3px solid #6366f1;
    padding-left:.7rem;
  }

  /* hashtag pills */
  .tag-pill {
    display:inline-block;
    background:#1e1b4b; color:#a5b4fc;
    border:1px solid #4338ca;
    border-radius:20px; padding:.25rem .75rem;
    font-size:.82rem; margin:.2rem;
  }

  /* Streamlit overrides */
  .stTextArea textarea { font-size:1rem !important; border-radius:10px !important; }
  .stButton > button {
    background: linear-gradient(135deg,#6366f1,#8b5cf6);
    color: #fff; border: none; border-radius: 10px;
    font-weight: 600; font-size: 1rem;
    padding: .6rem 2rem;
    width: 100%;
  }
  .stButton > button:hover { opacity:.9; }
  section[data-testid="stSidebar"] { background: #0f0c29 !important; }
  section[data-testid="stSidebar"] * { color: #c7d2fe !important; }
</style>
""", unsafe_allow_html=True)

# ── model loading (train once, cache forever) ─────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_models():
    if not os.path.exists(FN_MODEL):
        train_fake_news_model(DATA_PATH, FN_MODEL)
    if not os.path.exists(HT_MODEL):
        train_hashtag_model(DATA_PATH, HT_MODEL)
    if not os.path.exists(EM_MODEL):
        train_emotion_model(DATA_PATH, EM_MODEL)
    fn_model  = load_fake_news_model(FN_MODEL)
    ht_bundle = load_hashtag_model(HT_MODEL)
    em_model  = load_emotion_model(EM_MODEL)
    return fn_model, ht_bundle, em_model

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Platform Settings")
    top_k = st.slider("Hashtag Suggestions", min_value=3, max_value=10, value=5)
    show_scores = st.checkbox("Show raw model scores", value=False)
    st.markdown("---")
    st.markdown("### 📊 Sample Posts")
    samples = {
        "😊 Positive Real": "Volunteers cleaned up the beach today collecting tons of plastic waste! Great community effort.",
        "😡 Fake Outrage":  "Government secretly putting microchips in water supply confirmed by leaked documents!",
        "😨 Fear-Fake":     "Breaking: Aliens have landed in Times Square. Exclusive footage inside!",
        "😐 Neutral Real":  "City council approved the new public transportation budget for 2025.",
        "🤢 Disgusting-Fake": "Drinking bleach cures coronavirus doctors confirm in new study.",
    }
    selected_sample = st.selectbox("Load a sample", ["— pick one —"] + list(samples.keys()))
    st.markdown("---")
    st.markdown(
        "<small style='color:#4c1d95'>Models: Logistic Regression · Ridge Regression · Naive Bayes</small>",
        unsafe_allow_html=True,
    )

# ── hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <h1>🔍 Social Media Intelligence Platform</h1>
  <p>Fake News Detection &nbsp;·&nbsp; Hashtag Analysis &nbsp;·&nbsp; Emotion Recognition</p>
</div>
""", unsafe_allow_html=True)

# ── load models ───────────────────────────────────────────────────────────────
with st.spinner("Loading intelligence models…"):
    fn_model, ht_bundle, em_model = get_models()

# ── input area ────────────────────────────────────────────────────────────────
default_text = samples[selected_sample] if selected_sample != "— pick one —" else ""
user_text = st.text_area(
    "📝 Paste your social media post here",
    value=default_text,
    height=130,
    placeholder="Type or paste any post, headline, or tweet…",
)

col_btn, _ = st.columns([1, 3])
with col_btn:
    analyse = st.button("🚀 Analyse Post")

# ── analysis ──────────────────────────────────────────────────────────────────
if analyse:
    if not user_text.strip():
        st.warning("Please enter some text before analysing.")
        st.stop()

    with st.spinner("Running analysis…"):
        fn_result = predict_fake_news(user_text, model=fn_model)
        ht_result = predict_hashtags(user_text, bundle=ht_bundle, top_k=top_k)
        em_result = predict_emotion(user_text, model=em_model)
        time.sleep(0.3)   # let spinner render

    st.markdown("---")

    # ── Row 1: three KPI cards ──────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)

    verdict_class = "verdict-fake" if fn_result["label"] == "fake" else "verdict-real"
    verdict_icon  = "🚨" if fn_result["label"] == "fake" else "✅"
    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Credibility Verdict</div>
          <div class="value">{verdict_icon}</div>
          <div class="sub">
            <span class="{verdict_class}">{fn_result['label'].upper()}</span>
          </div>
          <div style="color:#6366f1;font-size:.8rem;margin-top:.5rem">
            {fn_result['confidence']*100:.1f}% confidence
          </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        em_icon  = em_result["emoji"]
        em_label = em_result["emotion"].capitalize()
        em_conf  = em_result["confidence"] * 100
        em_color = em_result["color"]
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Detected Emotion</div>
          <div class="value" style="font-size:2.6rem">{em_icon}</div>
          <div class="sub" style="color:{em_color};font-weight:600">{em_label}</div>
          <div style="color:#6366f1;font-size:.8rem;margin-top:.5rem">
            {em_conf:.1f}% confidence
          </div>
        </div>
        """, unsafe_allow_html=True)

    tags_html = "".join(f'<span class="tag-pill">{t}</span>' for t in ht_result["suggested_hashtags"][:3])
    rel_pct   = ht_result["relevance_score"] * 100
    with c3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Top Hashtag Picks</div>
          <div style="margin:.6rem 0">{tags_html}</div>
          <div style="color:#6366f1;font-size:.8rem;margin-top:.4rem">
            Relevance score: {rel_pct:.0f}%
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: charts ───────────────────────────────────────────────────────
    left, mid, right = st.columns(3)

    # — Fake News gauge —
    with left:
        st.markdown('<div class="section-title">🗞️ Fake News Probability</div>', unsafe_allow_html=True)
        fake_pct = fn_result["fake_prob"] * 100
        real_pct = fn_result["real_prob"] * 100

        fig_fn = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=fake_pct,
            number={"suffix": "%", "font": {"size": 32}},
            delta={"reference": 50, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#22c55e"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#818cf8"},
                "bar":  {"color": "#ef4444" if fake_pct > 50 else "#22c55e"},
                "bgcolor": "#1e1b4b",
                "bordercolor": "#312e81",
                "steps": [
                    {"range": [0,  40], "color": "#14532d"},
                    {"range": [40, 60], "color": "#78350f"},
                    {"range": [60, 100], "color": "#7f1d1d"},
                ],
                "threshold": {
                    "line": {"color": "#fff", "width": 2},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
            title={"text": "Fake News Score", "font": {"color": "#a5b4fc"}},
        ))
        fig_fn.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e0e7ff", height=260, margin=dict(t=30, b=10, l=20, r=20),
        )
        st.plotly_chart(fig_fn, use_container_width=True)

        fig_bar = go.Figure(go.Bar(
            x=["Real", "Fake"],
            y=[real_pct, fake_pct],
            marker_color=["#22c55e", "#ef4444"],
            text=[f"{real_pct:.1f}%", f"{fake_pct:.1f}%"],
            textposition="outside",
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e0e7ff", height=180,
            margin=dict(t=10, b=10, l=20, r=20),
            yaxis=dict(range=[0, 115], showgrid=False, zeroline=False, visible=False),
            xaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # — Emotion radar —
    with mid:
        st.markdown('<div class="section-title">🎭 Emotion Breakdown</div>', unsafe_allow_html=True)
        scores = em_result["all_scores"]
        emotions = list(scores.keys())
        values   = [scores[e] * 100 for e in emotions]
        colors   = [EMOTION_COLORS[e] for e in emotions]

        fig_em = go.Figure(go.Bar(
            x=[EMOTION_EMOJI[e] + " " + e.capitalize() for e in emotions],
            y=values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        ))
        fig_em.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e0e7ff", height=300,
            margin=dict(t=20, b=30, l=20, r=20),
            yaxis=dict(range=[0, 115], showgrid=True, gridcolor="#1e1b4b", zeroline=False),
            xaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_em, use_container_width=True)

        # Polar / radar chart for fun
        fig_radar = go.Figure(go.Scatterpolar(
            r=values + [values[0]],
            theta=[e.capitalize() for e in emotions] + [emotions[0].capitalize()],
            fill="toself",
            fillcolor="rgba(99,102,241,0.25)",
            line=dict(color="#6366f1", width=2),
            marker=dict(color=[EMOTION_COLORS[e] for e in emotions] + [EMOTION_COLORS[emotions[0]]], size=7),
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 100], tickcolor="#818cf8", gridcolor="#312e81"),
                angularaxis=dict(gridcolor="#312e81", linecolor="#4338ca"),
            ),
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e0e7ff",
            height=220, margin=dict(t=15, b=10, l=20, r=20),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # — Hashtag relevance chart —
    with right:
        st.markdown('<div class="section-title">🏷️ Hashtag Relevance Scores</div>', unsafe_allow_html=True)
        tag_names  = list(ht_result["tag_scores"].keys())
        tag_values = [v * 100 for v in ht_result["tag_scores"].values()]

        fig_ht = go.Figure(go.Bar(
            x=tag_values,
            y=tag_names,
            orientation="h",
            marker=dict(
                color=tag_values,
                colorscale="Purples",
                showscale=False,
            ),
            text=[f"{v:.0f}%" for v in tag_values],
            textposition="outside",
        ))
        fig_ht.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e0e7ff", height=320,
            margin=dict(t=10, b=10, l=10, r=60),
            xaxis=dict(range=[0, 115], showgrid=True, gridcolor="#1e1b4b", zeroline=False),
            yaxis=dict(showgrid=False, autorange="reversed"),
        )
        st.plotly_chart(fig_ht, use_container_width=True)

        # Existing tags in post
        st.markdown('<div class="section-title">📌 Tags Found in Post</div>', unsafe_allow_html=True)
        if ht_result["existing_tags"]:
            pills = "".join(f'<span class="tag-pill">{t}</span>' for t in ht_result["existing_tags"])
            st.markdown(pills, unsafe_allow_html=True)
        else:
            st.caption("No hashtags found in the post text.")

        # Suggested tags full list
        st.markdown('<div class="section-title" style="margin-top:1rem">💡 All Suggestions</div>', unsafe_allow_html=True)
        pills_all = "".join(f'<span class="tag-pill">{t}</span>' for t in ht_result["suggested_hashtags"])
        st.markdown(pills_all, unsafe_allow_html=True)

    # ── raw scores (optional) ─────────────────────────────────────────────
    if show_scores:
        st.markdown("---")
        st.markdown("### 🔬 Raw Model Output")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.json(fn_result)
        with rc2:
            st.json(em_result)
        with rc3:
            st.json(ht_result)

else:
    # — empty state — 
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;color:#6366f1;opacity:.7">
      <div style="font-size:3.5rem;margin-bottom:1rem">🔍</div>
      <div style="font-size:1.1rem;font-weight:600;margin-bottom:.4rem">Ready to analyse</div>
      <div style="font-size:.9rem;color:#818cf8">Paste any social media post above and click <b>Analyse Post</b></div>
    </div>
    """, unsafe_allow_html=True)

# ── footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#4338ca;font-size:.8rem'>"
    "Social Media Intelligence Platform · Fake News · Hashtags · Emotions · Built with Streamlit + scikit-learn"
    "</p>",
    unsafe_allow_html=True,
)
