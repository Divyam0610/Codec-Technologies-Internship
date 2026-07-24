"""
Twitter Sentiment Analysis — Streamlit Application
Final Year B.Tech CSE Project

Loads a pre-trained TF-IDF vectorizer + classifier and serves:
- Single tweet prediction with a gradient sentiment gauge
- Batch CSV prediction
- Prediction history (session-scoped)
- Downloadable results
"""

import re
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ==============================================================================
# Page config — must be the first Streamlit call
# ==============================================================================
st.set_page_config(
    page_title="Pulse — Twitter Sentiment Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# Design tokens
# ==============================================================================
BG_1 = "#12101C"
BG_2 = "#1B1530"
SURFACE = "rgba(255,255,255,0.05)"
SURFACE_BORDER = "rgba(255,255,255,0.10)"
TEXT_PRIMARY = "#F3F0EA"
TEXT_SECONDARY = "#A79FC4"
BRAND = "#8C7CFF"
BRAND_2 = "#C084FC"
POSITIVE = "#2FD9A8"
NEGATIVE = "#FF6B5B"

# ==============================================================================
# Global CSS
# ==============================================================================
def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        color: {TEXT_PRIMARY};
    }}

    .stApp {{
        background: linear-gradient(160deg, {BG_1} 0%, {BG_2} 55%, #201a38 100%);
        background-attachment: fixed;
    }}

    h1, h2, h3, .pulse-display {{
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.02em;
    }}

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {{
        background: rgba(10, 8, 20, 0.6);
        border-right: 1px solid {SURFACE_BORDER};
    }}
    section[data-testid="stSidebar"] * {{
        color: {TEXT_PRIMARY} !important;
    }}

    /* ---- Hero banner ---- */
    .pulse-hero {{
        padding: 2.2rem 2.5rem;
        border-radius: 20px;
        margin-bottom: 1.8rem;
        background: linear-gradient(120deg, rgba(140,124,255,0.18), rgba(192,132,252,0.10) 60%, rgba(47,217,168,0.10));
        border: 1px solid {SURFACE_BORDER};
        position: relative;
        overflow: hidden;
    }}
    .pulse-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {BRAND_2};
        margin-bottom: 0.6rem;
    }}
    .pulse-dot {{
        width: 8px; height: 8px; border-radius: 50%;
        background: {POSITIVE};
        box-shadow: 0 0 10px {POSITIVE};
        animation: pulse-blink 1.8s ease-in-out infinite;
    }}
    @keyframes pulse-blink {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.35; }}
    }}
    .pulse-title {{
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, {TEXT_PRIMARY}, {BRAND_2});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .pulse-subtitle {{
        color: {TEXT_SECONDARY};
        font-size: 0.98rem;
        margin-top: 0.4rem;
        max-width: 560px;
    }}

    /* ---- Glass card ---- */
    .glass-card {{
        background: {SURFACE};
        border: 1px solid {SURFACE_BORDER};
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        backdrop-filter: blur(12px);
        margin-bottom: 1.2rem;
    }}
    .glass-card-label {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: {TEXT_SECONDARY};
        margin-bottom: 0.5rem;
    }}

    /* ---- Result reveal ---- */
    .result-card {{
        animation: rise-in 0.45s ease-out;
    }}
    @keyframes rise-in {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .result-label {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
    }}
    .result-meta {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: {TEXT_SECONDARY};
    }}

    /* ---- Gauge ---- */
    .gauge-wrap {{ margin: 1.4rem 0 0.6rem 0; }}
    .gauge-track {{
        position: relative;
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(90deg, {NEGATIVE} 0%, rgba(255,255,255,0.12) 48%, rgba(255,255,255,0.12) 52%, {POSITIVE} 100%);
    }}
    .gauge-marker {{
        position: absolute;
        top: 50%;
        width: 18px; height: 18px;
        border-radius: 50%;
        background: {TEXT_PRIMARY};
        border: 3px solid var(--marker-color, {BRAND});
        box-shadow: 0 0 14px var(--marker-color, {BRAND});
        transform: translate(-50%, -50%);
        transition: left 0.5s cubic-bezier(.2,.8,.2,1);
    }}
    .gauge-labels {{
        display: flex; justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: {TEXT_SECONDARY};
        margin-top: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }}

    /* ---- Buttons ---- */
    .stButton > button {{
        background: linear-gradient(120deg, {BRAND}, {BRAND_2});
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1.6rem;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        letter-spacing: 0.01em;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        box-shadow: 0 4px 18px rgba(140,124,255,0.28);
    }}
    .stButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 6px 24px rgba(140,124,255,0.42);
        color: white;
    }}

    /* ---- Text areas / inputs ---- */
    .stTextArea textarea, .stTextInput input {{
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid {SURFACE_BORDER} !important;
        border-radius: 12px !important;
        color: {TEXT_PRIMARY} !important;
        font-family: 'Inter', sans-serif !important;
    }}
    .stTextArea textarea:focus, .stTextInput input:focus {{
        border-color: {BRAND} !important;
        box-shadow: 0 0 0 3px rgba(140,124,255,0.18) !important;
    }}

    /* ---- Radio (sidebar nav) as pill list ---- */
    div[role="radiogroup"] label {{
        border-radius: 10px;
        padding: 6px 10px;
        margin-bottom: 2px;
        transition: background 0.15s ease;
    }}
    div[role="radiogroup"] label:hover {{
        background: rgba(140,124,255,0.12);
    }}

    /* ---- Misc ---- */
    .stDataFrame {{ border-radius: 12px; overflow: hidden; }}
    hr {{ border-color: {SURFACE_BORDER}; }}
    ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
    ::-webkit-scrollbar-track {{ background: {BG_1}; }}
    ::-webkit-scrollbar-thumb {{ background: {BRAND}; border-radius: 6px; }}

    .pipeline-step {{
        display: flex; gap: 14px; align-items: flex-start;
        padding: 10px 0;
    }}
    .pipeline-num {{
        font-family: 'JetBrains Mono', monospace;
        color: {BRAND_2};
        font-weight: 600;
        min-width: 28px;
    }}
    </style>
    """, unsafe_allow_html=True)


def hero(title: str, subtitle: str, eyebrow: str = "LIVE MODEL"):
    st.markdown(f"""
    <div class="pulse-hero">
        <div class="pulse-eyebrow"><span class="pulse-dot"></span>{eyebrow}</div>
        <h1 class="pulse-title">{title}</h1>
        <div class="pulse-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def sentiment_gauge(label: str, confidence: float):
    """
    Renders a coral -> teal spectrum bar with a glowing marker.
    Position: 50% is neutral midpoint; confidence pushes the marker
    toward whichever pole was predicted.
    """
    conf = confidence if confidence is not None else 0.75
    if label == "Positive":
        position = 50 + conf * 50
        marker_color = POSITIVE
    else:
        position = 50 - conf * 50
        marker_color = NEGATIVE
    position = max(2, min(98, position))

    st.markdown(f"""
    <div class="gauge-wrap">
        <div class="gauge-track">
            <div class="gauge-marker" style="left:{position}%; --marker-color:{marker_color};"></div>
        </div>
        <div class="gauge-labels">
            <span>Negative</span>
            <span>Neutral</span>
            <span>Positive</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def style_plot(fig, ax_list):
    """Applies the app's dark theme to a matplotlib figure so charts blend in."""
    fig.patch.set_alpha(0)
    for ax in ax_list:
        ax.set_facecolor("none")
        ax.tick_params(colors=TEXT_SECONDARY)
        ax.xaxis.label.set_color(TEXT_SECONDARY)
        ax.yaxis.label.set_color(TEXT_SECONDARY)
        ax.title.set_color(TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_color("#3A3352")
        ax.grid(color="#3A3352", alpha=0.4, linewidth=0.6)
    return fig


inject_css()

# ==============================================================================
# One-time resource loading
# ==============================================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/sentiment_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer


@st.cache_resource
def load_nltk_resources():
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords")
    # NOTE: full, unmodified NLTK stopword list — intentionally matches the
    # notebook's Phase 6 exactly (including negations like "not"/"isn't").
    # The TF-IDF vectorizer was fit on text cleaned this way, so inference
    # must use the identical stopword set or predictions silently degrade.
    return set(stopwords.words("english"))


try:
    model, vectorizer = load_artifacts()
    stop_words = load_nltk_resources()
    stemmer = PorterStemmer()
    ARTIFACTS_LOADED = True
except FileNotFoundError:
    ARTIFACTS_LOADED = False


# ==============================================================================
# Preprocessing — kept byte-for-byte identical to the notebook's Phase 6
# clean_text() function. Any drift here silently breaks predictions since
# the vectorizer's vocabulary was built on this exact transformation.
# ==============================================================================
def clean_text(text) -> str:
    text = str(text).lower()                     # Convert to lowercase
    text = re.sub(r"http\S+|www\S+", "", text)   # Remove URLs
    text = re.sub(r"@\w+", "", text)              # Remove mentions
    text = re.sub(r"#", "", text)                 # Remove # symbol
    text = re.sub(r"[^a-zA-Z\s]", "", text)       # Remove punctuation & numbers

    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)


def predict_sentiment(text: str):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        confidence = float(np.max(proba))
    elif hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        confidence = float(1 / (1 + np.exp(-abs(score))))  # sigmoid squashing for display only
    else:
        confidence = None

    # NOTE: target labels are the ORIGINAL Sentiment140 encoding {0, 4} — the
    # 4->1 conversion described in the project plan was never actually applied
    # to y_train/y_test. Checking pred == 1 here would misclassify every
    # positive prediction. If you later re-run Phase 7 with a real 4->1
    # conversion, update this line to `pred == 1`.
    label = "Positive" if pred == 4 else "Negative"
    return label, confidence, cleaned


# ==============================================================================
# Session state — prediction history
# ==============================================================================
if "history" not in st.session_state:
    st.session_state.history = []

# ==============================================================================
# Sidebar navigation
# ==============================================================================
st.sidebar.markdown("### 📡 Pulse")
st.sidebar.markdown(
    f"<div style='color:{TEXT_SECONDARY}; font-size:0.82rem; margin-top:-8px; margin-bottom:1.2rem;'>"
    "Twitter Sentiment Intelligence</div>", unsafe_allow_html=True
)
page = st.sidebar.radio("Navigate", ["Single Prediction", "Batch Prediction", "History", "About"], label_visibility="collapsed")

st.sidebar.markdown("---")
status_html = f"<span style='color:{POSITIVE}'>&#9679; online</span>" if ARTIFACTS_LOADED else f"<span style='color:{NEGATIVE}'>&#9679; not loaded</span>"
st.sidebar.markdown(
    f"""
    <div style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:{TEXT_SECONDARY}; line-height:1.9;">
    MODEL &nbsp;&middot;&nbsp; TF-IDF + Classical ML<br>
    DATASET &nbsp;&middot;&nbsp; Sentiment140 (1.6M)<br>
    STATUS &nbsp;&middot;&nbsp; {status_html}
    </div>
    """, unsafe_allow_html=True
)

if not ARTIFACTS_LOADED:
    st.sidebar.error("Model files not found. Run Phase 10 to generate them in /models.")

# ==============================================================================
# Page: Single Prediction
# ==============================================================================
if page == "Single Prediction":
    hero(
        "Read the sentiment.",
        "Drop in a tweet and Pulse classifies it as Positive or Negative, backed by a TF-IDF + classical ML pipeline trained on 1.6M labeled tweets.",
    )

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="glass-card-label">Input</div>', unsafe_allow_html=True)
    tweet_input = st.text_area("Tweet text", height=110, placeholder="Type or paste a tweet here...", label_visibility="collapsed")
    predict_clicked = st.button("Analyze Sentiment  ->", type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

    if predict_clicked:
        if not ARTIFACTS_LOADED:
            st.error("Model not loaded — cannot predict.")
        elif not tweet_input.strip():
            st.warning("Please enter some text.")
        else:
            label, confidence, cleaned = predict_sentiment(tweet_input)
            emoji = "🙂" if label == "Positive" else "🙁"
            color = POSITIVE if label == "Positive" else NEGATIVE

            st.markdown(f"""
            <div class="glass-card result-card">
                <div class="glass-card-label">Result</div>
                <div class="result-label" style="color:{color};">{emoji}&nbsp; {label}</div>
                <div class="result-meta">{"Confidence " + f"{confidence*100:.1f}%" if confidence else "Confidence unavailable"}</div>
            """, unsafe_allow_html=True)
            sentiment_gauge(label, confidence)
            st.markdown("</div>", unsafe_allow_html=True)

            with st.expander("See cleaned text used for prediction"):
                st.code(cleaned if cleaned else "(empty after cleaning)")

            st.session_state.history.append({
                "text": tweet_input, "sentiment": label,
                "confidence": f"{confidence*100:.1f}%" if confidence else "N/A"
            })

# ==============================================================================
# Page: Batch Prediction
# ==============================================================================
elif page == "Batch Prediction":
    hero(
        "Batch analysis.",
        "Upload a CSV with a text column and Pulse scores every row at once.",
        eyebrow="BULK MODE",
    )

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="glass-card-label">Upload</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            batch_df = None

        if batch_df is not None:
            if "text" not in batch_df.columns:
                st.error("CSV must contain a column named 'text'.")
            elif not ARTIFACTS_LOADED:
                st.error("Model not loaded — cannot predict.")
            else:
                with st.spinner(f"Analyzing {len(batch_df):,} tweets..."):
                    predictions, confidences = [], []
                    for text in batch_df["text"]:
                        label, confidence, _ = predict_sentiment(text)
                        predictions.append(label)
                        confidences.append(confidence)

                    batch_df["predicted_sentiment"] = predictions
                    batch_df["confidence"] = confidences

                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown(f'<div class="glass-card-label">Results — {len(batch_df):,} rows</div>', unsafe_allow_html=True)
                st.dataframe(batch_df.head(50), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

                dist = batch_df["predicted_sentiment"].value_counts()
                fig, ax = plt.subplots(figsize=(7, 4))
                colors = [POSITIVE if s == "Positive" else NEGATIVE for s in dist.index]
                ax.bar(dist.index, dist.values, color=colors, width=0.5)
                ax.set_title("Predicted Sentiment Distribution")
                ax.set_ylabel("Count")
                style_plot(fig, [ax])
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.pyplot(fig, transparent=True)
                st.markdown('</div>', unsafe_allow_html=True)

                csv_out = batch_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results as CSV",
                    data=csv_out,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv",
                )

# ==============================================================================
# Page: History
# ==============================================================================
elif page == "History":
    hero("Session history.", "Every prediction you've run this session, most recent first.", eyebrow="LOG")

    if not st.session_state.history:
        st.markdown(f'<div class="glass-card" style="color:{TEXT_SECONDARY};">No predictions yet this session — try the Single Prediction page.</div>', unsafe_allow_html=True)
    else:
        hist_df = pd.DataFrame(st.session_state.history[::-1])
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.dataframe(hist_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

# ==============================================================================
# Page: About
# ==============================================================================
else:
    hero("How Pulse works.", "An end-to-end NLP pipeline, trained from scratch on Sentiment140.", eyebrow="ABOUT")

    steps = [
        ("01", "Clean", "Lowercase, strip URLs/mentions/hashtags, remove punctuation & numbers."),
        ("02", "Filter & Stem", "Remove stopwords, reduce words to root form with Porter stemming."),
        ("03", "Vectorize", "TF-IDF over unigrams + bigrams, capped at a fixed vocabulary size."),
        ("04", "Classify", "Logistic Regression, Naive Bayes, and Linear SVM trained and compared."),
        ("05", "Select", "Best model chosen by F1 score, saved with Joblib, served right here."),
    ]
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="glass-card-label">Pipeline</div>', unsafe_allow_html=True)
    for num, title, desc in steps:
        st.markdown(f"""
        <div class="pipeline-step">
            <div class="pipeline-num">{num}</div>
            <div><b>{title}</b><br><span style="color:{TEXT_SECONDARY}; font-size:0.92rem;">{desc}</span></div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="glass-card-label">Built With</div>', unsafe_allow_html=True)
    st.markdown(
        f"<span style='font-family:JetBrains Mono, monospace; color:{TEXT_SECONDARY};'>"
        "Python &middot; Pandas &middot; Scikit-learn &middot; NLTK &middot; Joblib &middot; Streamlit &middot; Matplotlib</span>",
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)