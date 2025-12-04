import streamlit as st
import numpy as np
import pickle
import os

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Placement Prediction",
    page_icon="🎓",
    layout="centered"
)

# ---------------------------
# INLINE CSS (DARK + DONUT GAUGE)
# ---------------------------
st.markdown(
    """
    <style>
    /* Background */
    .stApp {
        background: radial-gradient(circle at top left, #162447 0, #0f172a 40%, #020617 100%);
        color: #e5e7eb;
        font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    /* Center content & card */
    .main > div {
        max-width: 650px;
        margin: 40px auto 60px auto;
        padding: 26px 26px 30px 26px;
        border-radius: 20px;
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(96,165,250,0.4);
        box-shadow: 0 0 35px rgba(37,99,235,0.45);
        backdrop-filter: blur(12px);
    }

    .title {
        text-align: center;
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(to right, #f9fafb, #bfdbfe);
        -webkit-background-clip: text;
        color: transparent;
        margin-bottom: 0.25rem;
    }

    .subtitle {
        text-align: center;
        font-size: 0.95rem;
        color: #9ca3af;
        margin-bottom: 1.5rem;
    }

    /* Button styling */
    .stButton > button {
        width: 100%;
        border-radius: 999px;
        border: none;
        padding: 0.7rem 1.2rem;
        font-weight: 600;
        font-size: 1rem;
        letter-spacing: 0.03em;
        background: linear-gradient(135deg, #3b82f6, #22d3ee);
        color: #020617;
        box-shadow: 0 10px 25px rgba(59,130,246,0.7);
        transition: all 0.18s ease-out;
    }

    .stButton > button:hover {
        transform: translateY(-1px) scale(1.02);
        box-shadow: 0 16px 35px rgba(56,189,248,0.9);
        cursor: pointer;
    }

    .stSlider label {
        color: #e5e7eb !important;
        font-size: 0.9rem;
    }

    /* Donut gauge */
    .gauge-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        margin-top: 24px;
    }

    .gauge {
        --percentage: 0;
        width: 220px;
        height: 220px;
        border-radius: 50%;
        background:
            radial-gradient(circle at center, #020617 55%, transparent 56%),
            conic-gradient(
                #22c55e calc(var(--percentage) * 1%),
                #1e293b 0
            );
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 25px rgba(34,197,94,0.4);
        position: relative;
    }

    .gauge-inner {
        width: 145px;
        height: 145px;
        border-radius: 50%;
        background: radial-gradient(circle at top, #020617, #030712);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
        border: 1px solid rgba(148,163,184,0.5);
    }

    .gauge-value {
        font-size: 2rem;
        font-weight: 700;
        color: #e5e7eb;
    }

    .gauge-label {
        font-size: 0.8rem;
        color: #9ca3af;
    }

    .gauge-text {
        margin-top: 10px;
        font-size: 0.9rem;
        color: #cbd5f5;
    }

    /* Result tag */
    .result-tag {
        margin-top: 18px;
        padding: 8px 14px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 0.85rem;
    }

    .result-tag.success {
        background: rgba(22,163,74,0.15);
        border: 1px solid rgba(34,197,94,0.7);
        color: #bbf7d0;
    }

    .result-tag.warn {
        background: rgba(248,113,113,0.15);
        border: 1px solid rgba(248,113,113,0.8);
        color: #fecaca;
    }

    .helper {
        margin-top: 18px;
        text-align: center;
        font-size: 0.78rem;
        color: #9ca3af;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------
# LOAD MODEL (SAFE)
# ---------------------------
def load_model(path="placements.pkl"):
    if not os.path.exists(path):
        return None, "Model file 'placements.pkl' not found in this folder."
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model, None
    except Exception as e:
        return None, f"Error loading model: {e}"

model, model_error = load_model()

# ---------------------------
# UI LAYOUT
# ---------------------------
st.markdown("<div class='title'>Placement Prediction</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Use CGPA and IQ to estimate a student's placement probability.</div>",
    unsafe_allow_html=True,
)

# Show any model loading error clearly
if model_error:
    st.error(model_error)

# Inputs
col1, col2 = st.columns(2)
with col1:
    cgpa = st.slider("CGPA", 0.0, 10.0, 7.0, 0.1)
with col2:
    iq = st.slider("IQ Score", 70, 160, 110, 1)

clicked = st.button("Predict Placement")

# ---------------------------
# PREDICTION & DONUT GAUGE
# ---------------------------
if clicked:
    # default probability if model fails
    prob = None
    label_text = ""
    is_placed = False

    if model is not None:
        try:
            X = np.array([[cgpa, iq]])
            pred = model.predict(X)[0]

            # probability if available
            try:
                prob = float(model.predict_proba(X)[0][1]) * 100
            except Exception:
                prob = None

            is_placed = int(pred) == 1

        except Exception as e:
            st.error(f"Error during prediction: {e}")

    # If no probability from model, create a simple heuristic percentage
    if prob is None:
        # VERY SIMPLE heuristic just for demo if model doesn't support proba
        prob = max(0, min(100, cgpa * 8 + (iq - 70) * 0.5))

    # Decide label if model didn't provide binary prediction
    if model is None:
        is_placed = prob >= 60

    if is_placed:
        label_text = "Model suggests this student has strong chances of getting PLACED."
        tag_class = "success"
        tag_icon = "✅"
    else:
        label_text = "Model suggests this student may NOT be placed yet. More preparation needed."
        tag_class = "warn"
        tag_icon = "📘"

    # Donut gauge HTML
    gauge_html = f"""
    <div class="gauge-container">
        <div class="gauge" style="--percentage:{prob:.1f};">
            <div class="gauge-inner">
                <div class="gauge-value">{prob:.1f}%</div>
                <div class="gauge-label">Placement Chance</div>
            </div>
        </div>
        <div class="gauge-text">Estimated probability based on CGPA and IQ.</div>
    </div>
    <div class="result-tag {tag_class}">
        <span>{tag_icon}</span>
        <span>{label_text}</span>
    </div>
    """

    st.markdown(gauge_html, unsafe_allow_html=True)

# Footer
st.markdown(
    "<div class='helper'>This tool is for academic/demo use only. It uses a simple ML model trained on CGPA and IQ.</div>",
    unsafe_allow_html=True,
)
