import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Cyber Traffic & API Anomaly Detector",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {
        background-color: #f7fafc;
        color: #1e293b;
    }
    .soft-header {
        padding: 1.35rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #e9f2fb 0%, #e8f5ef 100%);
        border: 1px solid #cfe2f3;
        margin-bottom: 1.2rem;
    }
    .soft-header h1 {
        margin: 0;
        font-size: 1.7rem;
        color: #143652;
        font-weight: 700;
    }
    .soft-header p {
        margin: 0.4rem 0 0 0;
        color: #2c5245;
        font-size: 0.98rem;
    }
    .info-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(37, 92, 138, 0.05);
    }
    .accent-blue-box {
        background-color: #eef5fc;
        border: 1px solid #cde0f5;
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        color: #1e3a5f;
        margin-top: 0.6rem;
    }
    .accent-sage-box {
        background-color: #edf8f2;
        border: 1px solid #c9ebd8;
        border-left: 5px solid #2e8b67;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        color: #194d39;
        margin-top: 0.6rem;
    }
    .alert-soft {
        background-color: #fff1f2;
        border: 1px solid #fecdd3;
        border-left: 5px solid #e11d48;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        color: #881337;
        margin-top: 0.7rem;
    }
    .safe-soft {
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-left: 5px solid #10b981;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        color: #065f46;
        margin-top: 0.7rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="soft-header">
    <h1>Cloud Server / API Anomaly &amp; Cyber Traffic Forecasting</h1>
    <p>20-step chronological sequence modeling on UNSW-NB15 using <strong>Basic RNN</strong> and <strong>LSTM</strong></p>
</div>
""", unsafe_allow_html=True)


def _find_file(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


@st.cache_resource
def load_assets():
    model_path = _find_file([
        "lstm_model.keras",
        "saved_models/lstm_model.keras",
    ])
    if model_path is None:
        raise FileNotFoundError(
            "lstm_model.keras not found in repository root or saved_models/."
        )

    sample_path = _find_file([
        "demo_test_samples.npz",
        "saved_models/demo_test_samples.npz",
    ])
    if sample_path is None:
        raise FileNotFoundError(
            "demo_test_samples.npz not found in repository root or saved_models/."
        )

    model = tf.keras.models.load_model(model_path)
    data = np.load(sample_path)
    return model, data["X_sample"], data["y_sample"]


try:
    lstm_model, X_sample, y_sample = load_assets()
except Exception as e:
    st.error(f"Error loading model or sample data: {e}")
    st.stop()

# Top Summary Metrics with Two-Tone Light Accents
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown('<div class="accent-blue-box"><strong>LSTM Test Accuracy</strong><h2 style="margin:0.2rem 0;color:#1d4ed8;">88.37%</h2><small>+2.37% vs Basic RNN</small></div>', unsafe_allow_html=True)
with m2:
    st.markdown('<div class="accent-sage-box"><strong>LSTM F1-Score</strong><h2 style="margin:0.2rem 0;color:#15803d;">0.9044</h2><small>Held-Out Test Set</small></div>', unsafe_allow_html=True)
with m3:
    st.markdown('<div class="accent-blue-box"><strong>LSTM ROC-AUC</strong><h2 style="margin:0.2rem 0;color:#1d4ed8;">0.9674</h2><small>Strong Class Separation</small></div>', unsafe_allow_html=True)
with m4:
    st.markdown('<div class="accent-sage-box"><strong>Sequence Window</strong><h2 style="margin:0.2rem 0;color:#15803d;">20 × 39</h2><small>Chronological Split</small></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Interactive Single Window Inspector & Comparison
st.subheader("Interactive Window Inspector & Model Comparison")
left_col, right_col = st.columns([1.1, 1.4])

with left_col:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    idx = st.slider(
        "Choose Test Window Index",
        min_value=0,
        max_value=len(X_sample) - 1,
        value=0
    )
    window = np.expand_dims(X_sample[idx], axis=0)
    prob = float(lstm_model.predict(window, verbose=0)[0][0])
    pred = 1 if prob >= 0.5 else 0
    actual = int(y_sample[idx])

    st.write("**Attack Probability**")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"Predicted probability of attack: **{prob * 100:.2f}%** (Threshold: 50%)")

    if pred == 1:
        st.markdown(
            f'<div class="alert-soft"><strong>Anomaly / Attack Detected</strong><br>'
            f'Predicted: <b>Attack (1)</b> | Actual: <b>{"Attack (1)" if actual == 1 else "Normal (0)"}</b></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="safe-soft"><strong>Normal Traffic Pattern</strong><br>'
            f'Predicted: <b>Normal (0)</b> | Actual: <b>{"Attack (1)" if actual == 1 else "Normal (0)"}</b></div>',
            unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.write("**Model Comparison (Held-Out Test Set)**")
    comp_df = pd.DataFrame({
        "Model": ["Basic RNN (SimpleRNN)", "LSTM"],
        "Accuracy": ["~86.00%", "88.37%"],
        "Precision": ["-", "0.9549"],
        "Recall": ["-", "0.8590"],
        "F1-Score": ["-", "0.9044"],
        "ROC-AUC": ["-", "0.9674"]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.markdown(
        '<div class="accent-sage-box"><small><strong>Key Insight:</strong> LSTM captures 20-step sequential dependencies better than Basic RNN with higher accuracy, F1-score, and ROC-AUC.</small></div>',
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Batch Overview + Chart
st.subheader("Batch Predictions Overview (First 15 Windows)")
probs_15 = lstm_model.predict(X_sample[:15], verbose=0).ravel()
preds_15 = (probs_15 >= 0.5).astype(int)

batch_df = pd.DataFrame({
    "Window": [f"W-{i}" for i in range(15)],
    "Attack_Prob": np.round(probs_15, 4),
    "Actual": ["Attack (1)" if v == 1 else "Normal (0)" for v in y_sample[:15]],
    "Predicted": ["Attack (1)" if p == 1 else "Normal (0)" for p in preds_15],
    "Result": ["Correct" if a == p else "Mismatch" for a, p in zip(y_sample[:15], preds_15)]
})

st.markdown('<div class="info-card">', unsafe_allow_html=True)
tab1, tab2 = st.tabs(["Predictions Table", "Attack Probability Chart"])
with tab1:
    st.dataframe(batch_df, use_container_width=True, hide_index=True)
with tab2:
    st.bar_chart(batch_df.set_index("Window")["Attack_Prob"], color="#3b82f6")
st.markdown('</div>', unsafe_allow_html=True)
