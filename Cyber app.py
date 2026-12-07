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
    .main-banner {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        margin-bottom: 1.2rem;
    }
    .main-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        color: #ffffff;
    }
    .main-banner p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }
    .alert-box {
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        border-left: 5px solid #ef4444;
        background-color: rgba(239, 68, 68, 0.10);
        margin-top: 0.5rem;
    }
    .safe-box {
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        border-left: 5px solid #22c55e;
        background-color: rgba(34, 197, 94, 0.10);
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-banner">
    <h1>Cloud Server / API Anomaly & Cyber Traffic Forecasting</h1>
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

# Top Summary Metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("LSTM Test Accuracy", "88.37%", "+2.37% vs Basic RNN")
m2.metric("LSTM F1-Score", "0.9044", "Held-Out Test Set")
m3.metric("LSTM ROC-AUC", "0.9674", "Strong Separation")
m4.metric("Sequence Window", "20 Steps × 39 Feats", "Chronological Split")

st.divider()

# Interactive Single Window Inspector
st.subheader("Interactive Window Inspector")
left_col, right_col = st.columns([1.1, 1.4])

with left_col:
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
            f'<div class="alert-box"><strong>Anomaly / Attack Detected</strong><br>'
            f'Predicted: <b>Attack (1)</b> | Actual: <b>{"Attack (1)" if actual == 1 else "Normal (0)"}</b></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="safe-box"><strong>Normal Traffic Pattern</strong><br>'
            f'Predicted: <b>Normal (0)</b> | Actual: <b>{"Attack (1)" if actual == 1 else "Normal (0)"}</b></div>',
            unsafe_allow_html=True
        )

with right_col:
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
    st.caption(
        "LSTM outperforms Basic RNN due to gating mechanisms that retain sequential traffic patterns across 20 time steps."
    )

st.divider()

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

tab1, tab2 = st.tabs(["Predictions Table", "Attack Probability Chart"])
with tab1:
    st.dataframe(batch_df, use_container_width=True, hide_index=True)
with tab2:
    st.bar_chart(batch_df.set_index("Window")["Attack_Prob"])
