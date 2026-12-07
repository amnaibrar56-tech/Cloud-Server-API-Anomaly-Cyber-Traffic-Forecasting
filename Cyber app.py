import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Cyber Traffic & API Anomaly Detector",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #eef4fa;
            color: #1e293b;
        }
        .soft-header {
            padding: 1.35rem 1.6rem;
            border-radius: 16px;
            background: linear-gradient(120deg, #dceeff 0%, #e1f6ec 55%, #f3eaff 100%);
            border: 1px solid #bcd8f5;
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
            color: #264d3e;
            font-size: 0.98rem;
        }
        .card-sky {
            background-color: #e6f2ff;
            border: 1px solid #c3defc;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(37, 92, 138, 0.05);
        }
        .card-mint {
            background-color: #e5f7ee;
            border: 1px solid #bce8d2;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(25, 77, 57, 0.05);
        }
        .card-lavender {
            background-color: #f1e9ff;
            border: 1px solid #d8c6fc;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(76, 29, 149, 0.05);
        }
        .metric-blue {
            background-color: #dfeeff;
            border: 1px solid #b9d7fc;
            border-left: 5px solid #2563eb;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            color: #1e3a5f;
        }
        .metric-mint {
            background-color: #dcf5e9;
            border: 1px solid #b2e5cd;
            border-left: 5px solid #0d9488;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            color: #134e4a;
        }
        .metric-peach {
            background-color: #ffedd5;
            border: 1px solid #fed7aa;
            border-left: 5px solid #ea580c;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            color: #7c2d12;
        }
        .metric-lemon {
            background-color: #fef9c3;
            border: 1px solid #fef08a;
            border-left: 5px solid #ca8a04;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            color: #713f12;
        }
        .alert-rose {
            background-color: #ffe4e6;
            border: 1px solid #fecdd3;
            border-left: 5px solid #e11d48;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            color: #881337;
            margin-top: 0.7rem;
        }
        .safe-mint {
            background-color: #d1fae5;
            border: 1px solid #a7f3d0;
            border-left: 5px solid #059669;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            color: #065f46;
            margin-top: 0.7rem;
        }
        .note-lavender {
            background-color: #ede9fe;
            border: 1px solid #ddd6fe;
            border-left: 5px solid #7c3aed;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            color: #4c1d95;
            margin-top: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="soft-header">
        <h1>Cloud Server / API Anomaly &amp; Cyber Traffic Forecasting</h1>
        <p>20-step chronological sequence modeling on UNSW-NB15 using <strong>Basic RNN</strong> and <strong>LSTM</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)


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


def _build_windows_from_df(df, window_size=20, expected_features=39):
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if num_df.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} numeric columns, found {num_df.shape[1]}."
        )
    if len(num_df) < window_size:
        raise ValueError(
            f"Expected at least {window_size} rows, found {len(num_df)}."
        )
    arr = num_df.to_numpy(dtype=np.float32)
    windows = np.stack([arr[i : i + window_size] for i in range(len(arr) - window_size + 1)])
    labels = np.full(len(windows), -1, dtype=int)
    return windows, labels


def _parse_uploaded_file(uploaded_file, fallback_X, fallback_y):
    name = uploaded_file.name.lower()
    if name.endswith(".npz"):
        npz = np.load(uploaded_file)
        if "X_sample" not in npz:
            raise ValueError("Uploaded .npz file must contain 'X_sample'.")
        X_custom = npz["X_sample"].astype(np.float32)
        if X_custom.ndim != 3 or X_custom.shape[1:] != (20, 39):
            raise ValueError(f"Expected X_sample shape (N, 20, 39), got {X_custom.shape}.")
        y_custom = npz["y_sample"].astype(int) if "y_sample" in npz else np.full(len(X_custom), -1, dtype=int)
        return X_custom, y_custom, f"Uploaded File ({uploaded_file.name})"

    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        X_custom, y_custom = _build_windows_from_df(df)
        return X_custom, y_custom, f"Uploaded File ({uploaded_file.name})"

    return fallback_X, fallback_y, "Demo Samples (50 Windows)"


try:
    lstm_model, default_X, default_y = load_assets()
except Exception as e:
    st.error(f"Error loading model or sample data: {e}")
    st.stop()

uploaded_file = st.file_uploader("Upload Data (.npz or .csv)", type=["npz", "csv"])
try:
    if uploaded_file is not None:
        X_sample, y_sample, data_source = _parse_uploaded_file(
            uploaded_file, default_X, default_y
        )
    else:
        X_sample, y_sample, data_source = default_X, default_y, "Demo Samples (50 Windows)"
except Exception as e:
    st.warning(f"Could not read uploaded file ({e}). Using demo samples.")
    X_sample, y_sample, data_source = default_X, default_y, "Demo Samples (50 Windows)"

st.caption(f"Current Source: **{data_source}** | Windows: **{len(X_sample)}**")

st.markdown("<br>", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        '<div class="metric-blue"><strong>LSTM Test Accuracy</strong>'
        '<h2 style="margin:0.2rem 0;color:#1d4ed8;">88.37%</h2>'
        '<small>+2.37% vs Basic RNN</small></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        '<div class="metric-mint"><strong>LSTM F1-Score</strong>'
        '<h2 style="margin:0.2rem 0;color:#0f766e;">0.9044</h2>'
        '<small>Held-Out Test Set</small></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        '<div class="metric-peach"><strong>LSTM ROC-AUC</strong>'
        '<h2 style="margin:0.2rem 0;color:#c2410c;">0.9674</h2>'
        '<small>Strong Class Separation</small></div>',
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        '<div class="metric-lemon"><strong>Sequence Window</strong>'
        '<h2 style="margin:0.2rem 0;color:#a16207;">20 × 39</h2>'
        '<small>Chronological Split</small></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

st.subheader("Interactive Window Inspector & Model Comparison")
left_col, right_col = st.columns([1.1, 1.4])

with left_col:
    st.markdown('<div class="card-sky">', unsafe_allow_html=True)
    idx = st.slider(
        "Choose Test Window Index",
        min_value=0,
        max_value=len(X_sample) - 1,
        value=0,
    )
    window = np.expand_dims(X_sample[idx], axis=0)
    prob = float(lstm_model.predict(window, verbose=0)[0][0])
    pred = 1 if prob >= 0.5 else 0
    actual = int(y_sample[idx])
    actual_label = "Unknown" if actual == -1 else ("Attack (1)" if actual == 1 else "Normal (0)")

    st.write("**Attack Probability**")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"Predicted probability of attack: **{prob * 100:.2f}%** (Threshold: 50%)")

    if pred == 1:
        st.markdown(
            f'<div class="alert-rose"><strong>Anomaly / Attack Detected</strong><br>'
            f'Predicted: <b>Attack (1)</b> | Actual: <b>{actual_label}</b></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="safe-mint"><strong>Normal Traffic Pattern</strong><br>'
            f'Predicted: <b>Normal (0)</b> | Actual: <b>{actual_label}</b></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="card-mint">', unsafe_allow_html=True)
    st.write("**Model Comparison (Held-Out Test Set)**")
    comp_df = pd.DataFrame({
        "Model": ["Basic RNN (SimpleRNN)", "LSTM"],
        "Accuracy": ["~86.00%", "88.37%"],
        "Precision": ["-", "0.9549"],
        "Recall": ["-", "0.8590"],
        "F1-Score": ["-", "0.9044"],
        "ROC-AUC": ["-", "0.9674"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.markdown(
        '<div class="note-lavender"><small><strong>Key Insight:</strong> '
        "LSTM captures 20-step sequential dependencies better than Basic RNN "
        "with higher accuracy, F1-score, and ROC-AUC.</small></div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

n_show = min(15, len(X_sample))
st.subheader(f"Batch Predictions Overview (First {n_show} Windows)")
probs_15 = lstm_model.predict(X_sample[:n_show], verbose=0).ravel()
preds_15 = (probs_15 >= 0.5).astype(int)

actual_list = [
    "Unknown" if v == -1 else ("Attack (1)" if v == 1 else "Normal (0)")
    for v in y_sample[:n_show]
]
result_list = [
    "N/A" if a == -1 else ("Correct" if a == p else "Mismatch")
    for a, p in zip(y_sample[:n_show], preds_15)
]

batch_df = pd.DataFrame({
    "Window": [f"W-{i}" for i in range(n_show)],
    "Attack_Prob": np.round(probs_15, 4),
    "Actual": actual_list,
    "Predicted": ["Attack (1)" if p == 1 else "Normal (0)" for p in preds_15],
    "Result": result_list,
})

st.markdown('<div class="card-lavender">', unsafe_allow_html=True)
tab1, tab2 = st.tabs(["Predictions Table", "Attack Probability Chart"])
with tab1:
    st.dataframe(batch_df, use_container_width=True, hide_index=True)
with tab2:
    st.bar_chart(batch_df.set_index("Window")["Attack_Prob"], color="#7c3aed")
st.markdown("</div>", unsafe_allow_html=True)
