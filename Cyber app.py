import json
import os
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Deep Learning Projects Portal",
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
        .dashboard-box {
            padding: 1.35rem 1.6rem;
            border-radius: 16px;
            background: linear-gradient(120deg, #e0f2fe 0%, #eef2ff 100%);
            border: 1px solid #bae6fd;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(14, 116, 144, 0.06);
        }
        .dashboard-box h1 {
            margin: 0;
            font-size: 1.7rem;
            color: #0c4a6e;
            font-weight: 700;
        }
        .dashboard-box p {
            margin: 0.4rem 0 0 0;
            color: #1e3a8a;
            font-size: 0.98rem;
        }
        .nav-bar-shell {
            background: linear-gradient(90deg, #f8fafc 0%, #f1f5f9 100%);
            border: 1.5px solid #cbd5e1;
            border-radius: 16px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
        }
        .nav-bar-title {
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #475569;
            margin-bottom: 0.65rem;
        }
        .nav-links-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            align-items: center;
            margin-top: 0.55rem;
        }
        .nav-pill-link {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 0.45rem 0.9rem;
            border-radius: 10px;
            font-size: 0.9rem;
            font-weight: 700;
            text-decoration: none !important;
            transition: transform 0.12s ease, box-shadow 0.12s ease, filter 0.12s ease;
            cursor: pointer;
        }
        .nav-pill-link:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 10px rgba(15, 23, 42, 0.12);
            filter: brightness(0.97);
        }
        .nav-pill-link:active {
            transform: translateY(2px) scale(0.98);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.2) inset;
            filter: brightness(0.92);
        }
        .pill-gh {
            background-color: #e9d5ff !important;
            color: #4c1d95 !important;
            border: 1.5px solid #a855f7 !important;
        }
        .pill-sl {
            background-color: #fed7aa !important;
            color: #7c2d12 !important;
            border: 1.5px solid #fb923c !important;
        }
        .pill-rp {
            background-color: #bbf7d0 !important;
            color: #14532d !important;
            border: 1.5px solid #4ade80 !important;
        }
        .pill-yt {
            background-color: #fecdd3 !important;
            color: #881337 !important;
            border: 1.5px solid #f43f5e !important;
        }
        .pill-li {
            background-color: #c7d2fe !important;
            color: #312e81 !important;
            border: 1.5px solid #6366f1 !important;
        }
        .pill-ds {
            background-color: #fef08a !important;
            color: #713f12 !important;
            border: 1.5px solid #eab308 !important;
        }
        div[data-testid="stFileUploader"] section {
            background-color: #ffe4e6 !important;
            border: 1.5px dashed #fb7185 !important;
            border-radius: 14px !important;
            color: #881337 !important;
        }
        div[data-testid="stFileUploader"] section:hover {
            background-color: #fecdd3 !important;
            border-color: #f43f5e !important;
        }
        div[data-testid="stFileUploader"] button,
        div[data-testid="stFileUploader"] button div,
        div[data-testid="stFileUploader"] button p,
        div[data-testid="stFileUploader"] button span {
            background-color: #ffffff !important;
            color: #9f1239 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stFileUploader"] button {
            border: 1px solid #fda4af !important;
            border-radius: 8px !important;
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

PROJECT_A_URL = "https://asl-sign-language-classifier-amna-hxatc4knuxzaybcsttkkcx.streamlit.app/"
GITHUB_REPO_URL = "https://github.com/amnaibrar56-tech/Cloud-Server-API-Anomaly-Cyber-Traffic-Forecasting"
SLIDES_URL = (
    "https://docs.google.com/presentation/d/1XeulspeuageKvMEvl2RBPILtcX9lGK_r/"
    "edit?usp=sharing&ouid=103764053973789051235&rtpof=true&sd=true"
)
REPORT_URL = (
    "https://docs.google.com/document/d/1EgwD2Un9YHWEJDCXg4NjmU4mpZ5wDLvO/"
    "edit?usp=sharing&ouid=103764053973789051235&rtpof=true&sd=true"
)
YOUTUBE_URL = "https://youtu.be/4EfNxqeD-tI?si=UOynD-NkTGngYBx7"
LINKEDIN_URL = "https://lnkd.in/p/d5QufwMC"
DATASET_URL = "https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, "users_data.json")
DEFAULT_USERS = {"amna@demo.com": "12345"}


def _save_users(users_dict):
    clean_map = {}
    if isinstance(users_dict, dict):
        for k, v in users_dict.items():
            email_key = str(k).strip().lower()
            pass_val = str(v).strip()
            if email_key and pass_val:
                clean_map[email_key] = pass_val
    clean_map.update(DEFAULT_USERS)
    try:
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(clean_map, f, indent=2)
        return True, clean_map
    except Exception:
        return False, clean_map


def _load_users():
    merged = dict(DEFAULT_USERS)
    if not os.path.exists(USERS_FILE):
        _save_users(merged)
        return merged
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    email_key = str(k).strip().lower()
                    pass_val = str(v).strip()
                    if email_key and pass_val:
                        merged[email_key] = pass_val
        return merged
    except Exception:
        return merged


def _init_state():
    defaults = {
        "logged_in": False,
        "current_user": "",
        "active_project": None,
        "project_b_opened": False,
        "users": _load_users(),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


def _find_file(candidates):
    for p in candidates:
        full_p = os.path.join(BASE_DIR, p)
        if os.path.exists(full_p):
            return full_p
        if os.path.exists(p):
            return p
    return None


@st.cache_resource
def load_assets():
    import tensorflow as tf

    model_path = _find_file(["lstm_model.keras", "saved_models/lstm_model.keras"])
    if model_path is None:
        raise FileNotFoundError("Missing lstm_model.keras file.")

    sample_path = _find_file(["demo_test_samples.npz", "saved_models/demo_test_samples.npz"])
    if sample_path is None:
        raise FileNotFoundError("Missing demo_test_samples.npz file.")

    model = tf.keras.models.load_model(model_path, compile=False)
    data = np.load(sample_path)
    return model, data["X_sample"], data["y_sample"]


def _fit_2d_to_features(arr_2d, target_features=39):
    arr_2d = np.nan_to_num(np.asarray(arr_2d, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr_2d.ndim == 1:
        arr_2d = arr_2d.reshape(-1, 1)
    rows, cols = arr_2d.shape
    if cols == target_features:
        return arr_2d
    if cols < target_features:
        pad = np.zeros((rows, target_features - cols), dtype=np.float32)
        return np.hstack([arr_2d, pad])
    return arr_2d[:, :target_features]


def _fit_windows_3d(arr_3d, window_size=20, target_features=39):
    arr_3d = np.nan_to_num(np.asarray(arr_3d, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr_3d.ndim == 2:
        fitted_2d = _fit_2d_to_features(arr_3d, target_features)
        if len(fitted_2d) < window_size:
            pad_rows = np.zeros((window_size - len(fitted_2d), target_features), dtype=np.float32)
            fitted_2d = np.vstack([fitted_2d, pad_rows])
        return np.stack([fitted_2d[i : i + window_size] for i in range(len(fitted_2d) - window_size + 1)])

    if arr_3d.ndim == 1:
        fitted_2d = _fit_2d_to_features(arr_3d.reshape(-1, 1), target_features)
        pad_rows = np.zeros((max(0, window_size - len(fitted_2d)), target_features), dtype=np.float32)
        seq = np.vstack([fitted_2d, pad_rows])[:window_size]
        return np.expand_dims(seq, axis=0)

    n_samples, t_steps, f_cols = arr_3d.shape
    if n_samples == 0:
        return np.zeros((1, window_size, target_features), dtype=np.float32)

    if f_cols < target_features:
        pad_f = np.zeros((n_samples, t_steps, target_features - f_cols), dtype=np.float32)
        arr_3d = np.concatenate([arr_3d, pad_f], axis=2)
    elif f_cols > target_features:
        arr_3d = arr_3d[:, :, :target_features]

    if t_steps < window_size:
        pad_t = np.zeros((n_samples, window_size - t_steps, target_features), dtype=np.float32)
        arr_3d = np.concatenate([arr_3d, pad_t], axis=1)
    elif t_steps > window_size:
        arr_3d = arr_3d[:, :window_size, :]

    return arr_3d.astype(np.float32)


def _build_windows_from_df(df, window_size=20, expected_features=39):
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] == 0:
        converted = df.apply(pd.to_numeric, errors="coerce")
        num_df = converted.dropna(axis=1, how="all")

    if num_df.shape[1] == 0:
        arr = np.zeros((window_size, expected_features), dtype=np.float32)
    else:
        arr = _fit_2d_to_features(num_df.to_numpy(dtype=np.float32), expected_features)

    if len(arr) == 0:
        arr = np.zeros((window_size, expected_features), dtype=np.float32)
    elif len(arr) < window_size:
        pad_rows = np.zeros((window_size - len(arr), expected_features), dtype=np.float32)
        arr = np.vstack([arr, pad_rows])

    windows = np.stack([arr[i : i + window_size] for i in range(len(arr) - window_size + 1)])
    labels = np.full(len(windows), -1, dtype=int)
    return windows, labels


def _parse_uploaded_file(uploaded_file, fallback_X, fallback_y):
    name = uploaded_file.name.lower()
    if name.endswith(".npz"):
        npz = np.load(uploaded_file)
        keys = list(npz.keys())
        if not keys:
            return fallback_X, fallback_y, f"Uploaded File ({uploaded_file.name})"
        target_key = "X_sample" if "X_sample" in npz else keys[0]
        X_custom = _fit_windows_3d(npz[target_key], window_size=20, target_features=39)
        if "y_sample" in npz:
            raw_y = np.asarray(npz["y_sample"]).ravel()
            if len(raw_y) >= len(X_custom):
                y_custom = raw_y[: len(X_custom)].astype(int)
            else:
                pad_y = np.full(len(X_custom) - len(raw_y), -1, dtype=int)
                y_custom = np.concatenate([raw_y.astype(int), pad_y])
        else:
            y_custom = np.full(len(X_custom), -1, dtype=int)
        return X_custom, y_custom, f"Uploaded File ({uploaded_file.name})"

    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        X_custom, y_custom = _build_windows_from_df(df, window_size=20, expected_features=39)
        return X_custom, y_custom, f"Uploaded File ({uploaded_file.name})"

    return fallback_X, fallback_y, "Demo Samples (50 Windows)"


def show_auth_screen():
    st.markdown(
        """
        <div class="soft-header">
            <h1>Deep Learning Projects Portal — Sign Up / Login</h1>
            <p>Sign in or create an account to access <strong>Project A</strong> and <strong>Project B</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns([1.2, 1])
    with col_l:
        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", placeholder="amna@demo.com")
                password = st.text_input("Password", type="password", placeholder="12345")
                submitted = st.form_submit_button("Login", type="primary")
                if submitted:
                    users_db = _load_users()
                    if isinstance(st.session_state.get("users"), dict):
                        users_db.update(st.session_state["users"])
                    st.session_state.users = users_db
                    clean_email = email.strip().lower()
                    clean_pass = password.strip()
                    if clean_email in users_db and users_db[clean_email] == clean_pass:
                        st.session_state.logged_in = True
                        st.session_state.current_user = clean_email
                        st.session_state.active_project = None
                        st.session_state.project_b_opened = False
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")

        with tab_signup:
            with st.form("signup_form"):
                new_email = st.text_input("New
