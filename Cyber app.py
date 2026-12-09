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
                new_email = st.text_input("New Email")
                new_pass = st.text_input("Create Password", type="password")
                signed_up = st.form_submit_button("Sign Up")
                if signed_up:
                    clean_new = new_email.strip().lower()
                    clean_new_pass = new_pass.strip()
                    if clean_new and clean_new_pass:
                        users_db = _load_users()
                        if isinstance(st.session_state.get("users"), dict):
                            users_db.update(st.session_state["users"])
                        users_db[clean_new] = clean_new_pass
                        saved_ok, final_users = _save_users(users_db)
                        st.session_state.users = final_users
                        if not saved_ok:
                            st.caption("Account active in this session.")
                        st.session_state.logged_in = True
                        st.session_state.current_user = clean_new
                        st.session_state.active_project = None
                        st.session_state.project_b_opened = False
                        st.rerun()
                    else:
                        st.warning("Please enter both email and password.")

    with col_r:
        st.markdown(
            """
            <div class="card-mint">
                <strong>Demo Credentials</strong><br><br>
                Email: <code>amna@demo.com</code><br>
                Password: <code>12345</code><br><br>
                <small>Accounts are stored in <code>users_data.json</code>. On cloud reboots, commit <code>users_data.json</code> to GitHub if you want new sign-ups to survive full container resets.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_dashboard():
    st.markdown(
        f"""
        <div class="dashboard-box">
            <h1>Projects Dashboard</h1>
            <p>Signed in as <strong>{st.session_state.current_user}</strong> — Select a project to open</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.current_user = ""
        st.session_state.active_project = None
        st.session_state.project_b_opened = False
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            """
            <div class="card-sky">
                <h3>PROJECT A</h3>
                <p><strong>ASL Sign Language Classifier</strong><br>
                Deep learning sign language classification application.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Open PROJECT A", use_container_width=True, type="primary"):
            st.session_state.active_project = "A"
            st.rerun()

    with c2:
        st.markdown(
            """
            <div class="card-mint">
                <h3>PROJECT B</h3>
                <p><strong>Cloud Server / API Anomaly &amp; Cyber Traffic Forecasting</strong><br>
                20-step chronological sequence modeling on UNSW-NB15 using LSTM &amp; Basic RNN.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Open PROJECT B", use_container_width=True, type="primary"):
            st.session_state.active_project = "B"
            st.session_state.project_b_opened = False
            st.rerun()


def render_project_a():
    if st.button("← Back to Dashboard"):
        st.session_state.active_project = None
        st.rerun()

    st.markdown(
        """
        <div class="soft-header">
            <h1>PROJECT A — ASL Sign Language Classifier</h1>
            <p>Deep learning sign language classification application</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.link_button("Open ASL Sign Language Classifier", PROJECT_A_URL, type="primary")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="card-sky">
            <h4 style="margin-top:0;color:#143652;">What This App Does &amp; What You Get</h4>
            <p style="margin-bottom:0.5rem;">
                Real-time American Sign Language (ASL) alphabet recognition powered by <strong>MobileNetV2</strong> transfer learning, <strong>TensorFlow</strong>, <strong>OpenCV</strong>, and <strong>Streamlit</strong>, with dynamic cloud weight downloading via <strong>gdown</strong>.
            </p>
            <ul style="margin-bottom:0;">
                <li><strong>29 ASL Classes:</strong> Recognizes A–Z letters plus <code>space</code>, <code>del</code>, and <code>nothing</code>.</li>
                <li><strong>Live Webcam &amp; Frame Processing:</strong> Captures and decodes RGB frames resized to <code>224×224</code> with normalized pixel values.</li>
                <li><strong>Strict 90% Confidence Filter:</strong> Reduces false or unclear sign predictions during live inference.</li>
                <li><strong>Interactive Web Interface:</strong> Live camera input and sidebar controls hosted on Streamlit Cloud.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_workspace_navbar_colors():
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            const win = window.parent;
            if (!doc || !win) return;

            const styleId = "pb-pastel-navbar-styles";
            let styleEl = doc.getElementById(styleId);
            if (!styleEl) {
                styleEl = doc.createElement("style");
                styleEl.id = styleId;
                doc.head.appendChild(styleEl);
            }

            styleEl.textContent = `
                .pb-nav-item {
                    transition: transform 0.12s ease, box-shadow 0.12s ease, filter 0.12s ease !important;
                    cursor: pointer !important;
                }
                .pb-nav-item:hover {
                    transform: translateY(-1px) !important;
                    box-shadow: 0 4px 10px rgba(15, 23, 42, 0.12) !important;
                    filter: brightness(0.97) !important;
                }
                .pb-nav-item:active,
                .pb-nav-item.is-clicking {
                    transform: translateY(2px) scale(0.98) !important;
                    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.18) inset !important;
                    filter: brightness(0.92) !important;
                }
                .pb-dash-btn, .pb-dash-btn * {
                    background: #bae6fd !important;
                    background-color: #bae6fd !important;
                    color: #0c4a6e !important;
                    font-weight: 700 !important;
                }
                .pb-dash-btn {
                    border: 1.5px solid #38bdf8 !important;
                    border-radius: 10px !important;
                }
                .pb-gh-link, .pb-gh-link * {
                    background: #e9d5ff !important;
                    background-color: #e9d5ff !important;
                    color: #4c1d95 !important;
                    font-weight: 700 !important;
                }
                .pb-gh-link {
                    border: 1.5px solid #a855f7 !important;
                    border-radius: 10px !important;
                }
                .pb-sl-link, .pb-sl-link * {
                    background: #fed7aa !important;
                    background-color: #fed7aa !important;
                    color: #7c2d12 !important;
                    font-weight: 700 !important;
                }
                .pb-sl-link {
                    border: 1.5px solid #fb923c !important;
                    border-radius: 10px !important;
                }
                .pb-rp-link, .pb-rp-link * {
                    background: #bbf7d0 !important;
                    background-color: #bbf7d0 !important;
                    color: #14532d !important;
                    font-weight: 700 !important;
                }
                .pb-rp-link {
                    border: 1.5px solid #4ade80 !important;
                    border-radius: 10px !important;
                }
                .pb-yt-link, .pb-yt-link * {
                    background: #fecdd3 !important;
                    background-color: #fecdd3 !important;
                    color: #881337 !important;
                    font-weight: 700 !important;
                }
                .pb-yt-link {
                    border: 1.5px solid #f43f5e !important;
                    border-radius: 10px !important;
                }
                .pb-li-link, .pb-li-link * {
                    background: #c7d2fe !important;
                    background-color: #c7d2fe !important;
                    color: #312e81 !important;
                    font-weight: 700 !important;
                }
                .pb-li-link {
                    border: 1.5px solid #6366f1 !important;
                    border-radius: 10px !important;
                }
                .pb-ds-link, .pb-ds-link * {
                    background: #fef08a !important;
                    background-color: #fef08a !important;
                    color: #713f12 !important;
                    font-weight: 700 !important;
                }
                .pb-ds-link {
                    border: 1.5px solid #eab308 !important;
                    border-radius: 10px !important;
                }
                .pb-gh-link.is-clicking {
                    outline: 3px solid #7e22ce !important;
                }
                #pb-click-feedback {
                    display: none;
                    margin-top: 0.55rem;
                    padding: 0.35rem 0.7rem;
                    border-radius: 8px;
                    font-size: 0.82rem;
                    font-weight: 700;
                    background: #f3e8ff;
                    color: #4c1d95;
                    border: 1px solid #c084fc;
                }
            `;

            function showClickFeedback(label) {
                let badge = doc.getElementById("pb-click-feedback");
                if (!badge) {
                    const shell = doc.querySelector(".nav-bar-shell");
                    if (!shell) return;
                    badge = doc.createElement("div");
                    badge.id = "pb-click-feedback";
                    shell.appendChild(badge);
                }
                badge.textContent = "Opening " + label + "...";
                badge.style.display = "inline-block";
                clearTimeout(win.__pbFeedbackTimer);
                win.__pbFeedbackTimer = setTimeout(() => {
                    badge.style.display = "none";
                }, 1800);
            }

            function openExternalNow(url) {
                if (!url) return;
                const opened = win.open(url, "_blank", "noopener,noreferrer");
                if (!opened) {
                    const tempLink = doc.createElement("a");
                    tempLink.href = url;
                    tempLink.target = "_blank";
                    tempLink.rel = "noopener noreferrer";
                    doc.body.appendChild(tempLink);
                    tempLink.click();
                    tempLink.remove();
                }
            }

            function bindPressEffect(el, label, url) {
                if (!el || el.dataset.pbBound === "1") return;
                el.dataset.pbBound = "1";
                el.classList.add("pb-nav-item");
                if (url) {
                    el.setAttribute("target", "_blank");
                    el.setAttribute("rel", "noopener noreferrer");
                }
                const animateClick = () => {
                    el.classList.add("is-clicking");
                    showClickFeedback(label);
                    setTimeout(() => el.classList.remove("is-clicking"), 260);
                };
                el.addEventListener("pointerdown", animateClick);
                el.addEventListener("click", (ev) => {
                    animateClick();
                    if (url) {
                        ev.preventDefault();
                        openExternalNow(url);
                    }
                });
            }

            function paintNavItems() {
                doc.querySelectorAll("button").forEach(btn => {
                    if ((btn.innerText || "").includes("Dashboard")) {
                        btn.classList.add("pb-dash-btn");
                        bindPressEffect(btn, "Dashboard", null);
                    }
                });
                doc.querySelectorAll("a[href]").forEach(a => {
                    const href = a.getAttribute("href") || "";
                    if (href.includes("github.com")) {
                        a.classList.add("pb-gh-link");
                        bindPressEffect(a, "GitHub", href);
                    } else if (href.includes("presentation")) {
                        a.classList.add("pb-sl-link");
                        bindPressEffect(a, "Slides", href);
                    } else if (href.includes("document")) {
                        a.classList.add("pb-rp-link");
                        bindPressEffect(a, "Report", href);
                    } else if (href.includes("youtu.be") || href.includes("youtube.com")) {
                        a.classList.add("pb-yt-link");
                        bindPressEffect(a, "YouTube", href);
                    } else if (href.includes("lnkd.in") || href.includes("linkedin.com")) {
                        a.classList.add("pb-li-link");
                        bindPressEffect(a, "LinkedIn", href);
                    } else if (href.includes("kaggle.com")) {
                        a.classList.add("pb-ds-link");
                        bindPressEffect(a, "Dataset", href);
                    }
                });
            }

            paintNavItems();
            setTimeout(paintNavItems, 150);
            setTimeout(paintNavItems, 500);
        })();
        </script>
        """,
        height=0,
    )


def render_project_b_workspace_navbar():
    st.markdown(
        '<div class="nav-bar-shell"><div class="nav-bar-title">Navigation Bar — Click to open Dashboard or Resources</div>',
        unsafe_allow_html=True,
    )
    col_back, col_gh, col_sl, col_rp, col_yt, col_li, col_ds = st.columns([1.2, 1, 1, 1, 1, 1, 1])

    with col_back:
        if st.button("← Dashboard", use_container_width=True, key="pb_ws_dash"):
            st.session_state.active_project = None
            st.session_state.project_b_opened = False
            st.rerun()

    with col_gh:
        st.link_button("GitHub", GITHUB_REPO_URL, use_container_width=True)

    with col_sl:
        st.link_button("Slides", SLIDES_URL, use_container_width=True)

    with col_rp:
        st.link_button("Report", REPORT_URL, use_container_width=True)

    with col_yt:
        st.link_button("YouTube", YOUTUBE_URL, use_container_width=True)

    with col_li:
        st.link_button("LinkedIn", LINKEDIN_URL, use_container_width=True)

    with col_ds:
        st.link_button("Dataset", DATASET_URL, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)
    _apply_workspace_navbar_colors()


def render_project_b():
    if not st.session_state.project_b_opened:
        if st.button("← Back to Dashboard"):
            st.session_state.active_project = None
            st.session_state.project_b_opened = False
            st.rerun()

        st.markdown(
            """
            <div class="soft-header">
                <h1>PROJECT B — Cloud Server / API Anomaly &amp; Cyber Traffic Forecasting</h1>
                <p>20-step chronological sequence modeling on UNSW-NB15 using <strong>Basic RNN</strong> and <strong>LSTM</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Open Anomaly & Cyber Traffic Workspace", type="primary"):
            st.session_state.project_b_opened = True
            st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="card-mint">
                <h4 style="margin-top:0;color:#134e4a;">What This App Does &amp; What You Get</h4>
                <p style="margin-bottom:0.5rem;">
                    Detects anomalous server/API traffic and forecasts cyber events over <strong>20-step chronological windows</strong> (<strong>39 features</strong>) on <strong>UNSW-NB15</strong> using <strong>LSTM</strong> and <strong>Basic RNN</strong>.
                </p>
                <ul style="margin-bottom:0;">
                    <li><strong>Model Performance Metrics:</strong> View LSTM accuracy (<code>88.37%</code>), F1-score (<code>0.9044</code>), ROC-AUC (<code>0.9674</code>), and comparison against Basic RNN (<code>~86.00%</code>).</li>
                    <li><strong>Interactive Window Inspector:</strong> Select any test window index to inspect attack probability, threshold alerts, and actual vs. predicted status.</li>
                    <li><strong>Custom Data Upload:</strong> Upload <code>.npz</code> or <code>.csv</code> files with automatic <code>20 × 39</code> window and feature alignment.</li>
                    <li><strong>Batch Predictions &amp; Charts:</strong> Inspect multi-window prediction tables and bar charts cleanly.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    render_project_b_workspace_navbar()

    st.markdown(
        """
        <div class="soft-header">
            <h1>PROJECT B — Cloud Server / API Anomaly &amp; Cyber Traffic Forecasting</h1>
            <p>20-step chronological sequence modeling on UNSW-NB15 using <strong>Basic RNN</strong> and <strong>LSTM</strong></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        lstm_model, default_X, default_y = load_assets()
    except Exception as e:
        st.error(f"Error loading model or sample data: {e}")
        st.stop()

    uploaded_file = st.file_uploader("Upload Data (.npz or .csv)", type=["npz", "csv"])
    try:
        if uploaded_file is not None:
            X_sample, y_sample, data_source = _parse_uploaded_file(uploaded_file, default_X, default_y)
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
        max_idx = max(0, len(X_sample) - 1)
        idx = st.slider("Choose Test Window Index", min_value=0, max_value=max_idx, value=0)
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
        chart_data = batch_df.set_index("Window")[["Attack_Prob"]]
        chart_data.index.name = None
        st.bar_chart(chart_data, color="#7c3aed")
    st.markdown("</div>", unsafe_allow_html=True)


if not st.session_state.logged_in:
    show_auth_screen()
elif st.session_state.active_project == "A":
    render_project_a()
elif st.session_state.active_project == "B":
    render_project_b()
else:
    show_dashboard()
