import json
import os
import numpy as np
import pandas as pd
import streamlit as st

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
        .pb-navbar {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 14px;
            padding: 0.6rem 1rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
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
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, "users_data.json")
DEFAULT_USERS = {"amna@demo.com": "12345"}


def _save_users(users_dict):
    clean_map = {}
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


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_user" not in st.session_state:
    st.session_state.current_user = ""
if "active_project" not in st.session_state:
    st.session_state.active_project = None
if "project_b_opened" not in st.session_state:
    st.session_state.project_b_opened = False
if "users" not in st.session_state:
    st.session_state
