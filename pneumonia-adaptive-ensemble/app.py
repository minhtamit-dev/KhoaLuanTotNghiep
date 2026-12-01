import os
import sys
import html
import torch

try:
    torch.classes.__path__ = []
except Exception:
    pass

import numpy as np
import pandas as pd
from PIL import Image
import cv2
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.models.factory import build_model
from src.explainability.gradcam import generate_gradcam_heatmap
from src.utils.database import log_diagnosis, log_physician_review, get_db_connection
from src.utils.auth import (
    ROLE_ADMIN,
    ROLE_DOCTOR,
    ROLE_LABELS,
    authenticate_user,
    delete_user_account,
    ensure_default_admin,
    get_user_by_session,
    list_all_users,
    logout_session,
    register_user,
    update_user_role,
)
from torchvision import transforms

st.set_page_config(
    page_title="PneuVision CAD | Hệ thống Chẩn đoán Viêm Phổi X-quang (CNTT-KLCN171)",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# UI/UX PRO MAX — CLINICAL RADIOLOGY PACS DESIGN SYSTEM
# Palette: Deep Slate PACS (#0B1120 / #131C31) + Clinical Sky (#0EA5E9 / #38BDF8)
# Typography: Be Vietnam Pro (UI, optimal Vietnamese diacritics) + JetBrains Mono
# ==============================================================================
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

    :root {
        --bg-canvas: #0B1120;
        --bg-surface: #131C31;
        --bg-elevated: #1A2642;
        --border-subtle: rgba(148, 163, 184, 0.14);
        --border-accent: rgba(56, 189, 248, 0.35);
        --text-primary: #F8FAFC;
        --text-secondary: #94A3B8;
        --text-muted: #64748B;
        --accent-sky: #0EA5E9;
        --accent-cyan: #38BDF8;
        --accent-indigo: #6366F1;
        --status-normal: #10B981;
        --status-danger: #F43F5E;
        --status-warn: #F59E0B;
    }

    html, body, [class*="css"] {
        font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1420px !important;
    }

    /* Top Workstation Header */
    .cad-hero {
        background: linear-gradient(135deg, rgba(19, 28, 49, 0.95) 0%, rgba(15, 23, 42, 0.92) 60%, rgba(14, 165, 233, 0.12) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.2rem;
        flex-wrap: wrap;
        box-shadow: 0 12px 32px -12px rgba(0, 0, 0, 0.55);
    }
    .cad-hero-left {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .cad-logo-box {
        width: 52px;
        height: 52px;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.22), rgba(99, 102, 241, 0.22));
        border: 1px solid rgba(56, 189, 248, 0.35);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .cad-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent-cyan);
        margin-bottom: 0.2rem;
    }
    .cad-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.25;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .cad-subtitle {
        font-size: 0.88rem;
        color: var(--text-secondary);
        margin-top: 0.2rem;
    }
    .cad-badges {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .cad-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        border: 1px solid var(--border-subtle);
        background: rgba(15, 23, 42, 0.75);
        color: #CBD5E1;
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
    }
    .cad-pill-live {
        border-color: rgba(16, 185, 129, 0.35);
        background: rgba(16, 185, 129, 0.10);
        color: #6EE7B7;
    }
    .cad-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 8px #10B981;
        display: inline-block;
    }

    /* Compact Clinical Advisory Strip */
    .advisory-strip {
        background: rgba(245, 158, 11, 0.07);
        border: 1px solid rgba(245, 158, 11, 0.24);
        border-left: 4px solid #F59E0B;
        border-radius: 10px;
        padding: 0.65rem 1rem;
        margin-bottom: 1.25rem;
        font-size: 0.83rem;
        color: #FDE68A;
        line-height: 1.5;
    }
    .advisory-strip b {
        color: #FBBF24;
    }

    /* Auth Showcase Left Panel */
    .showcase-card {
        background: linear-gradient(160deg, rgba(19, 28, 49, 0.96) 0%, rgba(15, 23, 42, 0.98) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 1.75rem;
        height: 100%;
    }
    .showcase-heading {
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
        line-height: 1.35;
    }
    .showcase-desc {
        font-size: 0.9rem;
        color: var(--text-secondary);
        line-height: 1.6;
        margin-bottom: 1.25rem;
    }
    .kpi-grid-3 {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.25rem;
    }
    .kpi-mini {
        background: rgba(11, 17, 32, 0.75);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.85rem 0.9rem;
    }
    .kpi-mini-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.2rem;
        font-weight: 700;
        color: var(--accent-cyan);
    }
    .kpi-mini-lbl {
        font-size: 0.76rem;
        color: var(--text-secondary);
        margin-top: 0.15rem;
    }
    .feature-list-item {
        display: flex;
        align-items: flex-start;
        gap: 0.65rem;
        margin-bottom: 0.7rem;
        font-size: 0.86rem;
        color: #CBD5E1;
    }
    .feature-check {
        color: #38BDF8;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .team-footer {
        margin-top: 1.25rem;
        padding-top: 1rem;
        border-top: 1px solid var(--border-subtle);
        font-size: 0.8rem;
        color: var(--text-secondary);
        line-height: 1.6;
    }

    /* Sidebar User Profile Card */
    .user-profile-card {
        background: linear-gradient(145deg, rgba(26, 38, 66, 0.85), rgba(19, 28, 49, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 0.95rem 1rem;
        margin-bottom: 0.65rem;
        display: flex;
        align-items: center;
        gap: 0.8rem;
    }
    .user-avatar {
        width: 42px;
        height: 42px;
        border-radius: 11px;
        background: linear-gradient(135deg, #0EA5E9, #6366F1);
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.95rem;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        letter-spacing: 0.03em;
    }
    .user-meta-name {
        font-size: 0.92rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
    }
    .user-meta-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        color: #94A3B8;
        margin-top: 0.15rem;
        word-break: break-all;
    }
    .role-badge {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-top: 0.35rem;
    }
    .role-badge-admin {
        background: rgba(99, 102, 241, 0.18);
        border: 1px solid rgba(129, 140, 248, 0.45);
        color: #A5B4FC;
    }
    .role-badge-doctor {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(52, 211, 153, 0.40);
        color: #6EE7B7;
    }

    /* Diagnostic Verdict Cards */
    .verdict-card {
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid var(--border-subtle);
    }
    .verdict-pneumonia {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.14) 0%, rgba(19, 28, 49, 0.95) 100%);
        border-color: rgba(244, 63, 94, 0.40);
        border-left: 5px solid #F43F5E;
    }
    .verdict-normal {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(19, 28, 49, 0.95) 100%);
        border-color: rgba(16, 185, 129, 0.40);
        border-left: 5px solid #10B981;
    }
    .verdict-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.35rem;
    }
    .verdict-heading {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        line-height: 1.25;
    }
    .verdict-metrics {
        display: flex;
        gap: 1.4rem;
        flex-wrap: wrap;
        font-size: 0.86rem;
        color: #CBD5E1;
        margin-top: 0.5rem;
    }
    .mono-val {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
    }

    /* Custom Confidence Gauge */
    .gauge-wrap {
        background: rgba(11, 17, 32, 0.85);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 1rem;
    }
    .gauge-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-bottom: 0.45rem;
    }
    .gauge-track {
        position: relative;
        height: 12px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.16);
        overflow: visible;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.35s ease;
    }
    .gauge-marker {
        position: absolute;
        top: -4px;
        width: 3px;
        height: 20px;
        background: #F8FAFC;
        border-radius: 2px;
        box-shadow: 0 0 6px rgba(255,255,255,0.8);
    }

    /* Backbone Member Cards */
    .member-card {
        background: rgba(19, 28, 49, 0.85);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.5rem;
    }
    .member-arch {
        font-size: 0.75rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-family: 'JetBrains Mono', monospace;
    }
    .member-name {
        font-size: 0.95rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0.15rem 0 0.4rem 0;
    }
    .member-prob {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.15rem;
        font-weight: 700;
    }

    /* Section Header */
    .section-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 0.4rem 0 0.9rem 0;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid var(--border-subtle);
    }
    .section-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
    }
    .section-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        background: rgba(14, 165, 233, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
        color: #38BDF8;
    }

    /* Benchmark Stat Cards */
    .stat-card {
        background: linear-gradient(145deg, rgba(19, 28, 49, 0.95), rgba(15, 23, 42, 0.95));
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        margin-bottom: 0.8rem;
    }
    .stat-label {
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-bottom: 0.25rem;
    }
    .stat-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.4rem;
        font-weight: 700;
        color: #38BDF8;
    }
    .stat-note {
        font-size: 0.74rem;
        color: #6EE7B7;
        margin-top: 0.2rem;
    }

    /* Tabs & Form Inputs Refinement */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.6rem 1rem !important;
    }

    /* Hide Streamlit's floating "Press Enter to submit form" overlay that collides with placeholders */
    [data-testid="InputInstructions"] {
        display: none !important;
    }

    div[data-baseweb="input"] > div {
        min-height: 42px;
        border-radius: 10px !important;
    }

    div[data-baseweb="input"] input:focus::placeholder {
        opacity: 0.3;
        transition: opacity 0.15s ease;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_single_model(name, rel_path, device):
    full_path = os.path.join(BASE_DIR, rel_path)
    if os.path.exists(full_path) and os.path.getsize(full_path) > 0:
        try:
            model = build_model(name, num_classes=2, pretrained=False).to(device)
            model.load_state_dict(torch.load(full_path, map_location=device, weights_only=True))
            model.eval()
            return model, True
        except Exception:
            pass

    try:
        model = build_model(name, num_classes=2, pretrained=True).to(device)
        model.eval()
        return model, False
    except Exception:
        return None, False


@st.cache_resource(show_spinner=False)
def load_all_models():
    device = get_device()
    checkpoint_paths = {
        "EfficientNet-B4": "models/efficientnet_b4/best.pt",
        "ViT-B/16": "models/vit_b16/best.pt",
        "ResNet50": "models/resnet50/best.pt",
    }
    models = {}
    ckpt_status = {}
    for name, path in checkpoint_paths.items():
        m, is_trained = load_single_model(name, path, device)
        if m is not None:
            models[name] = m
            ckpt_status[name] = is_trained
    return models, ckpt_status, device


def transform_image(pil_img):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(pil_img).unsqueeze(0)


def predict_probabilities(_models_dict, _img_tensor):
    probs = {}
    with torch.no_grad():
        for name, model in _models_dict.items():
            outputs = model(_img_tensor)
            prob_pneu = torch.softmax(outputs, dim=1)[0, 1].item()
            probs[name] = prob_pneu
    return probs


def get_initials(full_name: str) -> str:
    parts = [p for p in (full_name or "").strip().split() if p]
    if not parts:
        return "BS"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def find_sample_xrays():
    """Tìm 1 ảnh Normal và 1 ảnh Pneumonia mẫu trong tập test (nếu có) để tiện demo nhanh."""
    samples = {}
    test_root = os.path.join(BASE_DIR, "data", "chest_xray", "test")
    for key, folder in [("normal", "NORMAL"), ("pneumonia", "PNEUMONIA")]:
        d = os.path.join(test_root, folder)
        if os.path.isdir(d):
            files = sorted(
                [f for f in os.listdir(d) if f.lower().endswith((".jpeg", ".jpg", ".png"))]
            )
            if files:
                samples[key] = os.path.join(d, files[0])
    return samples


def restore_active_session():
    """FR2 & RBAC: Duy trì phiên làm việc và đồng bộ vai trò (role) mới nhất từ SQLite."""
    ensure_default_admin()
    cached = st.session_state.get("auth_user")
    token = st.query_params.get("session") or (cached.get("session_token") if cached else None)
    if token:
        user = get_user_by_session(token)
        if user is not None:
            st.session_state["auth_user"] = user
            if st.query_params.get("session") != token:
                st.query_params["session"] = token
            return user
        else:
            st.session_state.pop("auth_user", None)
            st.query_params.clear()
    return None


def render_top_header(device):
    svg_icon = """
    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 3v9"/>
        <path d="M12 8c-2.5 0-4.5 1.5-5.5 4-1.2 3-1.5 6.5-1.5 8 0 1.1.9 2 2 2 2 0 3.5-1 4-3v-7"/>
        <path d="M12 8c2.5 0 4.5 1.5 5.5 4 1.2 3 1.5 6.5 1.5 8 0 1.1-.9 2-2 2-2 0-3.5-1-4-3v-7"/>
    </svg>
    """
    st.markdown(
        f"""
    <div class="cad-hero">
        <div class="cad-hero-left">
            <div class="cad-logo-box">{svg_icon}</div>
            <div>
                <div class="cad-eyebrow">PNEUVISION CAD WORKSTATION • CNTT-KLCN171</div>
                <h1 class="cad-title">Hệ thống Chẩn đoán Viêm Phổi X-quang Ngực (CNN – ViT Ensemble)</h1>
                <div class="cad-subtitle">Trường Đại học Công Thương TP.HCM (HUIT) • Khoa Công nghệ Thông tin</div>
            </div>
        </div>
    </div>
    <div class="advisory-strip">
        <b>KHUYẾN CÁO Y KHOA (CLINICAL DECISION SUPPORT):</b> Hệ thống đóng vai trò hỗ trợ sàng lọc hình ảnh học (CAD) phục vụ nghiên cứu,
        <b>không thay thế</b> kết luận chẩn đoán lâm sàng của Bác sĩ chuyên khoa Chẩn đoán hình ảnh. Ảnh X-quang xử lý tạm thời trên RAM và ẩn danh hóa mã bệnh nhân.
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_auth_screen():
    """Giao diện Split-Portal hiện đại cho FR1 (Đăng ký) và FR2 (Đăng nhập)."""
    col_info, col_auth = st.columns([1.15, 1], gap="large")

    with col_info:
        st.markdown(
            """
        <div class="showcase-card">
            <div class="cad-eyebrow">KIẾN TRÚC ĐA MÔ HÌNH HỌC SÂU</div>
            <div class="showcase-heading">Kết hợp CNN Cục bộ &amp; Vision Transformer Toàn cục</div>
            <div class="showcase-desc">
                Giải pháp tích hợp sức mạnh trích xuất viền thâm nhiễm phế nang của <b>EfficientNet-B4 / ResNet50</b>
                với cơ chế Self-Attention toàn trường phổi từ <b>ViT-B/16</b>, đi kèm giải thích trực quan Grad-CAM &amp; Patch Attention.
            </div>
            <div class="kpi-grid-3">
                <div class="kpi-mini">
                    <div class="kpi-mini-val">0.9722</div>
                    <div class="kpi-mini-lbl">Peak ROC-AUC</div>
                </div>
                <div class="kpi-mini">
                    <div class="kpi-mini-val">99.74%</div>
                    <div class="kpi-mini-lbl">Độ nhạy (Sensitivity)</div>
                </div>
                <div class="kpi-mini">
                    <div class="kpi-mini-val">87.34%</div>
                    <div class="kpi-mini-lbl">Accuracy (Youden)</div>
                </div>
            </div>
            <div class="feature-list-item">
                <span class="feature-check">01</span>
                <span><b>Patient-Aware Split:</b> Chống rò rỉ dữ liệu bệnh nhân giữa tập Train và Validation (837 ảnh độc lập).</span>
            </div>
            <div class="feature-list-item">
                <span class="feature-check">02</span>
                <span><b>Đa chiến lược biểu quyết:</b> Soft Voting, Weighted Soft Voting, Hard Voting và Tri-Model Ensemble.</span>
            </div>
            <div class="feature-list-item">
                <span class="feature-check">03</span>
                <span><b>Bảo mật xác thực y tế:</b> Mật khẩu băm <code>PBKDF2-HMAC-SHA256</code> (200.000 vòng) &amp; duy trì phiên làm việc an toàn.</span>
            </div>
            <div class="team-footer">
                <b>Giảng viên hướng dẫn:</b> TS. Phùng Thế Bảo<br/>
                <b>Nhóm thực hiện:</b> Nguyễn Gia Khang (Nhóm trưởng) • Phan Minh Tâm • Trịnh Minh Hiếu
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col_auth:
        with st.container(border=True):
            st.markdown("#### Cổng Xác thực Người dùng")
            st.caption("Đăng nhập bằng tài khoản hiện có hoặc tạo tài khoản mới để truy cập trạm chẩn đoán.")

            tab_login, tab_register = st.tabs(["Đăng nhập", "Đăng ký tài khoản"])

            with tab_login:
                default_user = st.session_state.get("prefill_username", "")
                with st.form("login_form", clear_on_submit=False):
                    login_username = st.text_input(
                        "Tên đăng nhập",
                        value=default_user,
                        placeholder="Nhập tên đăng nhập (ví dụ: bacsi_khang)",
                    )
                    login_password = st.text_input(
                        "Mật khẩu",
                        type="password",
                        placeholder="Nhập mật khẩu của bạn",
                    )
                    login_submitted = st.form_submit_button(
                        "Đăng nhập vào Trạm Chẩn đoán",
                        type="primary",
                        use_container_width=True,
                    )

                st.caption(
                    "Phân quyền hệ thống: Tài khoản tự đăng ký được cấp quyền **Bác sĩ**. "
                    "Tài khoản **Admin** mặc định: `admin` / `Admin@123`."
                )

                if login_submitted:
                    ok, msg, user_info = authenticate_user(login_username, login_password)
                    if ok and user_info is not None:
                        st.session_state["auth_user"] = user_info
                        st.session_state.pop("prefill_username", None)
                        st.query_params["session"] = user_info["session_token"]
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            with tab_register:
                with st.form("register_form", clear_on_submit=False):
                    c_u1, c_u2 = st.columns(2)
                    with c_u1:
                        reg_username = st.text_input(
                            "Tên đăng nhập *",
                            placeholder="bacsi_khang",
                            help="Từ 3–30 ký tự, chỉ gồm chữ cái không dấu, chữ số hoặc dấu gạch dưới (_).",
                        )
                    with c_u2:
                        reg_fullname = st.text_input(
                            "Họ và tên *",
                            placeholder="Nguyễn Gia Khang",
                            help="Nhập họ và tên đầy đủ (2–100 ký tự).",
                        )
                    reg_email = st.text_input(
                        "Địa chỉ Email *",
                        placeholder="bacsi@huit.edu.vn",
                    )
                    c_p1, c_p2 = st.columns(2)
                    with c_p1:
                        reg_password = st.text_input(
                            "Mật khẩu *",
                            type="password",
                            placeholder="Tối thiểu 6 ký tự",
                            help="Mật khẩu phải có độ dài từ 6 ký tự trở lên.",
                        )
                    with c_p2:
                        reg_confirm = st.text_input(
                            "Xác nhận mật khẩu *",
                            type="password",
                            placeholder="Nhập lại mật khẩu",
                        )
                    reg_submitted = st.form_submit_button(
                        "Tạo Tài khoản Mới",
                        type="primary",
                        use_container_width=True,
                    )

                if reg_submitted:
                    ok, msg, created_user = register_user(
                        username=reg_username,
                        full_name=reg_fullname,
                        email=reg_email,
                        password=reg_password,
                        confirm_password=reg_confirm,
                    )
                    if ok and created_user is not None:
                        st.session_state["prefill_username"] = created_user["username"]
                        st.success(f"{msg} Chuyển sang tab **Đăng nhập** để truy cập ngay.")
                    else:
                        st.error(f"Kiểm tra lại thông tin đăng ký:\n\n{msg}")


def main():
    device = get_device()
    render_top_header(device)

    current_user = restore_active_session()

    if current_user is None:
        with st.sidebar:
            st.markdown("#### Trạng thái Truy cập")
            st.info("Vui lòng đăng nhập hoặc đăng ký tài khoản ở màn hình chính để mở khóa công cụ chẩn đoán.")
            st.divider()
            st.caption("Mã đề tài: **CNTT-KLCN171**  \nGVHD: **TS. Phùng Thế Bảo**  \nĐơn vị: **Khoa CNTT - HUIT**")
        render_auth_screen()
        return

    models, ckpt_status, device = load_all_models()
    trained_count = sum(1 for v in ckpt_status.values() if v)
    is_admin = current_user.get("role") == ROLE_ADMIN

    # ================= SIDEBAR CONTROL PANEL =================
    with st.sidebar:
        initials = html.escape(get_initials(current_user["full_name"]))
        safe_fullname = html.escape(current_user["full_name"])
        safe_username = html.escape(current_user["username"])
        safe_email = html.escape(current_user["email"])
        role_cls = "role-badge role-badge-admin" if is_admin else "role-badge role-badge-doctor"
        role_text = "ADMIN • QUẢN TRỊ VIÊN" if is_admin else "DOCTOR • BÁC SĨ"

        st.markdown(
            f"""
        <div class="user-profile-card">
            <div class="user-avatar">{initials}</div>
            <div>
                <div class="user-meta-name">{safe_fullname}</div>
                <div class="user-meta-sub">@{safe_username} • {safe_email}</div>
                <span class="{role_cls}">{role_text}</span>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.button("Đăng xuất phiên làm việc", use_container_width=True):
            logout_session(current_user.get("session_token"))
            st.session_state.pop("auth_user", None)
            st.query_params.clear()
            st.rerun()

        st.divider()
        st.markdown("#### Cấu hình Mô hình AI")

        model_option = st.selectbox(
            "Chiến lược Chẩn đoán:",
            [
                "Fixed Soft Voting (EffNet-B4 + ViT-B/16)",
                "Weighted Soft Voting (Val-weighted)",
                "Fixed Hard Voting (EffNet-B4 + ViT-B/16)",
                "Ensemble Cải tiến (ResNet50 + ViT-B/16)",
                "Tri-Model Ensemble (EffNet + ViT + ResNet50)",
                "EfficientNet-B4 (CNN Đơn lẻ)",
                "ViT-B/16 (Vision Transformer Đơn lẻ)",
                "ResNet50 (CNN Baseline)",
            ],
        )

        threshold = st.slider(
            "Ngưỡng quyết định Pneumonia (Threshold):",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        if threshold < 0.45:
            th_mode = "Chế độ Tầm soát (Ưu tiên Độ nhạy / Recall cao)"
        elif threshold <= 0.55:
            th_mode = "Chế độ Cân bằng Tiêu chuẩn (Default 0.50)"
        else:
            th_mode = "Chế độ Đặc hiệu cao (Giảm dương tính giả / Youden ~0.61)"
        st.caption(f"Thiết lập hiện tại: **{th_mode}**")

        if is_admin:
            st.divider()
            st.markdown("#### Trạng thái Trọng số (Admin)")
            st.caption(f"Đã nạp **{trained_count}/{len(ckpt_status)}** checkpoint huấn luyện (`best.pt`).")
            for m_name, ok_ckpt in ckpt_status.items():
                badge = "Trained (.pt)" if ok_ckpt else "ImageNet Fallback"
                st.caption(f"• **{m_name}**: `{badge}`")

    # ================= MAIN CLINICAL & ADMIN TABS (RBAC) =================
    if is_admin:
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "Chẩn đoán & Giải thích AI",
                "Đánh giá Chuyên môn Bác sĩ",
                "Thực nghiệm & Thống kê 95% CI",
                "Kiến trúc Bảo mật & CSDL",
                "Quản trị & Phân quyền",
            ]
        )
        tab_my_history = None
    else:
        tab1, tab2, tab_my_history = st.tabs(
            [
                "Chẩn đoán & Giải thích AI",
                "Đánh giá Chuyên môn Bác sĩ",
                "Lịch sử Chẩn đoán Của Tôi",
            ]
        )
        tab3 = tab4 = tab5 = None

    # ---------------- TAB 1: DIAGNOSIS & GRAD-CAM ----------------
    with tab1:
        st.markdown(
            """
        <div class="section-header">
            <h3 class="section-title">Tiếp nhận Ảnh X-quang Ngực &amp; Phân tích Đa Mô hình</h3>
            <span class="section-badge">FR3 • PNG / JPG / JPEG</span>
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            col_up1, col_up2 = st.columns([2.1, 1], gap="medium")
            with col_up1:
                uploaded_file = st.file_uploader(
                    "Tải lên ảnh X-quang ngực thẳng (Chest X-Ray PA/AP):",
                    type=["png", "jpg", "jpeg"],
                )
            with col_up2:
                patient_code = st.text_input(
                    "Mã hồ sơ bệnh nhân (tự động ẩn danh):",
                    value="CXR_PATIENT_001",
                )
                samples = find_sample_xrays()
                if samples:
                    st.caption("Hoặc nạp nhanh ảnh mẫu từ Test Set:")
                    sc1, sc2 = st.columns(2)
                    with sc1:
                        if "normal" in samples and st.button("Mẫu Normal", use_container_width=True):
                            st.session_state["demo_sample_path"] = samples["normal"]
                    with sc2:
                        if "pneumonia" in samples and st.button("Mẫu Viêm phổi", use_container_width=True):
                            st.session_state["demo_sample_path"] = samples["pneumonia"]

        active_img = None
        img_source_label = ""
        if uploaded_file is not None:
            active_img = Image.open(uploaded_file).convert("RGB")
            img_source_label = f"Tệp tải lên: {uploaded_file.name}"
            st.session_state.pop("demo_sample_path", None)
        elif st.session_state.get("demo_sample_path") and os.path.exists(st.session_state["demo_sample_path"]):
            sample_p = st.session_state["demo_sample_path"]
            active_img = Image.open(sample_p).convert("RGB")
            img_source_label = f"Ảnh mẫu Test Set: {os.path.basename(sample_p)}"

        if active_img is None:
            st.info(
                "Chưa có ảnh đầu vào. Hãy kéo thả tệp ảnh X-quang (`.png`, `.jpg`, `.jpeg`) ở khung phía trên hoặc chọn **Mẫu Normal / Mẫu Viêm phổi** để bắt đầu phân tích."
            )
        else:
            col_img, col_res = st.columns([1, 1.35], gap="large")

            with col_img:
                with st.container(border=True):
                    st.markdown("**Khung quan sát X-quang (PACS Viewport)**")
                    st.image(active_img, caption=img_source_label, use_container_width=True)
                    w_px, h_px = active_img.size
                    st.caption(
                        f"Kích thước gốc: `{w_px} × {h_px} px` • Chuẩn hóa đầu vào: `224 × 224 RGB`"
                    )

            with col_res:
                with st.spinner("Đang suy luận trên các mô hình CNN và Vision Transformer..."):
                    img_tensor = transform_image(active_img).to(device)
                    probs_dict = predict_probabilities(models, img_tensor)

                    p_eff = probs_dict.get("EfficientNet-B4", 0.5)
                    p_vit = probs_dict.get("ViT-B/16", 0.5)
                    p_res = probs_dict.get("ResNet50", 0.5)

                    if "Soft Voting (EffNet-B4 + ViT-B/16)" in model_option:
                        final_prob = (p_eff + p_vit) / 2.0
                    elif "Weighted Soft" in model_option:
                        final_prob = 0.48 * p_eff + 0.52 * p_vit
                    elif "Hard Voting" in model_option:
                        pred1 = 1.0 if p_eff >= threshold else 0.0
                        pred2 = 1.0 if p_vit >= threshold else 0.0
                        final_prob = (pred1 + pred2) / 2.0
                    elif "ResNet50 + ViT" in model_option:
                        final_prob = (p_res + p_vit) / 2.0
                    elif "Tri-Model" in model_option:
                        final_prob = (p_eff + p_vit + p_res) / 3.0
                    elif "EfficientNet" in model_option:
                        final_prob = p_eff
                    elif "ViT" in model_option:
                        final_prob = p_vit
                    else:
                        final_prob = p_res

                    is_pneumonia = final_prob >= threshold
                    pos_votes = sum(1 for p in (p_eff, p_vit, p_res) if p >= threshold)
                    consensus_text = (
                        f"Đồng thuận {pos_votes}/3 mô hình dương tính"
                        if is_pneumonia
                        else f"Đồng thuận {3 - pos_votes}/3 mô hình âm tính"
                    )

                    if is_pneumonia:
                        verdict_cls = "verdict-card verdict-pneumonia"
                        tag_color = "#FDA4AF"
                        head_color = "#FB7185"
                        tag_text = "CẢNH BÁO TỔN THƯƠNG THÂM NHIỄM PHỔI"
                        head_text = "KẾT QUẢ: PHÁT HIỆN VIÊM PHỔI (PNEUMONIA)"
                        conf_val = final_prob * 100
                        conf_lbl = "Xác suất Viêm phổi"
                        bar_grad = "linear-gradient(90deg, #F59E0B 0%, #F43F5E 100%)"
                    else:
                        verdict_cls = "verdict-card verdict-normal"
                        tag_color = "#6EE7B7"
                        head_color = "#34D399"
                        tag_text = "KHÔNG GHI NHẬN BẤT THƯỜNG ĐIỂN HÌNH"
                        head_text = "KẾT QUẢ: PHỔI BÌNH THƯỜNG (NORMAL)"
                        conf_val = (1.0 - final_prob) * 100
                        conf_lbl = "Độ tin cậy Bình thường"
                        bar_grad = "linear-gradient(90deg, #10B981 0%, #38BDF8 100%)"

                    pct_pneu = float(np.clip(final_prob * 100.0, 0.0, 100.0))
                    pct_thresh = float(np.clip(threshold * 100.0, 0.0, 100.0))

                    st.markdown(
                        f"""
                    <div class="{verdict_cls}">
                        <div class="verdict-tag" style="color:{tag_color};">{tag_text}</div>
                        <h3 class="verdict-heading" style="color:{head_color};">{head_text}</h3>
                        <div class="verdict-metrics">
                            <span>{conf_lbl}: <b class="mono-val" style="color:#F8FAFC;">{conf_val:.2f}%</b></span>
                            <span>Ngưỡng cắt: <b class="mono-val">{threshold:.2f}</b></span>
                            <span>Biểu quyết: <b>{consensus_text}</b></span>
                        </div>
                    </div>

                    <div class="gauge-wrap">
                        <div class="gauge-labels">
                            <span>Normal (0%)</span>
                            <span>Xác suất Pneumonia tổng hợp: <b class="mono-val" style="color:#F8FAFC;">{pct_pneu:.2f}%</b> (Vạch trắng = Ngưỡng {pct_thresh:.0f}%)</span>
                            <span>Pneumonia (100%)</span>
                        </div>
                        <div class="gauge-track">
                            <div class="gauge-fill" style="width:{pct_pneu:.2f}%; background:{bar_grad};"></div>
                            <div class="gauge-marker" style="left:calc({pct_thresh:.2f}% - 1.5px);"></div>
                        </div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

                    # Ghi log SQLite kèm user_id (chỉ ghi lại khi ảnh hoặc cấu hình thay đổi)
                    diag_sig = f"{img_source_label}|{patient_code}|{model_option}|{threshold:.2f}|{final_prob:.5f}"
                    if st.session_state.get("last_diag_sig") != diag_sig:
                        current_diag_id = log_diagnosis(
                            anonymized_code=patient_code,
                            model_name=model_option,
                            prob=final_prob,
                            prediction="PNEUMONIA" if is_pneumonia else "NORMAL",
                            threshold=threshold,
                            user_id=current_user["id"],
                        )
                        st.session_state["last_diagnosis_id"] = current_diag_id
                        st.session_state["last_diag_sig"] = diag_sig

                    st.markdown("**Xác suất thành phần từ 3 kiến trúc Backbone:**")
                    mc1, mc2, mc3 = st.columns(3)
                    member_specs = [
                        (mc1, "CNN • Local Features", "EfficientNet-B4", p_eff),
                        (mc2, "Transformer • Self-Attention", "ViT-B/16", p_vit),
                        (mc3, "CNN • Residual Baseline", "ResNet50", p_res),
                    ]
                    for col_m, arch_tag, m_title, m_p in member_specs:
                        is_pos_m = m_p >= threshold
                        p_color = "#FB7185" if is_pos_m else "#34D399"
                        lbl_m = "Pneumonia" if is_pos_m else "Normal"
                        with col_m:
                            st.markdown(
                                f"""
                            <div class="member-card">
                                <div class="member-arch">{arch_tag}</div>
                                <div class="member-name">{m_title}</div>
                                <div class="member-prob" style="color:{p_color};">{m_p*100:.2f}%</div>
                                <div style="font-size:0.76rem; color:#94A3B8; margin-top:0.2rem;">Nhãn: <b style="color:{p_color};">{lbl_m}</b></div>
                            </div>
                            """,
                                unsafe_allow_html=True,
                            )

            # ---------------- EXPLAINABILITY SECTION ----------------
            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
            st.markdown(
                """
            <div class="section-header">
                <h3 class="section-title">Giải thích Quyết định Lâm sàng (Grad-CAM &amp; ViT Patch Attention)</h3>
                <span class="section-badge">Explainable AI (XAI)</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

            explain_choice = st.radio(
                "Chế độ trích xuất bản đồ vùng tổn thương:",
                [
                    "So sánh song song CNN (EfficientNet-B4) và Transformer (ViT-B/16)",
                    "EfficientNet-B4 (CNN Grad-CAM)",
                    "ViT-B/16 (Patch Attention Grad-CAM)",
                    "ResNet50 (CNN Grad-CAM)",
                ],
                horizontal=True,
            )

            with st.spinner("Đang tái tạo bản đồ nhiệt vùng chú ý..."):
                img_tensor_cam = transform_image(active_img).to(device)
                orig_np = np.array(active_img.resize((224, 224))) / 255.0

                def get_overlay(model_inst):
                    heatmap_np = generate_gradcam_heatmap(model_inst, img_tensor_cam)
                    cam_colored = cv2.applyColorMap(np.uint8(255 * heatmap_np), cv2.COLORMAP_JET)
                    cam_colored = cv2.cvtColor(cam_colored, cv2.COLOR_BGR2RGB) / 255.0
                    overlay = 0.6 * orig_np + 0.4 * cam_colored
                    return heatmap_np, np.clip(overlay, 0, 1)

                with st.container(border=True):
                    if "So sánh song song" in explain_choice:
                        m1 = models.get("EfficientNet-B4")
                        m2 = models.get("ViT-B/16")
                        col_x0, col_x1, col_x2 = st.columns(3)
                        with col_x0:
                            st.image(orig_np, caption="Ảnh X-quang chuẩn hóa (224×224)", use_container_width=True)
                        with col_x1:
                            if m1 is not None:
                                _, ov1 = get_overlay(m1)
                                st.image(
                                    ov1,
                                    caption="EfficientNet-B4 Grad-CAM (Đặc trưng cục bộ)",
                                    use_container_width=True,
                                )
                        with col_x2:
                            if m2 is not None:
                                _, ov2 = get_overlay(m2)
                                st.image(
                                    ov2,
                                    caption="ViT-B/16 Attention (Ngữ cảnh toàn cục 14×14 patches)",
                                    use_container_width=True,
                                )
                    else:
                        target_m_name = (
                            "EfficientNet-B4"
                            if "EfficientNet" in explain_choice
                            else ("ViT-B/16" if "ViT" in explain_choice else "ResNet50")
                        )
                        cam_model = models.get(target_m_name)
                        if cam_model is not None:
                            heatmap_np, overlay = get_overlay(cam_model)
                            cam_jet = cv2.cvtColor(
                                cv2.applyColorMap(np.uint8(255 * heatmap_np), cv2.COLORMAP_JET),
                                cv2.COLOR_BGR2RGB,
                            )
                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.image(orig_np, caption="Ảnh X-quang chuẩn hóa (224×224)", use_container_width=True)
                            with c2:
                                st.image(cam_jet, caption=f"Phổ nhiệt kích hoạt ({target_m_name})", use_container_width=True)
                            with c3:
                                st.image(
                                    overlay,
                                    caption=f"Chồng phủ vùng nghi ngờ tổn thương ({target_m_name})",
                                    use_container_width=True,
                                )

    # ---------------- TAB 2: PHYSICIAN REVIEW ----------------
    with tab2:
        st.markdown(
            """
        <div class="section-header">
            <h3 class="section-title">Biểu mẫu Hội chẩn &amp; Đánh giá Định tính từ Bác sĩ</h3>
            <span class="section-badge">Human-in-the-Loop</span>
        </div>
        """,
            unsafe_allow_html=True,
        )

        col_form, col_hist = st.columns([1.05, 1.25], gap="large")
        with col_form:
            with st.container(border=True):
                st.markdown("#### Ghi nhận Ý kiến Chuyên khoa")
                with st.form("doctor_review_form"):
                    doc_name = st.text_input(
                        "Họ tên Bác sĩ / Chuyên gia:",
                        value=current_user["full_name"],
                    )
                    hospital = st.text_input(
                        "Đơn vị / Khoa công tác:",
                        value="Khoa Chẩn đoán hình ảnh - BV Đa khoa",
                    )
                    agreement = st.selectbox(
                        "Mức độ đồng thuận với kết quả AI:",
                        [
                            "Hoàn toàn đồng ý",
                            "Đồng ý có cân nhắc",
                            "Không đồng ý",
                            "Cần làm thêm xét nghiệm CT/RT-PCR",
                        ],
                    )
                    rc1, rc2 = st.columns(2)
                    with rc1:
                        overall_rating = st.slider("Độ chính xác chẩn đoán (1–5):", 1, 5, 4)
                    with rc2:
                        gradcam_rating = st.slider("Độ khớp vùng nhiệt Grad-CAM (1–5):", 1, 5, 4)
                    notes = st.text_area(
                        "Nhận xét lâm sàng chi tiết:",
                        value="Vùng nhiệt tập trung tốt ở thùy dưới phổi hai bên, mô hình ViT thể hiện vùng chú ý bao quát tốt.",
                    )
                    submitted = st.form_submit_button(
                        "Lưu Đánh giá vào CSDL Y tế",
                        type="primary",
                        use_container_width=True,
                    )
                    if submitted:
                        last_id = st.session_state.get("last_diagnosis_id")
                        if last_id is None:
                            last_id = log_diagnosis(
                                anonymized_code="CXR_DEMO_REVIEW",
                                model_name=model_option,
                                prob=0.5,
                                prediction="NORMAL",
                                threshold=threshold,
                                user_id=current_user["id"],
                            )
                            st.session_state["last_diagnosis_id"] = last_id
                        ok = log_physician_review(
                            last_id, doc_name, hospital, agreement, overall_rating, gradcam_rating, notes
                        )
                        if ok:
                            st.success("Đã lưu đánh giá chuyên môn vào SQLite thành công!")
                        else:
                            st.error("Không thể lưu đánh giá. Vui lòng kiểm tra kết nối dữ liệu.")

        with col_hist:
            with st.container(border=True):
                st.markdown("#### Lịch sử Đánh giá Gần nhất")
                conn = get_db_connection()
                try:
                    reviews_df = pd.read_sql_query(
                        """
                        SELECT id AS "Mã", physician_name AS "Bác sĩ", hospital_or_dept AS "Đơn vị",
                               agreement_status AS "Đồng thuận", rating AS "Điểm AI",
                               gradcam_fidelity_rating AS "Điểm XAI", clinical_notes AS "Ghi chú",
                               reviewed_at AS "Thời gian"
                        FROM physician_reviews
                        ORDER BY id DESC LIMIT 12
                        """,
                        conn,
                    )
                    if not reviews_df.empty:
                        m_r1, m_r2, m_r3 = st.columns(3)
                        m_r1.metric("Tổng lượt đánh giá", len(reviews_df))
                        m_r2.metric("Điểm AI trung bình", f"{reviews_df['Điểm AI'].mean():.2f} / 5")
                        m_r3.metric("Điểm Grad-CAM TB", f"{reviews_df['Điểm XAI'].mean():.2f} / 5")
                        st.dataframe(reviews_df, hide_index=True, use_container_width=True)
                    else:
                        st.info("Chưa có nhận xét nào trong cơ sở dữ liệu.")
                except Exception as e:
                    st.caption(f"Chưa có dữ liệu đánh giá: {e}")
                finally:
                    conn.close()

    # ---------------- DOCTOR PERSONAL HISTORY TAB ----------------
    if tab_my_history is not None:
        with tab_my_history:
            st.markdown(
                """
            <div class="section-header">
                <h3 class="section-title">Lịch sử Ca Chẩn đoán Đã Thực hiện</h3>
                <span class="section-badge">Hồ sơ Bác sĩ</span>
            </div>
            """,
                unsafe_allow_html=True,
            )
            conn = get_db_connection()
            try:
                my_diags_df = pd.read_sql_query(
                    """
                    SELECT d.id AS "Mã Ca",
                           p.anonymized_code AS "Mã Bệnh nhân",
                           d.model_name AS "Mô hình AI",
                           ROUND(d.pneumonia_probability * 100, 2) || '%' AS "Xác suất Pneumonia",
                           d.prediction AS "Kết luận AI",
                           d.classification_threshold AS "Ngưỡng",
                           d.created_at AS "Thời gian"
                    FROM diagnoses d
                    JOIN patients p ON p.id = d.patient_id
                    WHERE d.user_id = ?
                    ORDER BY d.id DESC LIMIT 50
                    """,
                    conn,
                    params=(current_user["id"],),
                )
                if not my_diags_df.empty:
                    h1, h2, h3 = st.columns(3)
                    h1.metric("Tổng ca đã phân tích", len(my_diags_df))
                    pneu_cnt = int((my_diags_df["Kết luận AI"] == "PNEUMONIA").sum())
                    h2.metric("Ca nghi ngờ Viêm phổi", pneu_cnt)
                    h3.metric("Ca Bình thường", len(my_diags_df) - pneu_cnt)
                    with st.container(border=True):
                        st.dataframe(my_diags_df, hide_index=True, use_container_width=True)
                else:
                    st.info("Bạn chưa thực hiện ca chẩn đoán nào trong phiên lưu trữ hiện tại.")
            finally:
                conn.close()

    # ---------------- TAB 3: BENCHMARK RESULTS (ADMIN ONLY) ----------------
    if is_admin and tab3 is not None:
        with tab3:
            st.markdown(
                """
            <div class="section-header">
                <h3 class="section-title">Kết quả Thực nghiệm Độc lập (624 Ảnh Test &amp; 95% Bootstrap CI)</h3>
                <span class="section-badge">Admin • Evaluation Suite</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

            s1, s2, s3, s4 = st.columns(4)
            stat_items = [
                (s1, "Accuracy Tối ưu (Youden)", "87.34%", "Fixed Soft Voting (th = 0.61)"),
                (s2, "Peak ROC-AUC (95% CI)", "0.9722", "ViT-B/16 (0.9594 – 0.9832)"),
                (s3, "Độ nhạy Tối đa (Sensitivity)", "99.74%", "Tri-Ensemble & ResNet50"),
                (s4, "Độ ổn định 10 Random Seeds", "85.26% ± 1.18%", "Tri-Ensemble Mean ± Std"),
            ]
            for col_s, lbl_s, val_s, note_s in stat_items:
                with col_s:
                    st.markdown(
                        f"""
                    <div class="stat-card">
                        <div class="stat-label">{lbl_s}</div>
                        <div class="stat-value">{val_s}</div>
                        <div class="stat-note">{note_s}</div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

            csv_file = os.path.join(BASE_DIR, "results", "experiment_results.csv")
            csv_opt = os.path.join(BASE_DIR, "results", "optimal_threshold_results.csv")

            with st.container(border=True):
                st.markdown("##### 1. Bảng đánh giá ở Ngưỡng mặc định 0.50 (kèm 95% Bootstrap CI)")
                if os.path.exists(csv_file):
                    df_res = pd.read_csv(csv_file)
                    st.dataframe(df_res, hide_index=True, use_container_width=True)
                else:
                    st.info("Chưa tìm thấy `experiment_results.csv`.")

            with st.container(border=True):
                st.markdown("##### 2. Bảng đánh giá khi tối ưu Ngưỡng Youden trên tập Validation")
                if os.path.exists(csv_opt):
                    df_opt = pd.read_csv(csv_opt)
                    st.dataframe(df_opt, hide_index=True, use_container_width=True)

            roc_p = os.path.join(BASE_DIR, "results", "figures", "roc_curves.png")
            cm_p = os.path.join(BASE_DIR, "results", "figures", "confusion_matrices.png")
            box_p = os.path.join(BASE_DIR, "results", "figures", "accuracy_10_runs_boxplot.png")

            col_f1, col_f2 = st.columns(2)
            with col_f1:
                if os.path.exists(roc_p):
                    with st.container(border=True):
                        st.image(roc_p, caption="Đường cong ROC & AUC (Test Set 624 ảnh)", use_container_width=True)
            with col_f2:
                if os.path.exists(cm_p):
                    with st.container(border=True):
                        st.image(cm_p, caption="Ma trận nhầm lẫn (Confusion Matrices)", use_container_width=True)

            if os.path.exists(box_p):
                with st.container(border=True):
                    st.image(
                        box_p,
                        caption="Phân phối độ chính xác qua 10 lần chạy độc lập (10 Random Seeds Boxplot)",
                        use_container_width=True,
                    )

    # ---------------- TAB 4: DATABASE & SECURITY (ADMIN ONLY) ----------------
    if is_admin and tab4 is not None:
        with tab4:
            st.markdown(
                """
            <div class="section-header">
                <h3 class="section-title">Kiến trúc Toàn vẹn Cơ sở Dữ liệu &amp; Chính sách Bảo mật Y tế</h3>
                <span class="section-badge">Admin • SQLite3 • HIPAA • RBAC</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

            conn = get_db_connection()
            try:
                fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
                cnt_users = conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
                cnt_sessions = conn.execute("SELECT COUNT(*) FROM user_sessions;").fetchone()[0]
                cnt_patients = conn.execute("SELECT COUNT(*) FROM patients;").fetchone()[0]
                cnt_diags = conn.execute("SELECT COUNT(*) FROM diagnoses;").fetchone()[0]
                cnt_reviews = conn.execute("SELECT COUNT(*) FROM physician_reviews;").fetchone()[0]
            finally:
                conn.close()

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("PRAGMA foreign_keys", "ON (1)" if fk_enabled else "OFF (0)")
            k2.metric("Tài khoản (users)", cnt_users)
            k3.metric("Phiên hoạt động", cnt_sessions)
            k4.metric("Lượt chẩn đoán", cnt_diags)
            k5.metric("Đánh giá Bác sĩ", cnt_reviews)

            c_sec1, c_sec2 = st.columns(2, gap="large")
            with c_sec1:
                with st.container(border=True):
                    st.markdown("#### Lược đồ Ràng buộc Khóa ngoại SQLite")
                    st.code(
                        """PRAGMA foreign_keys = ON;

users (id, username UNIQUE, full_name, email UNIQUE, password_hash, salt, role IN ('doctor','admin'))
  └──< user_sessions (session_token PK, user_id FK -> users.id ON DELETE CASCADE)
  └──< diagnoses (id PK, user_id FK -> users.id ON DELETE SET NULL,
                  patient_id FK -> patients.id ON DELETE CASCADE)
         └──< physician_reviews (id PK, diagnosis_id FK -> diagnoses.id ON DELETE CASCADE)""",
                        language="sql",
                    )
            with c_sec2:
                with st.container(border=True):
                    st.markdown("#### Tiêu chuẩn Phân quyền & An toàn Dữ liệu")
                    st.markdown(
                        f"""
- **Phân quyền RBAC (`Bác sĩ` & `Admin`):** Bác sĩ truy cập không gian lâm sàng (chẩn đoán X-quang, XAI, hội chẩn & lịch sử cá nhân). Admin quản lý toàn bộ tài khoản, cấp quyền, giám sát thực nghiệm & CSDL.
- **Xác thực & Quản lý phiên (FR1, FR2):** Mật khẩu băm `PBKDF2-HMAC-SHA256` (200.000 vòng, Salt 128-bit) đối chiếu hằng thời gian `hmac.compare_digest`.
- **Ẩn danh hóa bệnh nhân (HIPAA):** Đang lưu `{cnt_patients}` mã bệnh nhân ẩn danh; ảnh X-quang xử lý thuần túy trên RAM/VRAM.
"""
                    )

    # ---------------- TAB 5: USER & ROLE MANAGEMENT (ADMIN ONLY) ----------------
    if is_admin and tab5 is not None:
        with tab5:
            st.markdown(
                """
            <div class="section-header">
                <h3 class="section-title">Quản trị Tài khoản &amp; Phân quyền Người dùng (RBAC)</h3>
                <span class="section-badge">Admin Only</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

            all_users = list_all_users()
            admin_cnt = sum(1 for u in all_users if u["role"] == ROLE_ADMIN)
            doc_cnt = sum(1 for u in all_users if u["role"] == ROLE_DOCTOR)

            u_k1, u_k2, u_k3 = st.columns(3)
            u_k1.metric("Tổng số Tài khoản", len(all_users))
            u_k2.metric("Quản trị viên (Admin)", admin_cnt)
            u_k3.metric("Bác sĩ Chẩn đoán (Doctor)", doc_cnt)

            with st.container(border=True):
                st.markdown("#### Danh sách Tài khoản Hệ thống")
                users_table = pd.DataFrame(
                    [
                        {
                            "ID": u["id"],
                            "Tên đăng nhập": u["username"],
                            "Họ và tên": u["full_name"],
                            "Email": u["email"],
                            "Vai trò": ROLE_LABELS.get(u["role"], u["role"]),
                            "Số ca chẩn đoán": u["diagnosis_count"],
                            "Ngày tạo": u["created_at"],
                        }
                        for u in all_users
                    ]
                )
                st.dataframe(users_table, hide_index=True, use_container_width=True)

            col_role_mgr, col_add_usr = st.columns([1.05, 1.15], gap="large")

            with col_role_mgr:
                with st.container(border=True):
                    st.markdown("#### Cập nhật Quyền hoặc Thu hồi Tài khoản")
                    other_users = [u for u in all_users if int(u["id"]) != int(current_user["id"])]
                    if not other_users:
                        st.info("Hiện chỉ có tài khoản Admin của bạn trong hệ thống. Hãy tạo thêm tài khoản bên cạnh để phân quyền.")
                    else:
                        user_map = {
                            f"#{u['id']} • {u['username']} ({u['full_name']}) — [{ROLE_LABELS.get(u['role'], u['role'])}]": u
                            for u in other_users
                        }
                        selected_label = st.selectbox("Chọn tài khoản cần thao tác:", list(user_map.keys()))
                        selected_u = user_map[selected_label]

                        new_role_choice = st.radio(
                            "Vai trò cấp phát:",
                            options=[ROLE_DOCTOR, ROLE_ADMIN],
                            index=0 if selected_u["role"] == ROLE_DOCTOR else 1,
                            format_func=lambda r: ROLE_LABELS[r],
                            horizontal=True,
                        )

                        b_c1, b_c2 = st.columns(2)
                        with b_c1:
                            if st.button("Lưu Phân quyền", type="primary", use_container_width=True):
                                ok_r, msg_r = update_user_role(current_user, selected_u["id"], new_role_choice)
                                if ok_r:
                                    st.success(msg_r)
                                    st.rerun()
                                else:
                                    st.error(msg_r)
                        with b_c2:
                            if st.button("Xóa Tài khoản", use_container_width=True):
                                ok_d, msg_d = delete_user_account(current_user, selected_u["id"])
                                if ok_d:
                                    st.success(msg_d)
                                    st.rerun()
                                else:
                                    st.error(msg_d)

            with col_add_usr:
                with st.container(border=True):
                    st.markdown("#### Cấp mới Tài khoản (Bác sĩ / Admin)")
                    with st.form("admin_create_user_form", clear_on_submit=True):
                        ac1, ac2 = st.columns(2)
                        with ac1:
                            adm_username = st.text_input("Tên đăng nhập *", placeholder="bacsi_minhtam")
                        with ac2:
                            adm_fullname = st.text_input("Họ và tên *", placeholder="BS. Phan Minh Tâm")
                        ac3, ac4 = st.columns(2)
                        with ac3:
                            adm_email = st.text_input("Email *", placeholder="tam@huit.edu.vn")
                        with ac4:
                            adm_role = st.selectbox(
                                "Vai trò *",
                                options=[ROLE_DOCTOR, ROLE_ADMIN],
                                format_func=lambda r: ROLE_LABELS[r],
                            )
                        adm_pw = st.text_input("Mật khẩu khởi tạo *", type="password", placeholder="Tối thiểu 6 ký tự")
                        adm_submit = st.form_submit_button(
                            "Tạo Tài khoản & Gán Quyền",
                            type="primary",
                            use_container_width=True,
                        )
                    if adm_submit:
                        ok_c, msg_c, _ = register_user(
                            username=adm_username,
                            full_name=adm_fullname,
                            email=adm_email,
                            password=adm_pw,
                            confirm_password=adm_pw,
                            role=adm_role,
                        )
                        if ok_c:
                            st.success(msg_c)
                            st.rerun()
                        else:
                            st.error(msg_c)


if __name__ == "__main__":
    main()
