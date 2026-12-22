import os
import glob
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# PAGE CONFIG (Full-Width Edge-to-Edge Layout)
# =========================================================
st.set_page_config(
    page_title="AeroSafe UAV | Emergency Landing Zone System",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# CUSTOM THEME: MAROON (#4A1622) • BLUSH (#F2D7D3) • TURQUOISE (#1EC888)
# Edge-to-Edge Top Navbar + Full-Width 4-Frame Viewport + Larger Fonts
# =========================================================
st.markdown("""
<style>
    /* Hide Default Streamlit Sidebar & Header Chrome */
    [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stHeader"], #MainMenu, footer {
        display: none !important;
    }

    /* Global Blush (#F2D7D3) Canvas & Deep Maroon (#4A1622) Typography */
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #F2D7D3 !important;
        color: #4A1622 !important;
        font-size: 18px !important;
    }

    /* Full-Bleed Edge-to-Edge Container */
    .block-container {
        padding-top: 0rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        padding-bottom: 1.8rem !important;
        max-width: 100% !important;
        width: 100% !important;
    }

    /* Full-Width Edge-to-Edge Top Navigation Bar */
    .full-navbar {
        background-color: #4A1622;
        border-bottom: 5px solid #1EC888;
        margin-left: -1.5rem;
        margin-right: -1.5rem;
        padding: 18px 2.2rem;
        margin-bottom: 16px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 6px 20px rgba(74, 22, 34, 0.22);
    }
    .nav-brand-title {
        color: #F2D7D3 !important;
        font-size: 3.55rem !important;
        font-weight: 900 !important;
        margin: 0 !important;
        letter-spacing: -0.01em;
    }
    .nav-brand-sub {
        color: #F2D7D3 !important;
        opacity: 0.92;
        font-size: 1.88rem !important;
        font-weight: 500 !important;
        margin: 3px 0 0 0 !important;
    }
    .nav-right-group {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .nav-pill-active {
        background-color: #1EC888;
        color: #4A1622 !important;
        font-weight: 900;
        font-size: 1.0rem;
        padding: 9px 18px;
        border-radius: 999px;
        letter-spacing: 0.03em;
    }
    .nav-pill-fallback {
        background-color: #F2D7D3;
        color: #4A1622 !important;
        font-weight: 900;
        font-size: 1.0rem;
        padding: 9px 18px;
        border-radius: 999px;
    }

    /* Larger Crisp Maroon Text for Labels, Radio, Checkboxes & Sliders */
    /* Larger, Extra-Bold Maroon Text for All Control Labels, Radios, Checkboxes & Sliders */
    h1, h2, h3, h4, p, label, .stMarkdown, .stRadio label, .stCheckbox label {
        color: #4A1622 !important;
    }
    label,
    .stRadio label p,
    .stCheckbox label p,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stSlider"] label p {
        font-size: 1.32rem !important;
        font-weight: 800 !important;
        color: #4A1622 !important;
        line-height: 1.35 !important;
    }
    /* Slider Numeric Value (e.g., 7 and 22) */
    [data-testid="stSlider"] [data-testid="stThumbValue"],
    [data-testid="stSlider"] div[data-baseweb="slider"] div {
        font-size: 1.15rem !important;
        font-weight: 800 !important;
        color: #4A1622 !important;
    }

    /* Mission Control Ribbon Header */
    .control-bar-header {
        background-color: #4A1622;
        color: #F2D7D3 !important;
        padding: 10px 19px;
        border-radius: 10px 10px 0 0;
        font-weight: 900 !important;
        font-size: 1.88rem !important;
        letter-spacing: 0.04em;
    }

    /* High-Contrast Selectbox & Dropdown Menu (Light Blush + Large Maroon Text) */
    [data-baseweb="select"] > div,
    [data-baseweb="select"] > div > div {
        background-color: #FFF8F7 !important;
        border-color: #4A1622 !important;
        min-height: 48px !important;
    }
    [data-baseweb="select"] > div {
        border: 2.5px solid #4A1622 !important;
        border-radius: 8px !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] input {
        color: #4A1622 !important;
        font-size: 2.28rem !important;
        font-weight: 800 !important;
    }
    [data-baseweb="select"] svg {
        fill: #4A1622 !important;
        width: 24px !important;
        height: 24px !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    ul[role="listbox"] {
        background-color: #FFF8F7 !important;
        border: 2.5px solid #4A1622 !important;
    }
    li[role="option"],
    [data-baseweb="menu"] div,
    [data-baseweb="menu"] span {
        background-color: #FFF8F7 !important;
        color: #4A1622 !important;
        font-size: 1.25rem !important;
        font-weight: 800 !important;
    }
    li[role="option"]:hover,
    li[aria-selected="true"] {
        background-color: #1EC888 !important;
        color: #4A1622 !important;
    }

    /* File Uploader Styling */
    [data-testid="stFileUploader"] section {
        background-color: #FFF8F7 !important;
        border: 2.5px dashed #4A1622 !important;
        border-radius: 10px !important;
        padding: 10px 14px !important;
    }
    [data-testid="stFileUploader"] section * {
        color: #4A1622 !important;
        font-size: 1.25rem !important;
        font-weight: 600 !important;
    }

    /* Turquoise (#1EC888) Action & Download Buttons */
    .stButton > button, .stDownloadButton > button {
        background-color: #1EC888 !important;
        color: #4A1622 !important;
        font-weight: 900 !important;
        font-size: 1.15rem !important;
        border: 2.5px solid #4A1622 !important;
        border-radius: 10px !important;
        padding: 0.7rem 1.5rem !important;
        width: 100%;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #4A1622 !important;
        color: #F2D7D3 !important;
        border-color: #1EC888 !important;
    }

    /* Decision Banner & KPI Telemetry Row */
    /* Decision Banner & KPI Telemetry Row (Larger & Bolder) */
    .decision-safe {
        background-color: #1EC888;
        border: 2.5px solid #4A1622;
        color: #4A1622 !important;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
        font-size: 1.65rem !important;
        font-weight: 900 !important;
        letter-spacing: 0.03em;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(30, 200, 136, 0.28);
    }
    .decision-unsafe {
        background-color: #4A1622;
        border: 2.5px solid #1EC888;
        color: #F2D7D3 !important;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
        font-size: 1.65rem !important;
        font-weight: 900 !important;
        letter-spacing: 0.03em;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .kpi-card {
        background-color: #FFF8F7;
        border: 2.5px solid #4A1622;
        border-top: 5px solid #1EC888;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 10px rgba(74, 22, 34, 0.08);
    }
    .kpi-title {
        font-size: 1.15rem !important;
        font-weight: 900 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #4A1622 !important;
        margin-bottom: 6px;
    }
    .kpi-number {
        font-size: 2.25rem !important;
        font-weight: 900 !important;
        color: #4A1622 !important;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 1.12rem !important;
        font-weight: 800 !important;
        color: #138F61 !important;
        margin-top: 4px;
    }

    /* Image Frame Header Cards for All 4 Simultaneous Views */
    /* Larger Bold Image Frame Header Cards for All 4 Simultaneous Views */
    .stage-card-header {
        background-color: #4A1622;
        color: #F2D7D3 !important;
        padding: 10px 13px;
        border-radius: 10px 10px 0 0;
        border-bottom: 4px solid #1EC888;
        font-size: 1.88rem !important;
        font-weight: 900 !important;
        letter-spacing: 0.02em;
        text-align: center;
    }
    /* Bold, Large, Full-Contrast Image Captions */
    [data-testid="stImageCaption"],
    [data-testid="stImageCaption"] * {
        color: #4A1622 !important;
        opacity: 1 !important;
        font-size: 1.82rem !important;
        font-weight: 800 !important;
        text-align: center !important;
        margin-top: 4px !important;
        line-height: 1.35 !important;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# PYTORCH MODEL DEFINITIONS (Synchronized with Notebook)
# =========================================================
class ResidualBlock(nn.Module):
    def __init__(self, channels=24):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return x + self.block(x)

class LightweightSRGenerator(nn.Module):
    def __init__(self, num_res_blocks=6, channels=24):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(3, channels, kernel_size=3, padding=1), nn.PReLU())
        self.res_blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_res_blocks)])
        self.mid_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(),
            nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU()
        )
        self.tail = nn.Conv2d(channels, 3, kernel_size=3, padding=1)

    def forward(self, lr):
        base = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False)
        feat = self.head(lr)
        res = self.mid_conv(self.res_blocks(feat)) + feat
        return torch.clamp(base + self.tail(self.upsample(res)), 0.0, 1.0)

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class SimpleUNetPlusPlus(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, filters=(24, 48, 96, 192)):
        super().__init__()
        f0, f1, f2, f3 = filters
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.x0_0 = ConvBlock(in_channels, f0)
        self.x1_0 = ConvBlock(f0, f1)
        self.x2_0 = ConvBlock(f1, f2)
        self.x3_0 = ConvBlock(f2, f3)
        self.x0_1 = ConvBlock(f0 + f1, f0)
        self.x1_1 = ConvBlock(f1 + f2, f1)
        self.x2_1 = ConvBlock(f2 + f3, f2)
        self.x0_2 = ConvBlock(f0 * 2 + f1, f0)
        self.x1_2 = ConvBlock(f1 * 2 + f2, f1)
        self.x0_3 = ConvBlock(f0 * 3 + f1, f0)
        self.final = nn.Conv2d(f0, out_channels, kernel_size=1)

    def forward(self, x):
        x0_0 = self.x0_0(x)
        x1_0 = self.x1_0(self.pool(x0_0))
        x0_1 = self.x0_1(torch.cat([x0_0, self.up(x1_0)], dim=1))
        x2_0 = self.x2_0(self.pool(x1_0))
        x1_1 = self.x1_1(torch.cat([x1_0, self.up(x2_0)], dim=1))
        x0_2 = self.x0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], dim=1))
        x3_0 = self.x3_0(self.pool(x2_0))
        x2_1 = self.x2_1(torch.cat([x2_0, self.up(x3_0)], dim=1))
        x1_2 = self.x1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], dim=1))
        x0_3 = self.x0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], dim=1))
        return torch.sigmoid(self.final(x0_3))

@st.cache_resource
def load_trained_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr_path = os.path.join("models", "uav_sr_model.pth")
    seg_path = os.path.join("models", "uav_unetpp_model.pth")

    sr_net, seg_net = None, None
    if os.path.exists(sr_path):
        sr_net = LightweightSRGenerator(num_res_blocks=6, channels=24).to(device)
        sr_net.load_state_dict(torch.load(sr_path, map_location=device))
        sr_net.eval()
    if os.path.exists(seg_path):
        seg_net = SimpleUNetPlusPlus(filters=(24, 48, 96, 192)).to(device)
        seg_net.load_state_dict(torch.load(seg_path, map_location=device))
        seg_net.eval()
    return sr_net, seg_net, device

# =========================================================
# UAI501 IMAGE PROCESSING & 3-STAGE PIPELINE FUNCTIONS
# =========================================================
def apply_ip_enhancement(rgb_img, use_bilateral=True, use_clahe=True):
    img = rgb_img.copy()
    if use_bilateral:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)
    if use_clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    return img

def compute_fft_analysis(rgb_img):
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    spectrum = 20 * np.log(np.abs(f_shift) + 1e-8)
    spectrum_norm = cv2.normalize(spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spectrum_color = cv2.applyColorMap(spectrum_norm, cv2.COLORMAP_INFERNO)
    spectrum_rgb = cv2.cvtColor(spectrum_color, cv2.COLOR_BGR2RGB)

    h, w = gray.shape
    f_hp = f_shift.copy()
    f_hp[h//2 - 25:h//2 + 25, w//2 - 25:w//2 + 25] = 0
    sharpness = float(np.mean(np.abs(f_hp)))
    return spectrum_rgb, sharpness

def ip_heuristic_safe_mask(rgb_img):
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    green_veg = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 55)
    high_sat = hsv[:, :, 1] > 110
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    flat_surface = cv2.GaussianBlur(grad_mag, (15, 15), 0) < 28.0
    return ((~green_veg) & (~high_sat) & flat_surface).astype(np.uint8)

def locate_landing_circle(binary_mask, min_radius_px=22, morph_kernel=7):
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    # Treat image frame boundaries as obstacles so the entire circle stays inside view
    bounded_mask = cleaned.copy()
    bounded_mask[0, :] = 0
    bounded_mask[-1, :] = 0
    bounded_mask[:, 0] = 0
    bounded_mask[:, -1] = 0

    dist = cv2.distanceTransform(bounded_mask, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    cx, cy = max_loc
    radius = int(max_val)
    is_safe = radius >= min_radius_px

    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dist_heatmap = cv2.cvtColor(cv2.applyColorMap(dist_norm, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    return cleaned, dist_heatmap, (cx, cy), radius, is_safe

# =========================================================
# 1. FULL-BLEED EDGE-TO-EDGE TOP NAVIGATION BAR
# =========================================================
sr_net, seg_net, device = load_trained_models()

if seg_net is not None and sr_net is not None:
    engine_badge = '<span class="nav-pill-active">ACTIVE MODEL: TRAINED 4x SR + UNet++ (.pth)</span>'
else:
    engine_badge = '<span class="nav-pill-fallback">ACTIVE MODEL: IP HEURISTIC FALLBACK</span>'

st.markdown(f"""
<div class="full-navbar">
    <div>
        <div class="nav-brand-title">🚁 AeroSafe UAV — Emergency Landing Zone Detection</div>
        <div class="nav-brand-sub"> Image Processing • 4x Super-Resolution &rarr; UNet++ Semantic Segmentation &rarr; Morphological Distance Transform</div>
    </div>
    <div class="nav-right-group">{engine_badge}</div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 2. FULL-WIDTH TOP MISSION CONTROL BAR
# =========================================================
st.markdown('<div class="control-bar-header">MISSION FEED & IMAGE PROCESSING CONTROLS</div>', unsafe_allow_html=True)
with st.container(border=True):
    nav_c1, nav_c2, nav_c3, nav_c4 = st.columns([1.15, 1.35, 1.25, 1.25], gap="medium")

    with nav_c1:
        source_mode = st.radio(
            "Aerial Image Source:",
            ["Project Dataset (400 Images)", "Upload Custom Image"],
            horizontal=False
        )

    uploaded_file = None
    selected_dataset_path = None
    image_label = "uav_landing_result"

    with nav_c2:
        if source_mode == "Upload Custom Image":
            uploaded_file = st.file_uploader("Upload Drone Image (.jpg / .png)", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                image_label = os.path.splitext(uploaded_file.name)[0]
        else:
            ds_folder = os.path.join("dataset", "semantic_drone_dataset", "original_images")
            ds_files = sorted(glob.glob(os.path.join(ds_folder, "*.jpg")))
            if ds_files:
                file_names = [os.path.basename(p) for p in ds_files]
                chosen_name = st.selectbox("Select Dataset Frame:", file_names)
                selected_dataset_path = os.path.join(ds_folder, chosen_name)
                image_label = os.path.splitext(chosen_name)[0]
            else:
                st.warning("Dataset not found at `dataset/semantic_drone_dataset/original_images`.")

    with nav_c3:
        simulate_lr = st.checkbox("4x Super-Resolution (80x80 → 320x320)", value=True)
        use_clahe = st.checkbox("LAB Color Space + CLAHE", value=True)
        use_bilateral = st.checkbox("Bilateral Edge-Preserving Filter", value=True)

    with nav_c4:
        morph_k = st.slider("Morphological Kernel Size (px)", min_value=3, max_value=15, value=7, step=2)
        min_radius = st.slider("Minimum Safe Radius Threshold (px)", min_value=10, max_value=60, value=22, step=2)

# =========================================================
# 3. LOAD IMAGE & RUN 3-STAGE PIPELINE
# =========================================================
input_rgb = None
if source_mode == "Upload Custom Image" and uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    input_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
elif source_mode == "Project Dataset (400 Images)" and selected_dataset_path is not None:
    bgr = cv2.imread(selected_dataset_path)
    input_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

if input_rgb is None:
    st.markdown("""
    <div class="kpi-card" style="margin-top:16px;">
        <div class="kpi-title">Awaiting Aerial Feed</div>
        <div class="kpi-number" style="font-size:1.35rem !important;">
            Select an aerial image from the top navigation bar or upload a custom drone frame to begin.
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    hr_320 = cv2.resize(input_rgb, (320, 320), interpolation=cv2.INTER_AREA)
    enhanced_320 = apply_ip_enhancement(hr_320, use_bilateral=use_bilateral, use_clahe=use_clahe)

    # Stage 1: Super-Resolution
    if simulate_lr:
        lr_80 = cv2.resize(enhanced_320, (80, 80), interpolation=cv2.INTER_CUBIC)
        if sr_net is not None:
            lr_t = torch.from_numpy(lr_80.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                sr_t = sr_net(lr_t)
            stage1_img = (sr_t.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        else:
            stage1_img = cv2.resize(lr_80, (320, 320), interpolation=cv2.INTER_CUBIC)
    else:
        stage1_img = enhanced_320

    # UAI501 2D DFT / FFT Analysis
    fft_vis, sharpness_score = compute_fft_analysis(stage1_img)

    # Stage 2: UNet++ Semantic Segmentation
    if seg_net is not None:
        seg_in = torch.from_numpy(stage1_img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        with torch.no_grad():
            prob_map = seg_net(seg_in).squeeze().cpu().numpy()
        raw_binary = (prob_map > 0.5).astype(np.uint8)
    else:
        raw_binary = ip_heuristic_safe_mask(stage1_img)

    # Stage 3: Morphological Cleanup + Distance Transform
    cleaned_mask, dist_heatmap, center, radius, is_safe = locate_landing_circle(
        raw_binary, min_radius_px=min_radius, morph_kernel=morph_k
    )

    # Build Final Annotated Overlay
    final_overlay = stage1_img.copy()
    tint = np.zeros_like(final_overlay)
    tint[cleaned_mask > 0] = (30, 200, 136)
    final_overlay = cv2.addWeighted(final_overlay, 0.80, tint, 0.20, 0)

    if is_safe:
        cv2.circle(final_overlay, center, radius, (30, 200, 136), 3)
        cv2.drawMarker(final_overlay, center, (30, 200, 136), cv2.MARKER_CROSS, 18, 2)
        label_text = f"SAFE R={radius}px"
        tx = max(8, min(center[0] - 55, 205))
        ty = max(24, center[1] - radius - 8)
        cv2.rectangle(final_overlay, (tx - 4, ty - 16), (tx + 115, ty + 5), (74, 22, 34), -1)
        cv2.putText(final_overlay, label_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (242, 215, 211), 2)

    safe_pct = (cleaned_mask > 0).mean() * 100.0

    # =========================================================
    # 4. FULL-WIDTH FLIGHT DECISION & TELEMETRY ROW
    # =========================================================
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    t1, t2, t3, t4, t5 = st.columns([1.25, 1.0, 1.0, 1.0, 1.0], gap="medium")

    with t1:
        if is_safe:
            st.markdown('<div class="decision-safe">✔ SAFE TO LAND</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="decision-unsafe">✖ UNSAFE — ABORT</div>', unsafe_allow_html=True)
    with t2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Max Safe Radius</div>
            <div class="kpi-number">{radius} px</div>
            <div class="kpi-sub">Minimum: {min_radius} px</div>
        </div>""", unsafe_allow_html=True)
    with t3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Landing Coordinates</div>
            <div class="kpi-number">({center[0]}, {center[1]})</div>
            <div class="kpi-sub">Center (X, Y)</div>
        </div>""", unsafe_allow_html=True)
    with t4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Safe Area Ratio</div>
            <div class="kpi-number">{safe_pct:.1f}%</div>
            <div class="kpi-sub">Cleaned Mask</div>
        </div>""", unsafe_allow_html=True)
    with t5:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">2D DFT Sharpness</div>
            <div class="kpi-number">{sharpness_score:.0f}</div>
            <div class="kpi-sub">High-Freq Energy</div>
        </div>""", unsafe_allow_html=True)

    # =========================================================
    # 5. ALL 4 VISUAL DIAGNOSTIC FRAMES SIDE-BY-SIDE (FULL WIDTH)
    # =========================================================
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    img_col1, img_col2, img_col3, img_col4 = st.columns(4, gap="medium")

    with img_col1:
        st.markdown('<div class="stage-card-header">1. Stage 1: 4x Super-Resolution</div>', unsafe_allow_html=True)
        st.image(stage1_img, caption="Bilateral + LAB-CLAHE + SR (320×320)", use_container_width=True)

    with img_col2:
        st.markdown('<div class="stage-card-header">2. 2D DFT Spectrum</div>', unsafe_allow_html=True)
        st.image(fft_vis, caption=f"Centered Magnitude (Energy: {sharpness_score:.0f})", use_container_width=True)

    with img_col3:
        st.markdown('<div class="stage-card-header">3. Stage 2+3: Morph Safe Mask</div>', unsafe_allow_html=True)
        st.image(cleaned_mask, caption="UNet++ + Closing & Opening Cleanup", use_container_width=True)

    with img_col4:
        st.markdown('<div class="stage-card-header">4. Stage 3: Optimal Landing Zone</div>', unsafe_allow_html=True)
        st.image(final_overlay, caption=f"Max Inscribable Circle (R = {radius} px)", use_container_width=True)

    # =========================================================
    # 6. BOTTOM ACTION BAR (Download + Optional Distance Map)
    # =========================================================
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    act_col1, act_col2 = st.columns([1.2, 2.8], gap="medium")
    with act_col1:
        _, png_buf = cv2.imencode(".png", cv2.cvtColor(final_overlay, cv2.COLOR_RGB2BGR))
        st.download_button(
            label="⬇ Download Annotated Landing Result (.PNG)",
            data=png_buf.tobytes(),
            file_name=f"{image_label}_aerosafe_landing.png",
            mime="image/png"
        )
    with act_col2:
        with st.expander("View Euclidean Distance Transform Heatmap (Stage 3 Obstacle Clearance Map)"):
            st.image(dist_heatmap, caption="Brighter regions indicate greater distance from obstacles", width=360)