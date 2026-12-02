import warnings
warnings.filterwarnings("ignore")

import base64
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

BULAN_PANJANG = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
                 "September", "Oktober", "November", "Desember"]
BULAN_PENDEK = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def bulan(x, panjang: bool = False):
    """Nama bulan berbahasa Indonesia untuk satu tanggal, DatetimeIndex, atau Series tanggal."""
    names = BULAN_PANJANG if panjang else BULAN_PENDEK
    if isinstance(x, (pd.DatetimeIndex, pd.Series, pd.Index)):
        return pd.Index([f"{names[d.month - 1]} {d.year}" for d in pd.DatetimeIndex(x)])
    return f"{names[x.month - 1]} {x.year}"


# Kombinasi parameter (p, d, q) untuk dievaluasi
CANDIDATE_ORDERS = [
    (p, d, q)
    for p in range(0, 3)
    for d in range(0, 2)
    for q in range(0, 3)
    if not (p == 0 and d == 0 and q == 0)
]

# ---------------------------------------------------------------------------
# Tema & komponen tampilan
# ---------------------------------------------------------------------------

THEMES = {
    "light": {
        "mode": "light",
        "bg": "#F7F9FC", "card": "#FFFFFF", "border": "#E1E7F2",
        "text": "#1F2A44", "muted": "#6B7694", "desc": "#5A6684", "body": "#2D3856", "chip_text": "#3D4A6B",
        "primary": "#4F6FB5", "primary_dark": "#2F4C8C", "primary_soft": "#E8EEF9",
        "arima": "#E08E5B", "es": "#4FA58F", "gray": "#9AA5BF",
        "sidebar": "#EEF2FA", "hover": "#E0E8F6",
        "hero": "linear-gradient(135deg, #E8EEF9 0%, #F3F6FC 55%, #FDF3EC 100%)",
        "tip_bg": "#F1F5FC", "tip_border": "#DCE5F5",
        "note_bg": "#FDF6EF", "note_border": "#F3E2D2", "note_title": "#B7642F",
        "ok_bg": "#EFF8F4", "ok_border": "#D5EBE2", "ok_title": "#2F7F69",
        "upload_bg": "#F1F5FC", "upload_border": "#B9C8E6", "btn_border": "#C9D5EE",
        "track": "#E6EBF4", "shadow": "rgba(47, 76, 140, 0.05)",
        "axis": "#D5DCEB", "grid": "#E6EBF4",
    },
    "dark": {
        "mode": "dark",
        "bg": "#0F1420", "card": "#1A2133", "border": "#2A3452",
        "text": "#E8ECF7", "muted": "#9CA8C6", "desc": "#A9B4D0", "body": "#D5DCF0", "chip_text": "#C7D0E8",
        "primary": "#7C9BE0", "primary_dark": "#A9C1F5", "primary_soft": "#2A3558",
        "arima": "#E99A6A", "es": "#5CBFA6", "gray": "#7D89A8",
        "sidebar": "#131A2B", "hover": "#212C47",
        "hero": "linear-gradient(135deg, #1C2745 0%, #161D31 55%, #2B2230 100%)",
        "tip_bg": "#1B2542", "tip_border": "#2E3C68",
        "note_bg": "#2B2219", "note_border": "#4D3A28", "note_title": "#F2B48A",
        "ok_bg": "#162A24", "ok_border": "#265041", "ok_title": "#7FD6BF",
        "upload_bg": "#18203A", "upload_border": "#3C4C7A", "btn_border": "#34416A",
        "track": "#2A3452", "shadow": "rgba(0, 0, 0, 0.30)",
        "axis": "#34416A", "grid": "#27314D",
    },
}

# Dipakai langsung oleh halaman untuk warna grafik; isinya diperbarui sesuai tema aktif.
COLORS = dict(THEMES["light"])

TOTAL_STEPS = 9

# (path halaman, label, ikon). Indeks 0 = beranda, 1-9 = langkah analisis.
STEPS = [
    ("Stramper.py", "Beranda & Upload", ":material/home:"),
    ("pages/1_Data_Historis.py", "Data Historis", ":material/show_chart:"),
    ("pages/2_EDA.py", "Exploratory Data Analysis", ":material/query_stats:"),
    ("pages/3_Uji_Stasioneritas.py", "Uji Stasioneritas", ":material/science:"),
    ("pages/4_ACF_PACF.py", "ACF & PACF", ":material/bar_chart:"),
    ("pages/5_Split_Data.py", "Split Data", ":material/content_cut:"),
    ("pages/6_Model_ARIMA.py", "Model ARIMA", ":material/tune:"),
    ("pages/7_Perbandingan_Metode.py", "Perbandingan Metode", ":material/compare_arrows:"),
    ("pages/8_Diagnostik_Model.py", "Diagnostik Model", ":material/monitor_heart:"),
    ("pages/9_Prediksi_Masa_Depan.py", "Prediksi Masa Depan", ":material/online_prediction:"),
]

# Nama yang lebih singkat khusus untuk menu samping (lebar sidebar terbatas)
SIDEBAR_LABELS = {2: "EDA", 7: "Bandingkan Metode", 9: "Prediksi ke Depan"}

_CSS = """
.stApp { background: var(--bg); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif; }
.stApp [data-testid="stMarkdownContainer"], .stApp label, .stApp button, .stApp input,
.stApp [data-testid="stMetric"], .stApp .callout, .stApp .hero, .stApp .page-hero { font-family: inherit; }
[data-testid="stAppDeployButton"], .stAppDeployButton { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1200px; }
footer { visibility: hidden; }

/* ---------- Tipografi ---------- */
h1, h2, h3, h4,
.stApp [data-testid="stHeading"] h1, .stApp [data-testid="stHeading"] h2, .stApp [data-testid="stHeading"] h3 {
    color: var(--text) !important; font-family: inherit !important; letter-spacing: -0.01em;
}
h2 { font-size: 1.3rem !important; font-weight: 700 !important; margin-top: 2.2rem !important; padding-bottom: .2rem !important; }
h3 { font-size: 1.15rem !important; font-weight: 650 !important; }

/* ---------- Hero halaman utama ---------- */
.hero {
    background: var(--hero); border: 1px solid var(--border); border-radius: 22px;
    padding: 2.2rem 2.4rem; margin-bottom: 1.6rem;
}
.hero-eyebrow {
    display: inline-block; font-size: 0.78rem; font-weight: 600; letter-spacing: .08em;
    text-transform: uppercase; color: var(--primary); background: var(--card);
    border: 1px solid var(--border); padding: 4px 12px; border-radius: 999px; margin-bottom: .9rem;
}
.hero-title { font-size: 2.3rem; font-weight: 750; color: var(--primary-dark); margin: 0 0 .4rem 0; line-height: 1.2; }
.hero-sub { font-size: 1.02rem; color: var(--desc); margin: 0; max-width: 780px; line-height: 1.6; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.1rem; }
.hero-chip {
    font-size: .8rem; font-weight: 550; color: var(--chip-text); background: var(--card);
    border: 1px solid var(--border); padding: 5px 12px; border-radius: 999px;
}

/* ---------- Header tiap halaman ---------- */
.page-hero {
    background: var(--card); border: 1px solid var(--border); border-radius: 20px;
    padding: 1.4rem 1.7rem 1.2rem 1.7rem; margin-bottom: 1.4rem; box-shadow: 0 2px 8px var(--shadow);
}
.step-badge {
    display: inline-block; font-size: 0.75rem; font-weight: 650; color: var(--primary-dark);
    background: var(--primary-soft); padding: 3px 11px; border-radius: 999px; margin-bottom: .55rem;
}
.page-title { font-size: 1.65rem; font-weight: 750; color: var(--text); margin: 0 0 .3rem 0; line-height: 1.25; }
.page-desc { font-size: .98rem; color: var(--desc); margin: 0 0 .9rem 0; line-height: 1.55; }
.step-track { display: flex; gap: 6px; }
.step-seg { height: 5px; flex: 1; border-radius: 999px; background: var(--track); }
.step-seg.done { background: var(--primary); }
.step-seg.now { background: var(--arima); }

/* ---------- Kartu metrik ---------- */
div[data-testid="stMetric"] {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 14px 18px; box-shadow: 0 1px 4px var(--shadow);
}
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .76rem; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }
div[data-testid="stMetricValue"] { color: var(--primary-dark); font-weight: 700; font-size: 1.65rem; font-variant-numeric: tabular-nums; }
div[data-testid="stMetricValue"] * { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.25; }

/* ---------- Tabel, grafik, notifikasi ---------- */
div[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
div[data-testid="stImage"] img { border-radius: 16px; border: 1px solid var(--border); box-shadow: 0 1px 4px var(--shadow); }
div[data-testid="stAlert"] { border-radius: 14px; border: 1px solid rgba(128,128,128,0.12); }
div[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 14px; background: var(--card); }
div[data-testid="stExpander"] summary { font-weight: 600; color: var(--primary-dark); }

/* ---------- Tombol & upload ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 12px; border: 1px solid var(--btn-border); background: var(--card); color: var(--primary-dark);
    font-weight: 600; padding: .5rem 1.1rem; transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--primary); color: #FFFFFF; border-color: var(--primary);
}
section[data-testid="stFileUploaderDropzone"] {
    background: var(--upload-bg); border: 2px dashed var(--upload-border); border-radius: 16px; padding: 1.1rem 1.2rem;
}
section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {
    font-size: 0; line-height: 0;
}
section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child::after {
    content: "Tarik dan lepas file Excel atau CSV di sini"; font-size: .95rem; font-weight: 600; line-height: 1.4; color: var(--text);
}
section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child { font-size: 0; line-height: 0; }
section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child::after {
    content: "Format .xlsx, .xls, atau .csv, maksimal 200 MB"; font-size: .8rem; line-height: 1.4; color: var(--muted);
}
section[data-testid="stFileUploaderDropzone"] button { font-size: 0; }
section[data-testid="stFileUploaderDropzone"] button::after { content: "Pilih file"; font-size: .88rem; font-weight: 600; }

/* ---------- Sembunyikan nav otomatis Streamlit (muncul di versi ≥ 1.44) ---------- */
[data-testid="stSidebarNav"] { display: none !important; }
[data-testid="stSidebarNavItems"] { display: none !important; }
[data-testid="stSidebarNavSeparator"] { display: none !important; }

/* ---------- Navigasi ---------- */
section[data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); }
a[data-testid="stPageLink-NavLink"] { border-radius: 12px; padding: .45rem .6rem; }
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] * {
    color: var(--body); font-size: .82rem !important; white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
a[data-testid="stPageLink-NavLink"]:hover { background: var(--hover); }
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] { background: var(--primary-soft); }
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] * { color: var(--primary-dark); font-weight: 650; }
[data-testid="stMain"] a[data-testid="stPageLink-NavLink"] {
    border: 1px solid var(--btn-border); background: var(--card); padding: .6rem 1rem; border-radius: 12px;
    box-shadow: 0 1px 3px var(--shadow); transition: all .15s ease;
}
[data-testid="stMain"] a[data-testid="stPageLink-NavLink"] * { color: var(--primary-dark); font-weight: 600; }
[data-testid="stMain"] a[data-testid="stPageLink-NavLink"]:hover { background: var(--primary); border-color: var(--primary); }
[data-testid="stMain"] a[data-testid="stPageLink-NavLink"]:hover * { color: #FFFFFF; }
.brand { padding: .3rem .2rem 1rem .2rem; display: flex; align-items: center; gap: 10px; }
.brand-mark {
    flex: none; width: 36px; height: 36px; border-radius: 10px; background: var(--primary); color: #FFFFFF;
    display: flex; align-items: center; justify-content: center; font-weight: 750; font-size: .8rem; letter-spacing: .02em;
}
.brand-logo {
    flex: none; width: 75px; height: 75x; border-radius: 8px; object-fit: contain;
}
.brand-title { font-size: .98rem; font-weight: 750; color: var(--primary-dark); line-height: 1.3; }
.brand-sub { font-size: .8rem; color: var(--muted); margin-top: 2px; }
.data-chip {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: .6rem .8rem; font-size: .82rem; color: var(--chip-text); line-height: 1.45;
}
.nav-divider { height: 1px; background: var(--border); margin: 2rem 0 1rem 0; }

/* ---------- Callout & kartu langkah ---------- */
.callout {
    border-radius: 14px; padding: .95rem 1.2rem; margin: .9rem 0 1.2rem 0;
    font-size: .94rem; line-height: 1.6; color: var(--body);
    background: var(--tip-bg); border: 1px solid var(--tip-border); border-left: 5px solid var(--primary);
}
.callout.note { background: var(--note-bg); border-color: var(--note-border); border-left-color: var(--arima); }
.callout.ok { background: var(--ok-bg); border-color: var(--ok-border); border-left-color: var(--es); }
.callout-title { font-weight: 700; color: var(--primary-dark); margin-bottom: .15rem; }
.callout.note .callout-title { color: var(--note-title); }
.callout.ok .callout-title { color: var(--ok-title); }

.flow-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: .6rem 0 1.4rem 0; }
.flow-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 1rem 1.1rem;
    box-shadow: 0 1px 4px var(--shadow);
}
.flow-num {
    display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px;
    border-radius: 50%; background: var(--primary-soft); color: var(--primary-dark); font-weight: 700; font-size: .85rem; margin-bottom: .5rem;
}
.flow-title { font-weight: 700; color: var(--text); font-size: .98rem; margin-bottom: .2rem; }
.flow-text { color: var(--muted); font-size: .84rem; line-height: 1.5; }
.flow-grid.biz-grid { grid-template-columns: repeat(4, 1fr); }
@media (max-width: 900px) { .flow-grid, .flow-grid.biz-grid { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 560px) { .flow-grid, .flow-grid.biz-grid { grid-template-columns: 1fr; } }

div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stMarkdownContainer"]) {
    border-radius: 18px; background: var(--card); border-color: var(--border); box-shadow: 0 2px 8px var(--shadow);
}
"""


def _theme_mode() -> str:
    """'dark' bila tampilan Streamlit sedang gelap, selain itu 'light'."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def _theme_css(theme: dict) -> str:
    names = [
        "bg", "card", "border", "text", "muted", "desc", "body", "chip_text", "primary", "primary_dark",
        "primary_soft", "arima", "es", "sidebar", "hover", "hero", "tip_bg", "tip_border", "note_bg",
        "note_border", "note_title", "ok_bg", "ok_border", "ok_title", "upload_bg", "upload_border",
        "btn_border", "track", "shadow",
    ]
    variables = "".join(f"--{n.replace('_', '-')}: {theme[n]};" for n in names)
    return f"<style>:root {{{variables}}}{_CSS}</style>"


def apply_chart_style():
    """Gaya grafik matplotlib yang seragam di semua halaman, mengikuti tema aktif."""
    from cycler import cycler

    c = COLORS
    plt.rcParams.update({
        "figure.facecolor": c["card"],
        "axes.facecolor": c["card"],
        "savefig.facecolor": c["card"],
        "text.color": c["text"],
        "axes.edgecolor": c["axis"],
        "axes.labelcolor": c["muted"],
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": c["text"],
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=[c["primary"], c["arima"], c["es"], c["gray"]]),
        "grid.color": c["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": c["muted"],
        "ytick.color": c["muted"],
        "font.size": 10,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"],
        "legend.frameon": True,
        "legend.facecolor": c["card"],
        "legend.framealpha": 0.95,
        "legend.edgecolor": c["border"],
        "legend.labelcolor": c["text"],
        "lines.linewidth": 2,
        "lines.markersize": 6,
    })


def apply_custom_css():
    """Dipanggil tepat setelah st.set_page_config di setiap halaman."""
    theme = THEMES[_theme_mode()]
    COLORS.clear()
    COLORS.update(theme)
    st.markdown(_theme_css(theme), unsafe_allow_html=True)
    apply_chart_style()


def _get_logo_html() -> str:
    """Cari logo kustom di folder assets/. Jika tidak ada, tampilkan badge KTP default."""
    assets_dir = Path(__file__).parent / "assets"
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".svg", ".bmp"}
    if assets_dir.exists():
        for file in sorted(assets_dir.iterdir()):
            if file.suffix.lower() in valid_exts:
                ext = file.suffix.lower().lstrip(".")
                mime = "image/svg+xml" if ext == "svg" else f"image/{ext}"
                b64 = base64.b64encode(file.read_bytes()).decode()
                return f'<img class="brand-logo" src="data:{mime};base64,{b64}" alt="Logo">'
    return '<div class="brand-mark">KTP</div>'


def render_sidebar():
    """Sidebar: identitas aplikasi, navigasi langkah, dan status data."""
    visited = st.session_state.get("visited", set())
    logo_html = _get_logo_html()
    with st.sidebar:
        st.markdown(
            f'<div class="brand">{logo_html}<div>'
            '<div class="brand-title">Prediksi Pengajuan KTP</div>'
            '<div class="brand-sub">ARIMA vs Holt-Winters</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        for idx, (path, label, icon) in enumerate(STEPS):
            label = SIDEBAR_LABELS.get(idx, label)
            text = label if idx == 0 else f"{idx} · {label}"
            if idx > 0 and idx in visited:
                icon = ":material/check_circle:"
            st.page_link(path, label=text, icon=icon)

        st.markdown("---")
        if "df" in st.session_state:
            d = st.session_state["df"]
            st.markdown(
                '<div class="data-chip"><b>Data aktif</b><br>'
                f'{len(d)} bulan<br>'
                f'{bulan(d.index.min())} – {bulan(d.index.max())}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="data-chip">Belum ada data. Upload file di Beranda.</div>', unsafe_allow_html=True)


def page_header(step: int, title: str, description: str):
    """Header halaman: lencana langkah, judul, deskripsi, dan progress bar."""
    visited = st.session_state.setdefault("visited", set())
    visited.add(step)
    render_sidebar()

    segs = "".join(
        f'<div class="step-seg {"now" if i == step else "done" if i < step else ""}"></div>'
        for i in range(1, TOTAL_STEPS + 1)
    )
    st.markdown(
        '<div class="page-hero">'
        f'<div class="step-badge">Langkah {step} dari {TOTAL_STEPS}</div>'
        f'<h1 class="page-title">{title}</h1>'
        f'<p class="page-desc">{description}</p>'
        f'<div class="step-track">{segs}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def callout(text: str, title: str = "Cara membaca", kind: str = "tip"):
    """Kotak penjelasan lembut. kind: tip (biru), note (oranye), ok (hijau)."""
    cls = "" if kind == "tip" else f" {kind}"
    st.markdown(
        f'<div class="callout{cls}"><div class="callout-title">{title}</div>{text}</div>',
        unsafe_allow_html=True,
    )


def nav_footer(step: int):
    """Tombol sebelumnya / lanjut di akhir halaman."""
    st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)
    left, _, right = st.columns([2, 1, 2])
    if step > 0:
        path, label, _icon = STEPS[step - 1]
        with left:
            st.page_link(path, label=f"Sebelumnya: {label}", icon=":material/arrow_back:")
    if step < TOTAL_STEPS:
        path, label, _icon = STEPS[step + 1]
        with right:
            st.page_link(path, label=f"Lanjut: {label}", icon=":material/arrow_forward:")

_DATE_NAMES = {"bulantahun", "tahunbulan", "bulan", "periode", "tanggal", "waktu", "date", "month"}
_VALUE_NAMES = {"ktp", "jumlah", "jumlahktp", "jumlahpengajuan", "pengajuan", "volume", "nilai", "total"}
_BULAN_ID = {"januari": "jan", "februari": "feb", "pebruari": "feb", "maret": "mar", "april": "apr", "mei": "may",
             "juni": "jun", "juli": "jul", "agustus": "aug", "agu": "aug", "agt": "aug", "september": "sep",
             "oktober": "oct", "okt": "oct", "november": "nov", "nop": "nov", "desember": "dec", "des": "dec"}


def normalize_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Kenali kolom tanggal dan nilai walaupun judulnya terpotong baris, beda huruf, atau memakai nama lain."""
    import re
    df = raw_df.copy()
    rename = {}
    for c in df.columns:
        key = re.sub(r"[^a-z]", "", str(c).lower())
        if key in _DATE_NAMES and "Bulan-Tahun" not in rename.values():
            rename[c] = "Bulan-Tahun"
        elif key in _VALUE_NAMES and "KTP" not in rename.values():
            rename[c] = "KTP"
    df = df.rename(columns=rename)
    if "Bulan-Tahun" not in df.columns or "KTP" not in df.columns:
        found = ", ".join(repr(str(c).replace("\n", " ")) for c in raw_df.columns)
        raise ValueError(f"File harus memiliki kolom 'Bulan-Tahun' dan 'KTP'. Kolom yang ditemukan: {found}.")
    return df


def parse_bulan(values: pd.Series) -> pd.Series:
    """Ubah isi kolom Bulan-Tahun menjadi tanggal awal bulan, termasuk teks berbahasa Indonesia seperti 'Mei-2026'."""
    import re
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = values
    else:
        def fix(v):
            if isinstance(v, str):
                s = v.strip().lower()
                for idn, eng in sorted(_BULAN_ID.items(), key=lambda kv: -len(kv[0])):
                    s = re.sub(rf"\b{idn}\b", eng, s)
                return s
            return v
        parsed = pd.to_datetime(values.map(fix), errors="coerce")
    return parsed.dt.to_period("M").dt.to_timestamp()


def data_quality(raw_df: pd.DataFrame) -> dict:
    """Laporan pemeriksaan data mentah sebelum dibersihkan (dipakai di Beranda dan halaman EDA)."""
    df = normalize_columns(raw_df)
    empty = int(df[["Bulan-Tahun", "KTP"]].isna().any(axis=1).sum())
    valid = df.dropna(subset=["Bulan-Tahun", "KTP"]).copy()
    valid["Bulan-Tahun"] = parse_bulan(valid["Bulan-Tahun"])
    valid = valid.dropna(subset=["Bulan-Tahun"])
    valid["KTP"] = pd.to_numeric(valid["KTP"], errors="coerce")
    non_numeric = int(valid["KTP"].isna().sum())
    valid = valid.dropna(subset=["KTP"])
    dup = valid["Bulan-Tahun"].duplicated(keep="first")
    full = pd.date_range(valid["Bulan-Tahun"].min(), valid["Bulan-Tahun"].max(), freq="MS")
    missing = [d for d in full if d not in set(valid["Bulan-Tahun"])]
    return {
        "rows_raw": len(df),
        "empty_rows": empty,
        "non_numeric": non_numeric,
        "duplicate_months": [d.strftime("%Y-%m") for d in valid.loc[dup, "Bulan-Tahun"]],
        "missing_months": [d.strftime("%Y-%m") for d in missing],
        "negative": int((valid["KTP"] < 0).sum()),
        "rows_clean": int(len(valid) - dup.sum()),
    }


def iqr_outliers(series: pd.Series) -> dict:
    """Deteksi outlier dengan Interquartile Range: di luar [Q1 - 1,5 IQR, Q3 + 1,5 IQR]."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = series[(series < low) | (series > high)]
    return {"q1": q1, "q2": series.median(), "q3": q3, "iqr": iqr, "low": low, "high": high, "outliers": out}


def safety_stock_plan(forecast: pd.Series, residuals: pd.Series, z: float) -> pd.DataFrame:
    """Rekomendasi stok: prediksi + stok pengaman, stok pengaman = z x simpangan baku residual model."""
    sigma = float(np.std(residuals.dropna(), ddof=1))
    ss = z * sigma
    return pd.DataFrame({
        "Prediksi": forecast.values,
        "Stok Pengaman": ss,
        "Rekomendasi Blangko": np.ceil(forecast.values + ss),
    }, index=forecast.index), sigma


def clean_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    # Kenali kolom walaupun judulnya terpotong baris / beda nama
    df = normalize_columns(raw_df)

    # Hapus baris kosong (seperti baris pertama yang NaN di Sheet2)
    df = df.dropna(subset=["Bulan-Tahun", "KTP"]).copy()
    df["Bulan-Tahun"] = parse_bulan(df["Bulan-Tahun"])
    bad_dates = int(df["Bulan-Tahun"].isna().sum())
    if bad_dates == len(df):
        raise ValueError("Isi kolom 'Bulan-Tahun' tidak dapat dibaca sebagai tanggal. Gunakan format seperti 2026-01-01 atau Jan-2026.")
    df = df.dropna(subset=["Bulan-Tahun"])
    df["KTP"] = pd.to_numeric(df["KTP"], errors="coerce")
    df = df.dropna(subset=["KTP"])

    # Jika ada bulan ganda, ambil baris pertama
    df = df.sort_values("Bulan-Tahun").drop_duplicates("Bulan-Tahun", keep="first").set_index("Bulan-Tahun")
    df = df[["KTP"]]
    full = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    missing = [d.strftime("%Y-%m") for d in full if d not in df.index]
    if missing:
        daftar = ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
        raise ValueError(f"Ada bulan yang hilang di tengah data: {daftar}. Lengkapi dulu agar deret waktu berurutan.")
    df.index.freq = "MS"
    return df

def adf_test(series: pd.Series) -> dict:
    res = adfuller(series.dropna())
    return {
        "statistic": res[0],
        "p_value": res[1],
        "used_lag": res[2],
        "n_obs": res[3],
        "critical_values": res[4],
    }


def determine_d(train: pd.Series, alpha: float = 0.05) -> tuple:
    """Orde differencing (d) dari uji ADF pada data training: 0 jika stasioner, selain itu 1.

    Nilai AIC hanya sebanding antar model dengan d yang sama, sehingga d ditentukan
    lebih dulu lewat ADF, baru p dan q dipilih dengan AIC.
    """
    p_value = adf_test(train)["p_value"]
    return (0 if p_value < alpha else 1), p_value


def candidate_orders_for_d(d: int) -> list:
    return [order for order in CANDIDATE_ORDERS if order[1] == d]

def ljung_box(residuals: pd.Series, model_df: int) -> dict:
    """Uji Ljung-Box residual. Lag minimal model_df + 1 agar derajat bebas tetap positif."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    residuals = residuals.dropna()
    lag = max(min(6, max(1, len(residuals) // 3)), model_df + 1)
    res = acorr_ljungbox(residuals, lags=[lag], model_df=model_df, return_df=True)
    return {"lag": lag, "model_df": model_df,
            "stat": float(res["lb_stat"].iloc[0]), "p_value": float(res["lb_pvalue"].iloc[0])}


def es_param_count(trend=None, seasonal=None) -> int:
    """Jumlah parameter pemulusan ES yang diestimasi: alpha (+ beta jika ada trend, + gamma jika musiman)."""
    return 1 + (trend is not None) + (seasonal is not None)


def calculate_metrics(actual: pd.Series, forecast: pd.Series) -> tuple:
    actual_arr = np.array(actual, dtype=float)
    forecast_arr = np.array(forecast, dtype=float)
    mae = mean_absolute_error(actual_arr, forecast_arr)
    rmse = np.sqrt(mean_squared_error(actual_arr, forecast_arr))
    # Hindari pembagian dengan nol
    non_zero = actual_arr != 0
    mape = np.mean(np.abs((actual_arr[non_zero] - forecast_arr[non_zero]) / actual_arr[non_zero])) * 100
    return mae, rmse, mape

def fit_arima(series: pd.Series, order: tuple):
    model = ARIMA(series, order=order)
    return model.fit()

def evaluate_model(train: pd.Series, test: pd.Series, order: tuple) -> dict:
    p, d, q = order
    try:
        fitted = fit_arima(train, order)
        fc = fitted.forecast(steps=len(test))
        mae, rmse, mape = calculate_metrics(test, fc)
        lb = ljung_box(fitted.resid.iloc[d:], p + q)
        return {
            "Model": f"ARIMA({p},{d},{q})",
            "p": p, "d": d, "q": q,
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            "Ljung-Box p": lb["p_value"],
            "White Noise": lb["p_value"] > 0.05,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE (%)": mape,
            "Status": "Berhasil",
        }
    except Exception as e:
        return {
            "Model": f"ARIMA({p},{d},{q})",
            "p": p, "d": d, "q": q,
            "AIC": np.nan, "BIC": np.nan, "Ljung-Box p": np.nan, "White Noise": False,
            "MAE": np.nan, "RMSE": np.nan, "MAPE (%)": np.nan,
            "Status": f"Gagal ({e})",
        }

def fit_es(series: pd.Series, trend=None, seasonal=None, seasonal_periods=None):
    model = ExponentialSmoothing(
        series,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    return model.fit(optimized=True)

def evaluate_es(train: pd.Series, test: pd.Series, trend=None, seasonal=None, seasonal_periods=None, label="") -> dict:
    if not label:
        t_str = f"Trend={trend}" if trend else "Tanpa Trend"
        s_str = f"Seasonal={seasonal}({seasonal_periods})" if seasonal else "Tanpa Musiman"
        label = f"{t_str}, {s_str}"
    try:
        fitted = fit_es(train, trend=trend, seasonal=seasonal, seasonal_periods=seasonal_periods)
        fc = fitted.forecast(steps=len(test))
        mae, rmse, mape = calculate_metrics(test, fc)
        return {
            "Konfigurasi": label,
            "trend": trend,
            "seasonal": seasonal,
            "seasonal_periods": seasonal_periods,
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE (%)": mape,
            "forecast": pd.Series(fc.values, index=test.index),
            "Status": "Berhasil",
        }
    except Exception as e:
        return {
            "Konfigurasi": label,
            "trend": trend,
            "seasonal": seasonal,
            "seasonal_periods": seasonal_periods,
            "AIC": np.nan, "BIC": np.nan,
            "MAE": np.nan, "RMSE": np.nan, "MAPE (%)": np.nan,
            "forecast": None,
            "Status": f"Gagal ({e})",
        }

def interpretation_mape(mape: float) -> str:
    if mape < 10:
        return "Sangat Baik (< 10%)"
    elif mape < 20:
        return "Baik (10% - 20%)"
    elif mape < 50:
        return "Cukup / Layak (20% - 50%)"
    else:
        return "Kurang Akurat (> 50%)"