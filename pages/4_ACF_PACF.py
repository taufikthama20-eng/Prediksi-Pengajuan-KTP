import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf
from utils import apply_custom_css, page_header, callout, nav_footer, determine_d, COLORS

st.set_page_config(page_title="4 - ACF & PACF", layout="wide")
apply_custom_css()

page_header(
    4, "ACF dan PACF",
    "Grafik autokorelasi membantu menduga orde model ARIMA: ACF untuk komponen MA (q) dan PACF untuk komponen AR (p). "
    "Grafik dibaca pada data yang sudah stasioner, yaitu data yang benar-benar dipakai model."
)

if "df" not in st.session_state:
    st.warning("Silakan upload data terlebih dahulu di halaman utama (Beranda).")
    st.stop()

df = st.session_state["df"]


def correlations(series):
    """ACF, PACF, batas signifikansi 95%, dan daftar lag yang signifikan."""
    series = series.dropna()
    max_lag = min(12, len(series) // 2 - 1)
    if max_lag < 2:
        return None
    a = acf(series, nlags=max_lag, fft=False)
    p = pacf(series, nlags=max_lag, method="ywm")
    bound = 1.96 / np.sqrt(len(series))
    sig_a = [i for i in range(1, len(a)) if abs(a[i]) > bound]
    sig_p = [i for i in range(1, len(p)) if abs(p[i]) > bound]
    return {"acf": a, "pacf": p, "bound": bound, "sig_acf": sig_a, "sig_pacf": sig_p, "n": len(series)}


def plot_correlation(values, bound, title, ylabel, color):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhspan(-bound, bound, color=COLORS["primary_soft"], alpha=0.8, label="Area tidak signifikan (95%)")
    markerline, stemlines, _ = ax.stem(range(len(values)), values, basefmt=" ")
    plt.setp(stemlines, color=color, linewidth=1.8)
    plt.setp(markerline, color=color, markersize=6)
    ax.axhline(0, color=COLORS["gray"], linewidth=1)
    ax.axhline(bound, color=COLORS["arima"], linestyle="--", linewidth=1)
    ax.axhline(-bound, color=COLORS["arima"], linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Lag (bulan)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(values)))
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.6)
    plt.tight_layout()
    return fig


def show_block(res, label, color):
    c1, c2 = st.columns(2)
    with c1:
        fig = plot_correlation(res["acf"], res["bound"], f"ACF, {label}", "ACF", color)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig = plot_correlation(res["pacf"], res["bound"], f"PACF, {label}", "PACF", color)
        st.pyplot(fig)
        plt.close(fig)
    m1, m2, m3 = st.columns(3)
    m1.metric("Batas Signifikansi 95%", f"± {res['bound']:.3f}", help=f"1,96 / akar({res['n']} data)")
    m2.metric("Lag ACF Signifikan", ", ".join(map(str, res["sig_acf"])) if res["sig_acf"] else "Tidak ada")
    m3.metric("Lag PACF Signifikan", ", ".join(map(str, res["sig_pacf"])) if res["sig_pacf"] else "Tidak ada")


original = correlations(df["KTP"])
if original is None:
    st.warning("Data terlalu sedikit untuk menghitung ACF/PACF.")
    st.stop()

if "train" in st.session_state:
    train = st.session_state["train"]
    d, _ = determine_d(train)
    model_series = train.diff().dropna() if d == 1 else train
    label = (f"data training setelah differencing (d = 1, {len(model_series)} data)" if d == 1
             else f"data training (d = 0, {len(model_series)} data)")
    used = correlations(model_series)

    st.header("ACF dan PACF Data yang Dipakai Model")
    st.caption(f"Orde d = {d} mengikuti hasil uji ADF pada data training (halaman 3 dan 6).")
    show_block(used, label, COLORS["primary"])

    def hint(lags):
        return min(max(lags), 2) if lags else 0

    p_hint, q_hint = hint(used["sig_pacf"]), hint(used["sig_acf"])
    if used["sig_acf"] or used["sig_pacf"]:
        text = (f"PACF signifikan pada lag <b>{', '.join(map(str, used['sig_pacf'])) or '-'}</b> dan ACF signifikan pada lag "
                f"<b>{', '.join(map(str, used['sig_acf'])) or '-'}</b>. Petunjuk awal orde model: sekitar "
                f"<b>ARIMA({p_hint}, {d}, {q_hint})</b>. Semua kombinasi p dan q dari 0 sampai 2 tetap diuji, lalu "
                "model akhir dipilih dengan AIC terendah dan uji Ljung-Box di halaman 6.")
        if d == 1:
            text += (" <br><b>Catatan:</b> differencing pada data yang cenderung acak dengan sendirinya menghasilkan "
                     "korelasi negatif pada lag 1, sehingga sebagian pola ini merupakan efek dari differencing, "
                     "bukan pola kuat pada data asli.")
        callout(text, title="Cara membaca", kind="tip")
    else:
        callout(
            "Tidak ada lag yang signifikan: data cenderung acak (white noise). Semua kombinasi p dan q dari 0 sampai 2 "
            f"tetap diuji dengan d = {d}, lalu model akhir dipilih dengan AIC terendah dan uji Ljung-Box di halaman 6.",
            title="Cara membaca", kind="note",
        )

    st.header("Pembanding: ACF dan PACF Seluruh Data Asli")
    st.caption(f"Seluruh {original['n']} bulan tanpa differencing, untuk melihat sifat data secara umum.")
    show_block(original, "seluruh data asli", COLORS["gray"])
    if not (original["sig_acf"] or original["sig_pacf"]):
        st.caption("Pada data asli tidak ada lag yang signifikan, sehingga secara umum pola pengajuan KTP cenderung acak.")
else:
    st.header("ACF dan PACF Seluruh Data Asli")
    show_block(original, "seluruh data asli", COLORS["primary"])
    callout(
        "Grafik ini memakai seluruh data asli. Setelah data dibagi di halaman <b>5 - Split Data</b>, kembali ke halaman ini "
        "untuk melihat ACF/PACF data training yang benar-benar dipakai model (sudah di-differencing jika d = 1).",
        title="Langkah berikutnya", kind="note",
    )

callout(
    "Batang yang <b>keluar dari area biru</b> (melewati garis putus-putus) berarti autokorelasi pada lag itu signifikan. "
    "Jika ACF terpotong setelah lag q, itu petunjuk komponen <b>MA(q)</b>. Jika PACF terpotong setelah lag p, itu petunjuk "
    "komponen <b>AR(p)</b>. Jika hampir semua batang berada di dalam area biru, data cenderung acak (white noise).",
    title="Panduan umum",
)

nav_footer(4)
