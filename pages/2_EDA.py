import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from utils import bulan, apply_custom_css, page_header, callout, nav_footer, iqr_outliers, COLORS

st.set_page_config(page_title="2 - EDA", layout="wide")
apply_custom_css()

page_header(
    2, "Exploratory Data Analysis (EDA)",
    "Memeriksa kualitas data, statistik deskriptif, data tidak wajar (outlier) dengan metode IQR, "
    "sebaran data, dan pola per bulan sebelum data dimodelkan."
)

if "df" not in st.session_state:
    st.warning("Silakan upload data terlebih dahulu di halaman utama (Beranda).")
    st.stop()

df = st.session_state["df"]
ktp = df["KTP"]
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

# ---------------------------------------------------------------- 1. Kualitas data
st.header("1. Pemeriksaan Kualitas Data")
q = st.session_state.get("quality")
if q is None:
    st.info("Upload ulang file di Beranda untuk melihat laporan pemeriksaan data mentah.")
else:
    def status(ok):
        return "Aman" if ok else "Perlu dicek"
    qtbl = pd.DataFrame([
        ["Baris dibaca dari file", q["rows_raw"], "-"],
        ["Baris kosong (dihapus)", q["empty_rows"], "Aman" if q["empty_rows"] == 0 else "Dibersihkan otomatis"],
        ["Nilai KTP bukan angka (dihapus)", q["non_numeric"], "Aman" if q["non_numeric"] == 0 else "Dibersihkan otomatis"],
        ["Bulan ganda / duplikat", len(q["duplicate_months"]), status(not q["duplicate_months"])],
        ["Bulan hilang di tengah periode", len(q["missing_months"]), status(not q["missing_months"])],
        ["Nilai negatif", q["negative"], status(q["negative"] == 0)],
        ["Bulan siap dianalisis", q["rows_clean"], "-"],
    ], columns=["Pemeriksaan", "Jumlah", "Status"])
    st.dataframe(qtbl, width="stretch", hide_index=True)
    if q["duplicate_months"] or q["missing_months"]:
        st.warning(
            (f"Bulan ganda: {', '.join(q['duplicate_months'])}. " if q["duplicate_months"] else "")
            + (f"Bulan hilang: {', '.join(q['missing_months'])}." if q["missing_months"] else "")
        )
    else:
        st.success("Data lengkap dan berurutan: tidak ada bulan ganda maupun bulan yang hilang.")

# ---------------------------------------------------------------- 2. Statistik deskriptif
st.header("2. Statistik Deskriptif")
desc = pd.DataFrame([
    ["Jumlah data", f"{len(ktp)} bulan"],
    ["Rata-rata", f"{ktp.mean():.2f}"],
    ["Median", f"{ktp.median():.2f}"],
    ["Simpangan baku", f"{ktp.std():.2f}"],
    ["Koefisien variasi", f"{ktp.std() / ktp.mean() * 100:.1f}%"],
    ["Minimum", f"{ktp.min():.0f} ({bulan(ktp.idxmin())})"],
    ["Maksimum", f"{ktp.max():.0f} ({bulan(ktp.idxmax())})"],
], columns=["Statistik", "Nilai"])
c1, c2 = st.columns([2, 3], gap="large")
with c1:
    st.dataframe(desc, width="stretch", hide_index=True)
with c2:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(ktp.values, bins=8, color=COLORS["primary"], edgecolor=COLORS["card"], alpha=0.9)
    ax.axvline(ktp.mean(), color=COLORS["arima"], linestyle="--", linewidth=1.4, label=f"Rata-rata {ktp.mean():.1f}")
    ax.set_title("Sebaran Volume Pengajuan KTP")
    ax.set_xlabel("Jumlah KTP per bulan")
    ax.set_ylabel("Banyaknya bulan")
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
callout(
    "Koefisien variasi menunjukkan seberapa besar naik-turun data dibanding rata-ratanya. "
    "Di atas 30% berarti data <b>sangat fluktuatif</b>, sehingga lebih sulit diprediksi dengan tepat."
)

# ---------------------------------------------------------------- 3. Outlier IQR
st.header("3. Deteksi Outlier (Metode IQR)")
o = iqr_outliers(ktp)
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Q1 (Kuartil 1)", f"{o['q1']:.2f}")
m2.metric("Q3 (Kuartil 3)", f"{o['q3']:.2f}")
m3.metric("Batas Bawah", f"{o['low']:.2f}", help="Q1 - 1,5 x IQR")
m4.metric("Batas Atas", f"{o['high']:.2f}", help="Q3 + 1,5 x IQR")
m5.metric("Jumlah Outlier", f"{len(o['outliers'])} bulan")

c3, c4 = st.columns([3, 2], gap="large")
with c3:
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.boxplot(ktp.values, vert=False, widths=0.5, patch_artist=True,
               boxprops=dict(facecolor=COLORS["primary_soft"], color=COLORS["primary"]),
               medianprops=dict(color=COLORS["arima"], linewidth=2),
               whiskerprops=dict(color=COLORS["primary"]), capprops=dict(color=COLORS["primary"]),
               flierprops=dict(marker="o", markerfacecolor=COLORS["arima"], markeredgecolor=COLORS["arima"]))
    ax.set_yticks([])
    ax.set_xlabel("Jumlah KTP per bulan")
    ax.set_title("Boxplot Volume Pengajuan KTP")
    ax.grid(True, axis="x", alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
with c4:
    if len(o["outliers"]):
        st.dataframe(pd.DataFrame({"Bulan": bulan(o["outliers"].index, True), "Jumlah KTP": o["outliers"].values.astype(int),
                                   "Posisi": np.where(o["outliers"].values > o["high"], "Di atas batas", "Di bawah batas")}),
                     width="stretch", hide_index=True)
    else:
        st.success("Tidak ada outlier: semua nilai berada di antara batas bawah dan batas atas.")
if len(o["outliers"]):
    callout(
        "Outlier <b>tidak dihapus</b> karena merupakan kondisi nyata pengajuan, bukan kesalahan pencatatan. "
        "Penyebab lonjakan tersebut sebaiknya dikonfirmasi ke pihak kecamatan (misalnya program perekaman atau kebijakan tertentu).",
        title="Penanganan outlier", kind="note",
    )
else:
    callout(
        f"Walaupun ada bulan dengan pengajuan tinggi (maksimum {ktp.max():.0f}), nilainya masih di bawah batas atas "
        f"{o['high']:.2f}, sehingga <b>tidak ada data yang perlu ditandai sebagai tidak wajar</b>. Seluruh data dipakai apa adanya.",
        title="Penanganan outlier", kind="ok",
    )

# ---------------------------------------------------------------- 4. Pola per bulan
st.header("4. Pola per Bulan (Musiman)")
pivot = pd.DataFrame({"tahun": df.index.year, "bulan": df.index.month, "KTP": ktp.values})
fig, ax = plt.subplots(figsize=(12, 4.2))
palette = [COLORS["primary"], COLORS["es"], COLORS["arima"], COLORS["gray"]]
for i, (yr, g) in enumerate(pivot.groupby("tahun")):
    ax.plot(g["bulan"], g["KTP"], marker="o", linewidth=1.6, color=palette[i % len(palette)], label=str(yr))
avg = pivot.groupby("bulan")["KTP"].mean()
ax.plot(avg.index, avg.values, color=COLORS["text"], linewidth=2.6, linestyle="--", label="Rata-rata")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(BULAN)
ax.set_title("Volume Pengajuan KTP per Bulan Kalender, Dibandingkan Antar Tahun")
ax.set_ylabel("Jumlah KTP")
ax.grid(True, alpha=0.6)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(pivot["tahun"].unique()) + 1)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

if pivot["tahun"].nunique() >= 2:
    corr = pivot.pivot(index="bulan", columns="tahun", values="KTP").corr().values
    mean_corr = float(np.nanmean(corr[np.triu_indices_from(corr, k=1)]))
    peak = BULAN[int(avg.idxmax()) - 1]
    if mean_corr > 0.5:
        msg = f"Pola antar tahun <b>cukup mirip</b> (korelasi rata-rata {mean_corr:.2f}), menandakan ada pola musiman."
    else:
        msg = (f"Pola antar tahun <b>tidak konsisten</b> (korelasi rata-rata {mean_corr:.2f}): bulan yang ramai berbeda-beda "
               "tiap tahun, sehingga tidak ada pola musiman yang kuat.")
    callout(msg + f" Rata-rata tertinggi jatuh pada bulan {peak}.", title="Cara membaca")

nav_footer(2)
