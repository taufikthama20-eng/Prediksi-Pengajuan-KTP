import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from utils import bulan, apply_custom_css, page_header, callout, nav_footer, COLORS

st.set_page_config(page_title="1 - Data Historis", layout="wide")
apply_custom_css()

page_header(
    1, "Data Historis",
    "Tinjau data volume pengajuan KTP yang diunggah: ringkasan statistik, total per tahun, dan grafik tren. "
    "Pilih periode untuk melihat tahun tertentu."
)

if "df" not in st.session_state:
    st.warning("Silakan upload data terlebih dahulu di halaman utama (Beranda).")
    st.stop()

df = st.session_state["df"]
years = sorted(df.index.year.unique())

options = ["Seluruh periode"] + [str(y) for y in years]
period = st.selectbox("Periode yang ditampilkan", options,
                      index=options.index(st.session_state.get("hist_period", "Seluruh periode"))
                      if st.session_state.get("hist_period") in options else 0)
st.session_state["hist_period"] = period

view = df if period == "Seluruh periode" else df[df.index.year == int(period)]
ktp = view["KTP"]
label = "seluruh periode" if period == "Seluruh periode" else f"tahun {period}"

col1, col2, col3, col4 = st.columns(4)
col1.metric("Jumlah Data", f"{len(view)} bulan")
col2.metric("Data Awal", bulan(view.index.min()))
col3.metric("Data Akhir", bulan(view.index.max()))
col4.metric("Total Pengajuan", f"{ktp.sum():,.0f}")

col5, col6, col7, col8 = st.columns(4)
col5.metric("Rata-rata per Bulan", f"{ktp.mean():.1f}")
col6.metric("Tertinggi", f"{ktp.max():.0f}", help=f"Terjadi pada {bulan(ktp.idxmax(), True)}")
col7.metric("Terendah", f"{ktp.min():.0f}", help=f"Terjadi pada {bulan(ktp.idxmin(), True)}")
col8.metric("Simpangan Baku", f"{ktp.std():.1f}", help="Ukuran seberapa besar data naik-turun dari rata-ratanya.")

st.header(f"Grafik Volume Pengajuan KTP ({label})")

fig, ax = plt.subplots(figsize=(12, 4.8))
ax.plot(view.index, ktp, marker="o", color=COLORS["primary"], label="Pengajuan KTP")
ax.axhline(ktp.mean(), color=COLORS["gray"], linestyle=":", linewidth=1.3, label=f"Rata-rata ({ktp.mean():.1f})")
ax.set_ylim(max(0, ktp.min() - 9), ktp.max() + 11)
ax.annotate(f"Tertinggi: {ktp.max():.0f}", (ktp.idxmax(), ktp.max()),
            textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color=COLORS["primary_dark"])
ax.annotate(f"Terendah: {ktp.min():.0f}", (ktp.idxmin(), ktp.min()),
            textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9, color=COLORS["arima"])
ax.set_title(f"Jumlah Pengajuan KTP per Bulan, {label}")
ax.set_xlabel("Periode")
ax.set_ylabel("Jumlah KTP")
ax.grid(True, alpha=0.6)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

callout(
    "Perhatikan apakah data cenderung <b>naik atau turun</b> dalam jangka panjang (tren), "
    "<b>berulang di bulan tertentu</b> (musiman), atau <b>naik-turun acak</b>. "
    "Data yang sangat fluktuatif biasanya lebih sulit diprediksi secara akurat."
)

# ---------------------------------------------------------------- Rekap per tahun
st.header("Total Pengajuan per Tahun")
st.caption("Cocokkan angka ini dengan rekap pelayanan administrasi kependudukan di kecamatan.")

yearly = df["KTP"].groupby(df.index.year).agg(["sum", "mean", "min", "max", "count"])
yearly.index.name = "Tahun"
yearly_tbl = pd.DataFrame({
    "Tahun": yearly.index.astype(str),
    "Jumlah Bulan": yearly["count"].values,
    "Total Pengajuan": yearly["sum"].round(0).astype(int).values,
    "Rata-rata per Bulan": yearly["mean"].round(1).values,
    "Terendah": yearly["min"].round(0).astype(int).values,
    "Tertinggi": yearly["max"].round(0).astype(int).values,
})

c1, c2 = st.columns([1, 1], gap="large")
with c1:
    fig2, ax2 = plt.subplots(figsize=(7, 3.6))
    colors = [COLORS["arima"] if str(y) == period else COLORS["primary"] for y in yearly.index]
    bars = ax2.bar(yearly.index.astype(str), yearly["sum"], color=colors, width=0.55)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 6, f"{b.get_height():.0f}",
                 ha="center", fontweight="bold", color=COLORS["text"])
    ax2.set_ylim(0, yearly["sum"].max() * 1.2)
    ax2.set_title("Total Pengajuan KTP per Tahun")
    ax2.set_ylabel("Jumlah KTP")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.set_axisbelow(True)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)
with c2:
    st.dataframe(yearly_tbl, width="stretch", hide_index=True)
    if len(yearly) > 1:
        first, last = yearly["sum"].iloc[0], yearly["sum"].iloc[-1]
        change = (last - first) / first * 100
        st.caption(f"Perubahan total {yearly.index[0]} ke {yearly.index[-1]}: {change:+.1f}%.")

with st.expander(f"Lihat tabel data ({label})"):
    st.dataframe(
        view.reset_index().assign(**{"Bulan-Tahun": view.index.strftime("%Y-%m")}),
        width="stretch", hide_index=True,
    )

nav_footer(1)
