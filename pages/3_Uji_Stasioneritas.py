import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from utils import adf_test, apply_custom_css, page_header, callout, nav_footer, bulan, COLORS

st.set_page_config(page_title="3 - Uji Stasioneritas", layout="wide")
apply_custom_css()

page_header(
    3, "Uji Stasioneritas ADF",
    "Data deret waktu dikatakan stasioner jika rata-rata dan ragamnya relatif stabil. "
    "Uji Augmented Dickey-Fuller (ADF) dipakai untuk memeriksa hal ini sebelum memodelkan ARIMA."
)

if "df" not in st.session_state:
    st.warning("Silakan upload data terlebih dahulu di halaman utama (Beranda).")
    st.stop()

df = st.session_state["df"]

adf = adf_test(df["KTP"])
stationary = adf["p_value"] < 0.05

col1, col2, col3 = st.columns(3)
col1.metric("ADF Statistic", f"{adf['statistic']:.4f}")
col2.metric("p-value", f"{adf['p_value']:.8f}")
with col3:
    if stationary:
        st.success("Data stasioner")
    else:
        st.warning("Data belum stasioner")

st.header("Hipotesis dan Keputusan")

h1, h2 = st.columns(2)
with h1:
    callout("<b>H₀</b>: data tidak stasioner (memiliki akar unit).<br><b>H₁</b>: data stasioner.",
            title="Hipotesis")
with h2:
    if stationary:
        callout(
            "p-value &lt; 0,05, sehingga H₀ ditolak. Data dapat dianggap <b>stasioner</b>, "
            "jadi differencing (d) tidak wajib.",
            title="Keputusan", kind="ok",
        )
    else:
        callout(
            "p-value ≥ 0,05, sehingga H₀ tidak ditolak. Data <b>belum stasioner</b>, "
            "jadi differencing (d = 1) perlu dipertimbangkan.",
            title="Keputusan", kind="note",
        )

st.header("Nilai Kritis")
crit = pd.DataFrame({
    "Tingkat Signifikansi": list(adf["critical_values"].keys()),
    "Nilai Kritis": [round(v, 4) for v in adf["critical_values"].values()],
})
crit["Statistik ADF lebih kecil?"] = [
    "Ya" if adf["statistic"] < v else "Tidak" for v in adf["critical_values"].values()
]
st.dataframe(crit, width="stretch", hide_index=True)
st.caption("Data stasioner jika statistik ADF lebih kecil (lebih negatif) daripada nilai kritis.")

callout(
    "Uji di halaman ini memakai <b>seluruh data</b> untuk menggambarkan sifat data secara umum. "
    "Pada halaman <b>6 - Model ARIMA</b>, uji ADF diulang hanya pada <b>data training</b> untuk menentukan orde d, "
    "agar data testing tidak ikut dipakai saat membangun model. Karena jumlah datanya berbeda, p-value kedua uji "
    "bisa berbeda; yang menentukan model adalah hasil pada data training.",
    title="Catatan", kind="note",
)

# ---------------------------------------------------------------- Differencing
st.header("Differencing dan Uji ADF Ulang")
st.caption("Differencing mengubah data menjadi selisih antarbulan (Y't = Yt - Yt-1). Langkah ini dipakai jika data "
           "belum stasioner; jumlah differencing yang diperlukan menjadi nilai d pada ARIMA(p, d, q).")

ktp = df["KTP"]
diff = ktp.diff().dropna()
adf_diff = adf_test(diff)
diff_tbl = pd.DataFrame({
    "Data": ["Data asli (d = 0)", "Setelah differencing 1 kali (d = 1)"],
    "Statistik ADF": [adf["statistic"], adf_diff["statistic"]],
    "p-value": [adf["p_value"], adf_diff["p_value"]],
})
diff_tbl["Kesimpulan"] = np.where(diff_tbl["p-value"] < 0.05, "Stasioner", "Belum stasioner")
diff_tbl["p-value"] = ["< 0,0001" if v < 0.0001 else f"{v:.4f}".replace(".", ",") for v in diff_tbl["p-value"]]
st.dataframe(diff_tbl.style.format({"Statistik ADF": "{:.4f}"}), width="stretch", hide_index=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.8))
ax1.plot(ktp.index, ktp.values, marker="o", markersize=4, color=COLORS["primary"])
ax1.axhline(ktp.mean(), color=COLORS["gray"], linestyle=":", linewidth=1.2)
ax1.set_title("Data Asli (d = 0)")
ax1.set_ylabel("Jumlah KTP")
ax2.plot(diff.index, diff.values, marker="o", markersize=4, color=COLORS["arima"])
ax2.axhline(0, color=COLORS["gray"], linestyle=":", linewidth=1.2)
ax2.set_title("Setelah Differencing 1 Kali (d = 1)")
ax2.set_ylabel("Selisih antarbulan")
for ax in (ax1, ax2):
    ax.grid(True, alpha=0.6)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

with st.expander("Contoh perhitungan differencing (6 bulan pertama)"):
    head = pd.DataFrame({
        "Bulan": bulan(ktp.index[:7], True),
        "Yt (KTP)": ktp.values[:7].astype(int),
        "Yt-1 (bulan sebelumnya)": [None] + list(ktp.values[:6].astype(int)),
        "Y't = Yt - Yt-1": [None] + list(np.diff(ktp.values[:7]).astype(int)),
    })
    st.dataframe(head, width="stretch", hide_index=True)

full_text = "Pada <b>seluruh data</b>, data asli " + ("<b>sudah stasioner</b>." if stationary else "<b>belum stasioner</b>.")

if "train" in st.session_state:
    # Orde d final ditentukan dari data training (sama seperti di halaman 6)
    train = st.session_state["train"]
    adf_tr = adf_test(train)
    adf_tr_diff = adf_test(train.diff().dropna())
    d_final = 0 if adf_tr["p_value"] < 0.05 else 1
    st.markdown(f"**Uji ADF pada data training ({len(train)} bulan, dipakai untuk membangun model)**")
    tr_tbl = pd.DataFrame({
        "Data training": ["Data asli (d = 0)", "Setelah differencing 1 kali (d = 1)"],
        "Statistik ADF": [adf_tr["statistic"], adf_tr_diff["statistic"]],
        "p-value": [adf_tr["p_value"], adf_tr_diff["p_value"]],
    })
    tr_tbl["Kesimpulan"] = np.where(tr_tbl["p-value"] < 0.05, "Stasioner", "Belum stasioner")
    tr_tbl["p-value"] = ["< 0,0001" if v < 0.0001 else f"{v:.4f}".replace(".", ",") for v in tr_tbl["p-value"]]
    st.dataframe(tr_tbl.style.format({"Statistik ADF": "{:.4f}"}), width="stretch", hide_index=True)
    if d_final == 0:
        msg = ("Data training juga sudah stasioner, sehingga differencing <b>tidak diperlukan</b> dan orde <b>d = 0</b> "
               "dipakai pada halaman 6. Differencing yang tidak perlu justru menambah pola semu dan dapat memperbesar error.")
    else:
        msg = ("Namun data training <b>belum stasioner</b> (p-value ≥ 0,05) dan menjadi stasioner setelah differencing "
               "satu kali, sehingga orde <b>d = 1</b> dipakai pada halaman 6. Perbedaan ini terjadi karena data training "
               "tidak memuat bulan-bulan terakhir yang dipakai sebagai data testing.")
    callout(full_text + " " + msg, title=f"Keputusan orde d = {d_final}", kind="ok" if d_final == 0 else "note")
else:
    callout(
        full_text + " Orde d yang dipakai model ditentukan dari <b>data training</b> setelah pembagian data di halaman "
        "<b>5 - Split Data</b>. Kembali ke halaman ini setelah itu untuk melihat keputusan d final.",
        title="Keputusan orde d", kind="note",
    )

nav_footer(3)
