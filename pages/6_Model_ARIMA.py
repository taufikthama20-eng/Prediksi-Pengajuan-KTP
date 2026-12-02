import numpy as np
import streamlit as st
import pandas as pd

from utils import (
    evaluate_model, fit_arima, interpretation_mape, determine_d, candidate_orders_for_d,
    apply_custom_css, page_header, callout, nav_footer,
)

st.set_page_config(page_title="6 - Model ARIMA", layout="wide")
apply_custom_css()

page_header(
    6, "Pemilihan Model ARIMA",
    "Orde differencing (d) ditentukan dari uji ADF, lalu kombinasi (p, q) dipilih berdasarkan AIC terendah "
    "di antara model yang residualnya white noise (uji Ljung-Box). Data testing baru dipakai untuk mengukur akurasi."
)

if "train" not in st.session_state or "test" not in st.session_state:
    st.warning("Silakan atur pembagian data training/testing terlebih dahulu di halaman **5 - Split Data**.")
    st.stop()

train = st.session_state["train"]
test = st.session_state["test"]

# ---------------------------------------------------------------- Langkah 1: tentukan d
d, adf_p = determine_d(train)

st.header("Langkah 1: Menentukan Orde Differencing (d)")

c1, c2 = st.columns([1, 2])
c1.metric("Orde d terpilih", d, help="Dari uji ADF pada data training.")
with c2:
    if d == 0:
        callout(
            f"Uji ADF pada data training menghasilkan p-value <b>{adf_p:.4f}</b> &lt; 0,05, "
            "sehingga data training sudah stasioner dan <b>tidak perlu differencing (d = 0)</b>.",
            title="Keputusan d", kind="ok",
        )
    else:
        callout(
            f"Uji ADF pada data training menghasilkan p-value <b>{adf_p:.4f}</b> ≥ 0,05, "
            "sehingga data training belum stasioner dan <b>perlu differencing satu kali (d = 1)</b>.",
            title="Keputusan d", kind="note",
        )

# ---------------------------------------------------------------- Langkah 2: pilih p, q dengan AIC
if "success_df" not in st.session_state:

    with st.spinner("Sedang menguji beberapa model ARIMA..."):
        results = [evaluate_model(train, test, order) for order in candidate_orders_for_d(d)]

    results_df = pd.DataFrame(results)
    success_df = results_df[results_df["Status"] == "Berhasil"].dropna(subset=["AIC"]).copy()

    if len(success_df) == 0:
        st.error("Tidak ada model ARIMA yang berhasil dibuat.")
        st.stop()

    # Urutkan: model yang lolos Ljung-Box (white noise) didahulukan, lalu AIC terendah
    success_df = success_df.sort_values(["White Noise", "AIC"], ascending=[False, True]).reset_index(drop=True)
    st.session_state["success_df"] = success_df

else:
    success_df = st.session_state["success_df"]

best_row = success_df.iloc[0]
best_order = (int(best_row["p"]), int(best_row["d"]), int(best_row["q"]))

st.session_state["best_row"] = best_row
st.session_state["best_order"] = best_order

st.header("Langkah 2: Memilih p dan q Berdasarkan AIC dan Uji Ljung-Box")

display_df = success_df[["Model", "AIC", "BIC", "Ljung-Box p"]].copy()
display_df["Status Residual"] = np.where(success_df["White Noise"], "White Noise", "Tidak")
display_df.insert(0, "Peringkat", range(1, len(display_df) + 1))


def highlight_best(row):
    color = "background-color: rgba(79, 111, 181, 0.25); font-weight: 600" if row["Peringkat"] == 1 else ""
    return [color] * len(row)


st.dataframe(
    display_df.style.apply(highlight_best, axis=1).format({"AIC": "{:.2f}", "BIC": "{:.2f}", "Ljung-Box p": "{:.4f}"}),
    width="stretch", hide_index=True,
)
st.caption(
    f"Kandidat: semua kombinasi p = 0-2 dan q = 0-2 dengan d = {d}. Model berstatus White Noise "
    "(Ljung-Box p > 0,05) didahulukan, lalu diurutkan dari AIC terendah. Baris berwarna menunjukkan model terpilih."
)

callout(
    "<b>AIC</b> (Akaike Information Criterion) menilai keseimbangan antara kecocokan model pada data training "
    "dan jumlah parameternya; semakin kecil semakin baik. Model dipilih <b>hanya dengan data training</b>, "
    "sehingga data testing tetap menjadi data yang benar-benar belum pernah dilihat model. "
    "AIC hanya dibandingkan antar model dengan d yang sama, karena itu d ditentukan lebih dulu lewat uji ADF. "
    "Syarat tambahan: residual harus <b>white noise</b> (Ljung-Box p &gt; 0,05), artinya tidak ada pola yang tertinggal."
)
if not bool(best_row["White Noise"]):
    st.warning("Tidak ada kandidat yang residualnya white noise; model dengan AIC terendah tetap dipakai, "
               "tetapi perlu dicantumkan sebagai keterbatasan.")

# ---------------------------------------------------------------- Langkah 3: akurasi pada data testing
st.header("Langkah 3: Akurasi Model Terpilih pada Data Testing")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", f"ARIMA({best_order[0]},{best_order[1]},{best_order[2]})")
col2.metric("MAE", f"{best_row['MAE']:.2f}", help="Rata-rata selisih absolut prediksi dan aktual.")
col3.metric("RMSE", f"{best_row['RMSE']:.2f}", help="Seperti MAE, tetapi lebih menghukum kesalahan besar.")
col4.metric("MAPE", f"{best_row['MAPE (%)']:.2f}%", help="Rata-rata kesalahan dalam persen.")

st.success(
    f"Model ARIMA terpilih (AIC terendah = {best_row['AIC']:.2f}, Ljung-Box p = {best_row['Ljung-Box p']:.4f}) "
    f"adalah **ARIMA{best_order}**.\n\n"
    f"Interpretasi MAPE pada data testing: **{interpretation_mape(best_row['MAPE (%)'])}**."
)

callout(
    "<b>MAE</b> dan <b>RMSE</b> memakai satuan yang sama dengan data (jumlah KTP), sedangkan <b>MAPE</b> dalam persen: "
    "di bawah 10% sangat baik, 10-20% baik, 20-50% cukup/layak, di atas 50% kurang akurat."
)

with st.expander("Akurasi semua kandidat pada data testing (informasi tambahan, tidak dipakai untuk memilih model)"):
    info_df = success_df[["Model", "AIC", "MAE", "RMSE", "MAPE (%)"]].copy()
    st.dataframe(
        info_df.style.format({"AIC": "{:.2f}", "MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE (%)": "{:.2f}"}),
        width="stretch", hide_index=True,
    )
    st.caption(
        "Tabel ini hanya untuk transparansi. Memilih model berdasarkan error di data testing membuat data testing "
        "ikut dipakai dalam pemilihan, sehingga akurasinya terlihat lebih baik daripada kenyataannya."
    )

# ---------------------------------------------------------------- Signifikansi parameter
if "final_model_testing" not in st.session_state:
    final_model_testing = fit_arima(train, best_order)
    st.session_state["final_model_testing"] = final_model_testing
else:
    final_model_testing = st.session_state["final_model_testing"]

st.header("Signifikansi Parameter")

param_df = pd.DataFrame({
    "Parameter": final_model_testing.params.index,
    "Koefisien": final_model_testing.params.values,
    "Std. Error": final_model_testing.bse.values,
    "p-value": final_model_testing.pvalues.values,
})
param_df["Signifikan (α = 0,05)"] = param_df["p-value"].apply(lambda v: "Ya" if v < 0.05 else "Tidak")
param_df[["Koefisien", "Std. Error"]] = param_df[["Koefisien", "Std. Error"]].round(4)
param_df["p-value"] = param_df["p-value"].round(4)
st.dataframe(param_df, width="stretch", hide_index=True)

tidak_signifikan = [
    row["Parameter"] for _, row in param_df.iterrows()
    if row["Parameter"].startswith(("ar.", "ma.")) and row["p-value"] >= 0.05
]
if tidak_signifikan:
    callout(
        "Parameter berikut tidak signifikan secara statistik: "
        f"<b>{', '.join(tidak_signifikan)}</b>. Model dipilih berdasarkan AIC terendah, "
        "bukan berdasarkan signifikansi parameter, sehingga hal ini perlu dicantumkan dalam pembahasan.",
        title="Perlu dicatat", kind="note",
    )

with st.expander("Ringkasan statistik lengkap model"):
    st.text(final_model_testing.summary())

nav_footer(6)
