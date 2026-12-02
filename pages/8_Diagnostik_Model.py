import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from utils import (
    fit_es, ljung_box, es_param_count, apply_custom_css, page_header, callout, nav_footer, COLORS,
)

st.set_page_config(page_title="8 - Diagnostik Model", layout="wide")
apply_custom_css()

page_header(
    8, "Diagnostik Model (Uji Ljung-Box)",
    "Model yang baik meninggalkan residual (selisih prediksi dan aktual) yang acak. "
    "Uji Ljung-Box memeriksa apakah residual ARIMA dan Exponential Smoothing masih menyimpan pola autokorelasi."
)

if "final_model_testing" not in st.session_state or "best_order" not in st.session_state:
    st.warning("Silakan selesaikan halaman **6 - Model ARIMA** terlebih dahulu.")
    st.stop()

train = st.session_state["train"]
final_model_testing = st.session_state["final_model_testing"]
best_order = st.session_state["best_order"]
best_es = st.session_state.get("best_es")
winner = st.session_state.get("winner", "")

p, d, q = best_order

# ---------------------------------------------------------------- Residual tiap model
# Residual pertama sebanyak d bukan residual sebenarnya (artefak differencing)
models = [{
    "name": f"ARIMA{best_order}",
    "residuals": final_model_testing.resid.iloc[d:].dropna(),
    "model_df": p + q,
    "df_note": f"jumlah parameter AR + MA = {p + q}",
    "color": COLORS["arima"],
    "is_arima": True,
}]

if best_es is not None:
    if "es_model_testing" not in st.session_state:
        st.session_state["es_model_testing"] = fit_es(
            train, trend=best_es["trend"], seasonal=best_es["seasonal"],
            seasonal_periods=best_es["seasonal_periods"],
        )
    es_model = st.session_state["es_model_testing"]
    n_es = es_param_count(best_es["trend"], best_es["seasonal"])
    models.append({
        "name": f"ES ({best_es['Konfigurasi']})",
        "residuals": (train - es_model.fittedvalues).dropna(),
        "model_df": n_es,
        "df_note": f"jumlah parameter pemulusan = {n_es}",
        "color": COLORS["es"],
        "is_arima": False,
    })
else:
    st.info("Hasil Exponential Smoothing belum tersedia. Buka halaman **7 - Perbandingan Metode** "
            "agar residual ES ikut diuji.")

for m in models:
    m["lb"] = ljung_box(m["residuals"], m["model_df"])
    m["layak"] = m["lb"]["p_value"] > 0.05

# ---------------------------------------------------------------- Ringkasan
st.header("Ringkasan Uji Ljung-Box")

summary = pd.DataFrame({
    "Model": [m["name"] + ("  (pemenang)" if winner and m["is_arima"] == winner.startswith("ARIMA") else "")
              for m in models],
    "Lag": [m["lb"]["lag"] for m in models],
    "Koreksi df": [m["model_df"] for m in models],
    "Statistik Q": [m["lb"]["stat"] for m in models],
    "p-value": [m["lb"]["p_value"] for m in models],
    "Kesimpulan": ["Residual acak, model layak" if m["layak"] else "Residual berautokorelasi" for m in models],
})
st.dataframe(
    summary.style.format({"Statistik Q": "{:.4f}", "p-value": "{:.4f}"}),
    width="stretch", hide_index=True,
)
st.caption(
    "Derajat bebas uji dikoreksi dengan jumlah parameter yang diestimasi tiap model (kolom Koreksi df). "
    "Residual dihitung pada data training."
)

if all(m["layak"] for m in models):
    st.success("Semua model memiliki p-value > 0,05: tidak ada bukti autokorelasi residual. Model layak digunakan.")
else:
    bermasalah = ", ".join(m["name"] for m in models if not m["layak"])
    st.warning(f"Residual {bermasalah} masih berautokorelasi (p-value ≤ 0,05). Model tersebut perlu dipertimbangkan kembali.")

callout(
    "<b>H₀</b>: residual tidak berautokorelasi (acak). <b>H₁</b>: residual berautokorelasi. "
    "Kita berharap <b>H₀ tidak ditolak</b> (p-value &gt; 0,05), karena itu berarti model sudah menangkap "
    "semua pola yang bisa ditangkap.",
    title="Hipotesis",
)

# ---------------------------------------------------------------- Grafik residual per model
for m in models:
    st.header(f"Residual {m['name']}")
    res = m["residuals"]
    g1, g2 = st.columns(2)

    with g1:
        fig1, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(res.index, res.values, marker="o", color=m["color"])
        ax1.axhline(0, color=COLORS["gray"], linestyle="--", linewidth=1.2)
        ax1.set_title("Residual dari Waktu ke Waktu")
        ax1.set_xlabel("Periode")
        ax1.set_ylabel("Residual")
        ax1.grid(True, alpha=0.6)
        plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with g2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        ax2.hist(res.values, bins=10, color=m["color"], edgecolor=COLORS["card"], alpha=0.9)
        ax2.axvline(0, color=COLORS["gray"], linestyle="--", linewidth=1.2)
        ax2.set_title("Sebaran Residual")
        ax2.set_xlabel("Residual")
        ax2.set_ylabel("Frekuensi")
        ax2.grid(True, axis="y", alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.caption(
        f"Ljung-Box lag {m['lb']['lag']} ({m['df_note']}): Q = {m['lb']['stat']:.4f}, "
        f"p-value = {m['lb']['p_value']:.4f}."
    )

callout(
    "Residual yang baik tersebar <b>acak di sekitar nol</b> tanpa pola naik, turun, atau bergelombang, "
    "dan sebarannya kira-kira simetris berbentuk lonceng."
)

nav_footer(8)
