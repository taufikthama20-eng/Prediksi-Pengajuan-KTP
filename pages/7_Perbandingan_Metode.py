import textwrap

import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils import (
    bulan,
    evaluate_es, calculate_metrics, apply_custom_css, page_header, callout, nav_footer, COLORS,
)

st.set_page_config(page_title="7 - Perbandingan Metode", layout="wide")
apply_custom_css()

page_header(
    7, "Perbandingan ARIMA vs Holt-Winters",
    "Konfigurasi Exponential Smoothing (termasuk Holt-Winters) dipilih dengan AIC terendah pada data "
    "training, sama seperti ARIMA. Kedua model terpilih lalu diadu pada data testing yang sama."
)

required = ["train", "test", "best_order", "best_row", "final_model_testing"]
if any(k not in st.session_state for k in required):
    st.warning("Silakan selesaikan halaman **6 - Model ARIMA** terlebih dahulu.")
    st.stop()

train = st.session_state["train"]
test = st.session_state["test"]
best_order = st.session_state["best_order"]
best_row = st.session_state["best_row"]
final_model_testing = st.session_state["final_model_testing"]

if "best_es" not in st.session_state:
    es_candidates = [
        {"trend": None, "seasonal": None, "seasonal_periods": None, "label": "Single ES"},
        {"trend": "add", "seasonal": None, "seasonal_periods": None, "label": "Double ES (Additive Trend)"},
        {"trend": "mul", "seasonal": None, "seasonal_periods": None, "label": "Double ES (Multiplicative Trend)"},
    ]

    if len(train) >= 24:
        es_candidates.extend([
            {"trend": "add", "seasonal": "add", "seasonal_periods": 12, "label": "Holt-Winters (Add Trend, Add Seasonal)"},
            {"trend": "add", "seasonal": "mul", "seasonal_periods": 12, "label": "Holt-Winters (Add Trend, Mul Seasonal)"},
        ])

    with st.spinner("Menguji model Exponential Smoothing (Holt-Winters)..."):
        es_results = [evaluate_es(train, test, **cand) for cand in es_candidates]

    es_success = [r for r in es_results if r["Status"] == "Berhasil" and pd.notna(r["AIC"])]

    if len(es_success) == 0:
        st.session_state["best_es"] = None
        st.session_state["es_success"] = []
    else:
        # Dipilih dengan AIC pada data training; data testing hanya untuk perbandingan akhir
        es_success = sorted(es_success, key=lambda x: x["AIC"])
        st.session_state["es_success"] = es_success
        st.session_state["best_es"] = es_success[0]

best_es = st.session_state["best_es"]
es_success = st.session_state.get("es_success", [])

if best_es is None:
    st.warning("Exponential Smoothing tidak berhasil dijalankan pada data ini.")
    st.stop()

if best_row["MAPE (%)"] <= best_es["MAPE (%)"]:
    winner = f"ARIMA{best_order}"
    winner_mape = best_row["MAPE (%)"]
else:
    winner = f"Exponential Smoothing ({best_es['Konfigurasi']})"
    winner_mape = best_es["MAPE (%)"]

st.session_state["winner"] = winner
st.session_state["winner_mape"] = winner_mape

st.success(
    f"Metode dengan performa terbaik (MAPE terendah) adalah **{winner}**, "
    f"dengan MAPE **{winner_mape:.2f}%**."
)

st.header("Perbandingan Model Terbaik")

comparison_table = pd.DataFrame({
    "Metode": [f"ARIMA{best_order}", f"Exponential Smoothing ({best_es['Konfigurasi']})"],
    "MAE": [best_row["MAE"], best_es["MAE"]],
    "RMSE": [best_row["RMSE"], best_es["RMSE"]],
    "MAPE (%)": [best_row["MAPE (%)"], best_es["MAPE (%)"]],
})

# Garis dasar: prediksi paling sederhana (rata-rata data latih), hanya sebagai pembanding
base_mae, base_rmse, base_mape = calculate_metrics(test, pd.Series(train.mean(), index=test.index))
baseline_table = pd.DataFrame({
    "Metode": ["Pembanding: Rata-rata Data Latih"],
    "MAE": [base_mae], "RMSE": [base_rmse], "MAPE (%)": [base_mape],
})
display_table = pd.concat([comparison_table, baseline_table], ignore_index=True)
display_table[["MAE", "RMSE", "MAPE (%)"]] = display_table[["MAE", "RMSE", "MAPE (%)"]].round(2)
comparison_table[["MAE", "RMSE", "MAPE (%)"]] = comparison_table[["MAE", "RMSE", "MAPE (%)"]].round(2)
st.session_state["comparison_table"] = comparison_table

st.dataframe(
    display_table.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE (%)": "{:.2f}"}),
    width="stretch", hide_index=True,
)
st.caption(
    "Baris pembanding memprediksi seluruh bulan testing dengan rata-rata data training. "
    "Metode dikatakan bermanfaat jika errornya lebih kecil daripada pembanding ini."
)

gap = base_mape - winner_mape
if gap > 0:
    callout(
        f"Metode terbaik lebih baik <b>{gap:.2f} poin persen</b> (MAPE) dibanding sekadar memakai rata-rata. "
        "Jika selisihnya kecil, artinya pola data lemah dan semua metode berkinerja mirip.",
        title="Dibanding pembanding sederhana", kind="ok",
    )
else:
    callout(
        "Metode terbaik <b>tidak lebih baik</b> dari sekadar memakai rata-rata data latih. "
        "Ini menandakan data sulit diprediksi dengan metode yang diuji.",
        title="Dibanding pembanding sederhana", kind="note",
    )

fig_cmp, ax_cmp = plt.subplots(figsize=(10, 4))
labels = [textwrap.fill(m, 26) for m in display_table["Metode"]]
bars = ax_cmp.bar(labels, display_table["MAPE (%)"],
                  color=[COLORS["arima"], COLORS["es"], COLORS["gray"]], width=0.5)
ax_cmp.set_ylabel("MAPE (%)")
ax_cmp.set_title("Perbandingan MAPE Antar Metode (semakin rendah semakin baik)")
ax_cmp.set_ylim(0, display_table["MAPE (%)"].max() * 1.25)
for bar in bars:
    height = bar.get_height()
    ax_cmp.text(bar.get_x() + bar.get_width() / 2, height + 0.5, f"{height:.2f}%",
                ha="center", fontweight="bold", color=COLORS["text"])
ax_cmp.grid(True, axis="y", alpha=0.6)
ax_cmp.set_axisbelow(True)
plt.tight_layout()
st.pyplot(fig_cmp)
plt.close(fig_cmp)

st.header("Prediksi pada Data Testing")

arima_test_forecast = final_model_testing.forecast(steps=len(test))

fig_ov, ax_ov = plt.subplots(figsize=(11, 4.6))
ax_ov.plot(test.index, test.values, marker="o", linewidth=2.4, color=COLORS["text"], label="Data Aktual")
ax_ov.plot(test.index, arima_test_forecast.values, marker="s", linestyle="--",
           color=COLORS["arima"], label=f"ARIMA{best_order}")
ax_ov.plot(test.index, best_es["forecast"].values, marker="^", linestyle="--",
           color=COLORS["es"], label=f"Exp. Smoothing ({best_es['Konfigurasi']})")
ax_ov.axhline(train.mean(), color=COLORS["gray"], linestyle=":", linewidth=1.3, label="Rata-rata data latih")
ax_ov.set_xticks(test.index)
ax_ov.set_xticklabels(bulan(test.index), rotation=0)
ax_ov.set_title("Perbandingan Prediksi pada Periode Testing")
ax_ov.set_xlabel("Periode")
ax_ov.set_ylabel("Jumlah KTP")
ax_ov.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
ax_ov.grid(True, alpha=0.6)
plt.tight_layout()
st.pyplot(fig_ov)
plt.close(fig_ov)

callout(
    "Semakin dekat garis putus-putus ke garis <b>Data Aktual</b>, semakin baik prediksinya. "
    "Lonjakan atau penurunan mendadak pada data aktual hampir selalu meleset karena sifatnya acak."
)

st.header("Rincian Error per Bulan (APE)")
_den = np.where(test.values == 0, np.nan, test.values.astype(float))
ape_tbl = pd.DataFrame({
    "Bulan": bulan(test.index, True),
    "Aktual": test.values.astype(float),
    f"Prediksi ARIMA{best_order}": arima_test_forecast.values,
    "APE ARIMA (%)": (np.abs(test.values - arima_test_forecast.values) / _den * 100),
    "Prediksi ES": best_es["forecast"].values,
    "APE ES (%)": (np.abs(test.values - best_es["forecast"].values) / _den * 100),
})
mean_row = pd.DataFrame([{"Bulan": "Rata-rata (MAPE)", "Aktual": None, f"Prediksi ARIMA{best_order}": None,
                          "APE ARIMA (%)": ape_tbl["APE ARIMA (%)"].mean(), "Prediksi ES": None,
                          "APE ES (%)": ape_tbl["APE ES (%)"].mean()}])
ape_show = pd.concat([ape_tbl, mean_row], ignore_index=True)
st.dataframe(ape_show.style.format({c: "{:.2f}" for c in ape_show.columns if c != "Bulan"}, na_rep=""),
             width="stretch", hide_index=True)
st.caption(
    "APE = |aktual - prediksi| / aktual x 100%. MAPE adalah rata-rata APE seluruh bulan data testing. "
    "Tabel ini dapat dipakai untuk memverifikasi perhitungan secara manual."
)

st.header("Pemilihan Konfigurasi Exponential Smoothing")

es_df_display = pd.DataFrame(es_success)[["Konfigurasi", "AIC", "BIC"]].copy()
es_df_display.insert(0, "Peringkat", range(1, len(es_df_display) + 1))
st.dataframe(
    es_df_display.style.format({"AIC": "{:.2f}", "BIC": "{:.2f}"}),
    width="stretch", hide_index=True,
)
st.caption(
    f"Diurutkan dari AIC terendah pada data training. Konfigurasi terpilih: {best_es['Konfigurasi']}. "
    "Holt-Winters musiman hanya diuji jika data training minimal 24 bulan (dua siklus musiman)."
)

with st.expander("Akurasi semua kandidat ES pada data testing (informasi tambahan, tidak dipakai untuk memilih model)"):
    es_info = pd.DataFrame(es_success)[["Konfigurasi", "AIC", "MAE", "RMSE", "MAPE (%)"]].copy()
    st.dataframe(
        es_info.style.format({"AIC": "{:.2f}", "MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE (%)": "{:.2f}"}),
        width="stretch", hide_index=True,
    )

nav_footer(7)
