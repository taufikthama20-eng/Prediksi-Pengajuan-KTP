import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from utils import apply_custom_css, page_header, callout, nav_footer, COLORS

st.set_page_config(page_title="5 - Split Data", layout="wide")
apply_custom_css()

page_header(
    5, "Pembagian Data Training dan Testing",
    "Data dibagi menjadi data latih untuk membangun model dan data uji (bulan terakhir) "
    "untuk mengukur seberapa baik model memprediksi data yang belum pernah dilihat."
)

if "df" not in st.session_state:
    st.warning("Silakan upload data terlebih dahulu di halaman utama (Beranda).")
    st.stop()

df = st.session_state["df"]
n = len(df)

if n < 12:
    st.error("Data terlalu sedikit untuk analisis ARIMA (minimal 12 bulan).")
    st.stop()

# Jumlah data testing yang ditetapkan peneliti: 4 bulan terakhir (Sep - Des 2025 pada data penelitian)
DEFAULT_TEST = 4
default_test = min(DEFAULT_TEST, n // 2)

test_size = st.slider(
    "Jumlah data testing (bulan)",
    min_value=2,
    max_value=min(12, n // 2),
    value=st.session_state.get("test_size", default_test)
)

train = df["KTP"].iloc[:-test_size]
test = df["KTP"].iloc[-test_size:]

# Kalau nilai test_size berubah, hasil model lama sudah tidak relevan lagi
if st.session_state.get("test_size") != test_size:
    for key in [
        "success_df", "best_order", "best_row", "final_model_testing",
        "best_es", "es_success", "es_model_testing", "comparison_table", "winner", "winner_mape",
    ]:
        st.session_state.pop(key, None)

st.session_state["test_size"] = test_size
st.session_state["train"] = train
st.session_state["test"] = test

zero_count = int((test == 0).sum())
if zero_count > 0:
    st.warning(
        f"Data testing memuat {zero_count} bulan dengan nilai KTP = 0. "
        "Bulan tersebut tidak dihitung dalam MAPE (pembagian dengan nol), "
        "tetapi tetap dihitung dalam MAE dan RMSE."
    )

col1, col2, col3 = st.columns(3)
col1.metric("Data Training", len(train))
col2.metric("Data Testing", len(test))
col3.metric("Proporsi Testing", f"{len(test) / n * 100:.0f}%")

fig, ax = plt.subplots(figsize=(12, 4.2))
ax.plot(train.index, train.values, marker="o", color=COLORS["primary"], label=f"Training ({len(train)} bulan)")
ax.plot(test.index, test.values, marker="o", color=COLORS["arima"], label=f"Testing ({len(test)} bulan)")
ax.axvspan(test.index[0], test.index[-1], color=COLORS["arima"], alpha=0.08)
ax.set_title("Pembagian Data Training dan Testing")
ax.set_xlabel("Periode")
ax.set_ylabel("Jumlah KTP")
ax.grid(True, alpha=0.6)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

callout(
    "Bagian <b>biru</b> dipakai untuk melatih model, bagian <b>oranye</b> disembunyikan lebih dulu lalu dipakai "
    "sebagai kunci jawaban. Semakin panjang data testing, semakin singkat data latihnya, jadi ukuran ini perlu seimbang."
)

with st.expander("Lihat tabel pembagian data"):
    split_df = pd.DataFrame({
        "Keterangan": ["Training"] * len(train) + ["Testing"] * len(test),
        "Periode": list(train.index.strftime("%Y-%m")) + list(test.index.strftime("%Y-%m")),
        "KTP": list(train.values) + list(test.values)
    })
    st.dataframe(split_df, width="stretch", hide_index=True)

nav_footer(5)
