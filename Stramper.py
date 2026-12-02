import warnings
warnings.filterwarnings("ignore")

import io

import pandas as pd
import streamlit as st
from utils import bulan, clean_data, data_quality, apply_custom_css, render_sidebar, callout, STEPS

st.set_page_config(
    page_title="Prediksi Pengajuan KTP - ARIMA vs Holt-Winters",
    page_icon="",
    layout="wide"
)

apply_custom_css()
render_sidebar()

st.markdown(
    '<div class="hero">'
    '<div class="hero-eyebrow">Kantor Kecamatan Sanga-Sanga</div>'
    '<div class="hero-title">Sistem Prediksi Pengajuan KTP</div>'
    '<p class="hero-sub">Perbandingan metode ARIMA dan Exponential Smoothing (Holt-Winters) '
    'untuk memprediksi volume pengajuan KTP bulanan, mulai dari upload data, '
    'pemodelan, evaluasi, sampai prediksi ke masa depan.</p>'
    '<div class="hero-chips">'
    '<span class="hero-chip">9 langkah terpandu</span>'
    '<span class="hero-chip">ARIMA vs Holt-Winters</span>'
    '<span class="hero-chip">Laporan Excel &amp; CSV</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)

BUSINESS = [
    ("Masalah", "Volume pengajuan KTP berubah-ubah tiap bulan (10-71 per bulan) dan belum ada sistem prediksi; "
                "data rekap hanya dipakai untuk pencatatan."),
    ("Dampak", "Sejak 2026 kecamatan mencetak KTP‑el sendiri (sebelumnya di Tenggarong), sehingga stok blangko harus "
               "direncanakan; tanpa prediksi berisiko kekurangan stok saat terjadi lonjakan."),
    ("Tujuan", "Membandingkan ARIMA dan Holt-Winters untuk memprediksi volume pengajuan KTP, lalu memilih metode terbaik."),
    ("Manfaat", "Kecamatan memperoleh prediksi pengajuan bulanan sebagai dasar perencanaan stok blangko KTP‑el "
                "untuk pengajuan baru."),
]
st.markdown(
    '<div class="flow-grid biz-grid">'
    + "".join(f'<div class="flow-card"><div class="flow-title">{t}</div><div class="flow-text">{d}</div></div>' for t, d in BUSINESS)
    + "</div>",
    unsafe_allow_html=True,
)

st.header("Upload Data")

example = pd.DataFrame({
    "Bulan-Tahun": pd.date_range("2023-01-01", periods=6, freq="MS"),
    "KTP": [23, 27, 18, 11, 70, 55]
})


def build_template() -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        example.to_excel(writer, index=False, sheet_name="Data")
    return buffer.getvalue()


RESET_KEYS = [
    "train", "test", "test_size", "visited",
    "success_df", "best_order", "best_row", "final_model_testing",
    "best_es", "es_success", "es_model_testing", "comparison_table", "winner", "winner_mape",
    "hist_period", "actual_input",
]


def load_data(raw_df: pd.DataFrame, source_id: str):
    """Bersihkan data baru, simpan ke sesi, dan hapus hasil analisis lama."""
    df_new = clean_data(raw_df)
    if len(df_new) < 12:
        raise ValueError("Data minimal 12 bulan agar dapat dianalisis.")
    st.session_state["df"] = df_new
    st.session_state["quality"] = data_quality(raw_df)
    st.session_state["uploaded_file_id"] = source_id
    for key in RESET_KEYS:
        st.session_state.pop(key, None)


tab_file, tab_manual = st.tabs([":material/upload_file: Upload File", ":material/edit_note: Isi Data Manual"])

with tab_file:
    col_upload, col_example = st.columns([3, 2], gap="large")
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload file Excel atau CSV (.xlsx / .xls / .csv)",
            type=["xlsx", "xls", "csv"]
        )
        st.download_button(
            "Unduh template Excel",
            data=build_template(),
            file_name="template_data_KTP.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/download:",
        )
    with col_example:
        st.markdown("**Contoh format data**")
        example_display = example.assign(**{"Bulan-Tahun": example["Bulan-Tahun"].dt.strftime("%Y-%m-%d")})
        st.dataframe(example_display, width="stretch", hide_index=True)
        st.caption("Kolom wajib: `Bulan-Tahun` (tanggal awal bulan) dan `KTP` (jumlah pengajuan). Satu baris per bulan.")

with tab_manual:
    st.caption("Untuk data yang belum berbentuk file: pilih bulan awal dan jumlah bulan, lalu ketik jumlah pengajuan KTP "
               "per bulan pada tabel. Minimal 12 bulan.")
    m1, m2, m3 = st.columns(3)
    BULAN_NAMA = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
                  "September", "Oktober", "November", "Desember"]
    start_month = m1.selectbox("Bulan awal", BULAN_NAMA, index=0)
    start_year = m2.number_input("Tahun awal", min_value=2000, max_value=2100, value=2023, step=1)
    n_months = m3.number_input("Jumlah bulan", min_value=12, max_value=120, value=36, step=1)
    months = pd.date_range(f"{int(start_year)}-{BULAN_NAMA.index(start_month) + 1:02d}-01", periods=int(n_months), freq="MS")
    manual_df = pd.DataFrame({"Bulan": bulan(months, True), "KTP": [""] * len(months)})
    manual_edit = st.data_editor(
        manual_df, hide_index=True, width="stretch", num_rows="fixed", height=320,
        disabled=["Bulan"], key=f"manual_{start_month}_{start_year}_{n_months}",
        column_config={"KTP": st.column_config.TextColumn("Jumlah pengajuan KTP (isi angka)")},
    )
    if st.button("Gunakan data ini", icon=":material/check:", type="primary"):
        values = pd.to_numeric(manual_edit["KTP"].astype(str).str.strip().replace("", None), errors="coerce")
        if values.isna().any():
            kosong = ", ".join(manual_edit.loc[values.isna(), "Bulan"].head(5))
            st.error(f"Masih ada bulan yang kosong atau bukan angka: {kosong}{' ...' if values.isna().sum() > 5 else ''}.")
        else:
            try:
                load_data(pd.DataFrame({"Bulan-Tahun": months, "KTP": values.values}),
                          f"manual_{months[0]:%Y%m}_{len(months)}_{int(values.sum())}")
                st.rerun()
            except Exception as e:
                st.error(f"Data tidak dapat dipakai: {e}")

# Jika ada file baru yang diupload
if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    # Hanya proses file yang baru dipilih, supaya data isian manual tidak tertimpa file lama
    if st.session_state.get("last_upload_id") != file_id:
        st.session_state["last_upload_id"] = file_id
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                # Pemisah kolom dideteksi otomatis (koma atau titik koma)
                raw_df = pd.read_csv(uploaded_file, sep=None, engine="python")
            else:
                raw_df = pd.read_excel(uploaded_file)
            load_data(raw_df, file_id)
        except Exception as e:
            st.error(f"Terjadi kesalahan saat membaca file: {e}")
            st.stop()

if "df" in st.session_state:
    df = st.session_state["df"]

    st.success(
        f"Data berhasil dimuat: {len(df)} bulan, "
        f"dari {bulan(df.index.min())} sampai {bulan(df.index.max())}."
    )
    if len(df) < 24:
        st.warning(
            f"Data hanya {len(df)} bulan (kurang dari 24 bulan). Model sulit membaca pola, sehingga prediksi cenderung "
            "datar dan kurang andal. Gunakan data minimal 24 bulan untuk hasil yang dapat dipercaya."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data", len(df))
    c2.metric("Rata-rata per Bulan", f"{df['KTP'].mean():.1f}")
    c3.metric("Tertinggi", f"{df['KTP'].max():.0f}")
    c4.metric("Terendah", f"{df['KTP'].min():.0f}")

    q = st.session_state.get("quality")
    if q:
        issues = []
        if q["empty_rows"]:
            issues.append(f"{q['empty_rows']} baris kosong dihapus")
        if q["non_numeric"]:
            issues.append(f"{q['non_numeric']} nilai KTP bukan angka dihapus")
        if q["duplicate_months"]:
            issues.append(f"bulan ganda ({', '.join(q['duplicate_months'])}), dipakai baris pertama")
        if q["missing_months"]:
            issues.append(f"bulan hilang: {', '.join(q['missing_months'])}")
        if q["negative"]:
            issues.append(f"{q['negative']} nilai negatif")
        detail = "; ".join(issues) if issues else "tidak ada masalah"
        bad = bool(q["missing_months"] or q["negative"])
        callout(
            f"{q['rows_raw']} baris dibaca, {q['rows_clean']} bulan siap dianalisis. "
            f"Hasil pemeriksaan: {detail}. Rincian lengkap ada di halaman EDA.",
            title="Pemeriksaan data", kind="note" if bad else "ok",
        )

    with st.expander("Lihat seluruh data"):
        st.dataframe(
            df.reset_index().assign(**{"Bulan-Tahun": df.index.strftime("%Y-%m")}),
            width="stretch", hide_index=True,
        )

    st.page_link(STEPS[1][0], label="Mulai analisis: Data Historis", icon=":material/arrow_forward:")
else:
    callout(
        "Upload file Excel atau CSV data pengajuan KTP bulanan di atas untuk memulai. "
        "Belum punya format yang sesuai? Unduh template lalu isi dengan data Anda.",
        title="Mulai dari sini",
        kind="note",
    )

st.header("Alur Analisis")

flow_text = [
    ("Data Historis", "Ringkasan, total per tahun, dan tren volume pengajuan KTP."),
    ("Exploratory Data Analysis", "Statistik deskriptif, pola per bulan, dan deteksi outlier IQR."),
    ("Uji Stasioneritas", "Uji ADF untuk mengetahui apakah data sudah stasioner."),
    ("ACF & PACF", "Baca pola autokorelasi untuk menduga parameter ARIMA."),
    ("Split Data", "Bagi data menjadi data latih dan data uji."),
    ("Model ARIMA", "Tentukan d dengan uji ADF, lalu pilih (p, q) dengan AIC dan Ljung-Box."),
    ("Perbandingan Metode", "Pilih konfigurasi Holt-Winters dengan AIC, lalu adu dengan ARIMA."),
    ("Diagnostik Model", "Periksa residual kedua model dengan uji Ljung-Box."),
    ("Prediksi Masa Depan", "Prediksi bulan berikutnya dan rekomendasi stok blangko KTP‑el."),
]
cards = "".join(
    f'<div class="flow-card"><div class="flow-num">{i}</div>'
    f'<div class="flow-title">{title}</div><div class="flow-text">{text}</div></div>'
    for i, (title, text) in enumerate(flow_text, start=1)
)
st.markdown(f'<div class="flow-grid">{cards}</div>', unsafe_allow_html=True)
st.caption("Gunakan menu di sebelah kiri atau tombol di bagian bawah tiap halaman untuk berpindah langkah.")
