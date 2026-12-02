import io
import re

import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils import (
    bulan,
    fit_arima, fit_es, calculate_metrics, safety_stock_plan, iqr_outliers, ljung_box, apply_custom_css, page_header, callout, nav_footer, COLORS,
)

st.set_page_config(page_title="9 - Prediksi Masa Depan", layout="wide")
apply_custom_css()

page_header(
    9, "Prediksi ke Masa Depan",
    "Model terbaik dilatih ulang dengan seluruh data historis, lalu dipakai memprediksi "
    "jumlah pengajuan KTP pada bulan-bulan berikutnya."
)

if "df" not in st.session_state or "best_order" not in st.session_state:
    st.warning("Silakan selesaikan halaman **6 - Model ARIMA** terlebih dahulu.")
    st.stop()

df = st.session_state["df"]
best_order = st.session_state["best_order"]
best_row = st.session_state["best_row"]
best_es = st.session_state.get("best_es")
winner = st.session_state.get("winner")

forecast_months = st.number_input(
    "Jumlah bulan yang ingin diprediksi",
    min_value=1, max_value=36, value=12, step=1
)

last_date = df.index[-1]
future_dates = pd.date_range(
    start=last_date + pd.offsets.MonthBegin(1),
    periods=int(forecast_months),
    freq="MS"
)

with st.spinner("Membangun model final menggunakan seluruh data historis..."):
    final_arima = fit_arima(df["KTP"], best_order)
    forecast_result = final_arima.get_forecast(steps=int(forecast_months))
    arima_mean = forecast_result.predicted_mean.clip(lower=0)
    confidence = forecast_result.conf_int(alpha=0.05)
    lower_ci = confidence.iloc[:, 0].clip(lower=0)
    upper_ci = confidence.iloc[:, 1]

    es_mean = None
    if best_es is not None:
        try:
            final_es = fit_es(
                df["KTP"],
                trend=best_es["trend"],
                seasonal=best_es["seasonal"],
                seasonal_periods=best_es["seasonal_periods"]
            )
            es_mean = final_es.forecast(steps=int(forecast_months)).clip(lower=0)
        except Exception:
            es_mean = None

arima_col = f"Prediksi ARIMA{best_order}"
forecast_df = pd.DataFrame({
    "Bulan-Tahun": future_dates,
    arima_col: arima_mean.values,
    "Batas Bawah ARIMA (95%)": lower_ci.values,
    "Batas Atas ARIMA (95%)": upper_ci.values,
})

es_col = None
if es_mean is not None:
    es_col = f"Prediksi ES ({best_es['Konfigurasi']})"
    forecast_df[es_col] = es_mean.values

m1, m2, m3 = st.columns(3)
m1.metric("Periode Prediksi", f"{int(forecast_months)} bulan",
          help=f"{bulan(future_dates[0], True)} sampai {bulan(future_dates[-1], True)}.")
m2.metric("Rata-rata Prediksi ARIMA", f"{arima_mean.mean():.1f}")
if es_mean is not None:
    m3.metric("Rata-rata Prediksi ES", f"{es_mean.mean():.1f}")
else:
    m3.metric("Rata-rata Historis", f"{df['KTP'].mean():.1f}")

# ---------------------------------------------------------------- Grafik 1
st.header("Grafik 1: Data Historis")

fig_hist, ax_hist = plt.subplots(figsize=(13, 4.5))
ax_hist.plot(df.index, df["KTP"], marker="o", color=COLORS["primary"], label="Data Historis Aktual")
ax_hist.axhline(df["KTP"].mean(), color=COLORS["gray"], linestyle=":", linewidth=1.3,
                label=f"Rata-rata ({df['KTP'].mean():.1f})")
ax_hist.set_title("Jumlah Pengajuan KTP per Bulan (Data Historis)")
ax_hist.set_xlabel("Periode")
ax_hist.set_ylabel("Jumlah Pengajuan KTP")
ax_hist.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
ax_hist.grid(True, alpha=0.6)
plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig_hist)
plt.close(fig_hist)

# ---------------------------------------------------------------- Grafik 2
st.header("Grafik 2: Prediksi Masa Depan")

fig_pred, ax_pred = plt.subplots(figsize=(13, 4.5))
ax_pred.fill_between(
    forecast_df["Bulan-Tahun"],
    forecast_df["Batas Bawah ARIMA (95%)"],
    forecast_df["Batas Atas ARIMA (95%)"],
    alpha=0.14,
    color=COLORS["arima"],
    label="Interval Kepercayaan 95% (ARIMA)"
)
ax_pred.plot(forecast_df["Bulan-Tahun"], forecast_df[arima_col],
             marker="s", linestyle="--", color=COLORS["arima"], label=f"Prediksi ARIMA{best_order}")

if es_col is not None:
    ax_pred.plot(forecast_df["Bulan-Tahun"], forecast_df[es_col],
                 marker="^", linestyle="--", color=COLORS["es"], label=f"Prediksi {best_es['Konfigurasi']}")

ax_pred.set_xticks(forecast_df["Bulan-Tahun"])
ax_pred.set_xticklabels(bulan(forecast_df["Bulan-Tahun"]), rotation=45)
ax_pred.set_ylim(bottom=0)
ax_pred.set_title(f"Prediksi Pengajuan KTP {int(forecast_months)} Bulan ke Depan")
ax_pred.set_xlabel("Periode")
ax_pred.set_ylabel("Jumlah Pengajuan KTP")
ax_pred.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3)
ax_pred.grid(True, alpha=0.6)
plt.tight_layout()

st.pyplot(fig_pred)
plt.close(fig_pred)

callout(
    "Garis putus-putus adalah <b>perkiraan titik</b>, sedangkan area oranye adalah <b>rentang kemungkinan 95%</b> "
    "untuk ARIMA: nilai sebenarnya diperkirakan berada di dalam area itu. "
    "Rentang yang lebar menandakan ketidakpastian yang tinggi."
)

# Catatan otomatis bila prediksi praktis datar
def _is_flat(values) -> bool:
    tail = np.asarray(values)[-min(3, len(values)):]
    return len(values) >= 4 and np.ptp(tail) <= 0.01 * max(float(np.mean(tail)), 1.0)


flat_notes = []
if _is_flat(arima_mean.values):
    p_, d_, q_ = best_order
    if d_ == 0:
        flat_notes.append(
            f"<b>ARIMA{best_order}</b>: pada data stasioner, pengaruh bulan-bulan terakhir makin lama makin "
            "melemah, sehingga prediksi jangka panjang kembali ke rata-rata (konstanta) model."
        )
    else:
        flat_notes.append(
            f"<b>ARIMA{best_order}</b>: setelah beberapa bulan, prediksi model dengan differencing tanpa "
            "konstanta mendatar di sekitar nilai terakhir."
        )
if es_mean is not None and best_es["trend"] is None and best_es["seasonal"] is None:
    flat_notes.append(
        f"<b>{best_es['Konfigurasi']}</b>: model tanpa trend dan musiman memang selalu memberi prediksi "
        "berupa satu nilai yang sama untuk semua bulan ke depan."
    )
if flat_notes:
    callout(
        "Prediksi yang <b>datar</b> bukan kesalahan. " + " ".join(flat_notes) +
        " Ini sifat wajar model pada data yang berfluktuasi tanpa tren atau pola musiman.",
        title="Mengapa prediksinya datar?", kind="note",
    )

# ---------------------------------------------------------------- Tabel & unduhan
# ---------------------------------------------------------------- Rekomendasi blangko
st.header("Rekomendasi Stok Blangko KTP-el")
st.caption("Rekomendasi dihitung dari prediksi volume pengajuan KTP, sehingga berlaku untuk blangko pengajuan KTP baru. "
           "Kebutuhan blangko untuk cetak ulang (KTP hilang, rusak, atau perubahan data) tidak termasuk.")

use_es = es_mean is not None and bool(winner) and not str(winner).startswith("ARIMA")
basis_name = f"ES ({best_es['Konfigurasi']})" if use_es else f"ARIMA{best_order}"
basis_fc = es_mean if use_es else arima_mean
basis_resid = (df["KTP"] - final_es.fittedvalues) if use_es else final_arima.resid.iloc[best_order[1]:]

levels = {"90%": 1.28, "95%": 1.65, "99%": 2.33}
lvl = st.radio("Tingkat layanan (peluang stok blangko mencukupi dalam satu bulan)", list(levels), index=1, horizontal=True)
z = levels[lvl]
plan, sigma = safety_stock_plan(basis_fc, basis_resid, z)
forecast_df["Stok Pengaman"] = plan["Stok Pengaman"].values
forecast_df["Rekomendasi Blangko"] = plan["Rekomendasi Blangko"].values.astype(int)

ss = float(plan["Stok Pengaman"].iloc[0])
b1, b2, b3 = st.columns(3)
b1.metric("Dasar Prediksi", basis_name, help="Metode dengan MAPE terendah pada halaman 7 - Perbandingan Metode.")
b2.metric("Stok Pengaman per Bulan", f"{ss:.0f} blangko", help=f"{z} x simpangan baku error model ({sigma:.2f}).")
b3.metric(f"Total Blangko {int(forecast_months)} Bulan", f"{int(plan['Rekomendasi Blangko'].sum()):,}")

fig_bl, ax_bl = plt.subplots(figsize=(13, 4.2))
x = np.arange(len(plan))
ax_bl.bar(x - 0.2, plan["Prediksi"], width=0.4, color=COLORS["primary"], label="Prediksi kebutuhan")
ax_bl.bar(x + 0.2, plan["Rekomendasi Blangko"], width=0.4, color=COLORS["es"], label=f"Rekomendasi stok (layanan {lvl})")
for xi, v in zip(x, plan["Rekomendasi Blangko"]):
    ax_bl.text(xi + 0.2, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=COLORS["text"])
ax_bl.set_xticks(x)
ax_bl.set_xticklabels(bulan(plan.index), rotation=45)
ax_bl.set_ylabel("Jumlah blangko")
ax_bl.set_title("Prediksi Kebutuhan dan Rekomendasi Stok Blangko KTP-el per Bulan")
ax_bl.grid(True, axis="y", alpha=0.6)
ax_bl.set_axisbelow(True)
ax_bl.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
plt.tight_layout()
st.pyplot(fig_bl)
plt.close(fig_bl)

level_ref = float(plan["Rekomendasi Blangko"].mean())
covered = int((df["KTP"] <= level_ref).sum())
callout(
    f"Rekomendasi = prediksi + <b>stok pengaman</b>, dengan stok pengaman = Z x simpangan baku error model "
    f"= {z} x {sigma:.2f} = <b>{ss:.0f} blangko</b> (Z = {z} untuk tingkat layanan {lvl}). "
    f"Sebagai pembanding, stok sekitar {level_ref:.0f} blangko per bulan mencukupi "
    f"<b>{covered} dari {len(df)} bulan</b> data historis.",
    title="Cara menghitung", kind="ok",
)
callout(
    "Angka ini adalah kebutuhan blangko untuk <b>pengajuan KTP baru</b> sesuai data yang dianalisis. Kebutuhan blangko "
    "total kecamatan lebih besar karena pencetakan juga mencakup <b>cetak ulang</b>. Untuk merencanakan kebutuhan total, "
    "upload <b>data pencetakan</b> setelah terkumpul minimal 24 bulan (data rekam dan cetak diprediksi terpisah, tidak digabung).",
    title="Cakupan rekomendasi", kind="note",
)

st.header("Tabel Hasil Prediksi")

forecast_display = forecast_df.copy()
forecast_display["Bulan-Tahun"] = bulan(forecast_display["Bulan-Tahun"], True)
for col in forecast_display.columns[1:]:
    forecast_display[col] = forecast_display[col].round(2)

st.dataframe(forecast_display, width="stretch", hide_index=True)

csv_data = forecast_df.copy()
csv_data["Bulan-Tahun"] = csv_data["Bulan-Tahun"].dt.strftime("%Y-%m")
csv = csv_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Prediksi CSV",
    data=csv,
    file_name="hasil_prediksi_KTP.csv",
    mime="text/csv",
    icon=":material/download:",
)

# ---------------------------------------------------------------- Data aktual
st.header("Bandingkan dengan Data Aktual")
st.caption("Setelah suatu bulan selesai, isi jumlah pengajuan aktualnya di kolom Aktual untuk menilai ketepatan "
           "prediksi dan kecukupan stok blangko.")

pred_col = f"Prediksi {basis_name}"
saved_actual = st.session_state.setdefault("actual_input", {})
editor_df = pd.DataFrame({
    "Bulan": bulan(future_dates, True),
    pred_col: np.round(basis_fc.values, 1),
    "Rekomendasi Blangko": forecast_df["Rekomendasi Blangko"].values,
})
# Kolom teks agar sel kosong tampil bersih (bukan "None"); isian diubah ke angka di bawah
editor_df["Aktual"] = [f"{saved_actual[m]:g}" if m in saved_actual else "" for m in editor_df["Bulan"]]
edited = st.data_editor(
    editor_df, hide_index=True, width="stretch", num_rows="fixed",
    disabled=["Bulan", pred_col, "Rekomendasi Blangko"],
    column_config={"Aktual": st.column_config.TextColumn("Aktual (isi angka di sini)")},
)
edited["Aktual"] = pd.to_numeric(edited["Aktual"].astype(str).str.strip().str.replace(",", ".", regex=False),
                                 errors="coerce")
st.session_state["actual_input"] = {m: float(v) for m, v in zip(edited["Bulan"], edited["Aktual"]) if pd.notna(v) and v >= 0}

actual_result = None
filled = edited[edited["Aktual"].notna() & (edited["Aktual"] >= 0)]
if len(filled):
    act = filled["Aktual"].astype(float).values
    pr = filled[pred_col].astype(float).values
    rek = filled["Rekomendasi Blangko"].astype(float).values
    ape = np.where(act == 0, np.nan, np.abs(act - pr) / np.where(act == 0, 1, act) * 100)
    actual_result = pd.DataFrame({
        "Bulan": filled["Bulan"].values, "Aktual": act, "Prediksi": pr, "Selisih": act - pr,
        "APE (%)": ape, "Rekomendasi Blangko": rek, "Stok Cukup?": np.where(act <= rek, "Ya", "Tidak"),
    })
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Bulan Terisi", f"{len(filled)} bulan")
    a2.metric("MAE Data Aktual", f"{np.mean(np.abs(act - pr)):.2f}", help="Rata-rata selisih prediksi dan aktual, dalam satuan pengajuan.")
    a3.metric("MAPE Data Aktual", f"{np.nanmean(ape):.2f}%", help="Rata-rata selisih dalam persen terhadap nilai aktual.")
    a4.metric("Stok Blangko Cukup", f"{int((act <= rek).sum())} dari {len(filled)} bulan")
    st.dataframe(actual_result.style.format({"Aktual": "{:.0f}", "Prediksi": "{:.1f}", "Selisih": "{:+.1f}",
                                             "APE (%)": "{:.2f}", "Rekomendasi Blangko": "{:.0f}"}),
                 width="stretch", hide_index=True)
    if np.nanmax(ape) > 100:
        small = filled["Bulan"].values[int(np.nanargmax(ape))]
        callout(
            f"MAPE bisa sangat besar jika nilai aktual kecil. Contoh: {small} memiliki APE {np.nanmax(ape):.0f}% walaupun "
            f"selisihnya hanya {np.abs(act - pr)[int(np.nanargmax(ape))]:.0f} pengajuan. Untuk data seperti ini, "
            "<b>MAE</b> (rata-rata selisih dalam satuan pengajuan) lebih tepat dipakai sebagai ukuran ketepatan.",
            title="Membaca MAPE dan MAE", kind="note",
        )
else:
    st.info("Belum ada data aktual yang diisi.")

# ---------------------------------------------------------------- Kesimpulan
st.header("Kesimpulan Analisis")

train = st.session_state.get("train")
test = st.session_state.get("test")

lines = [
    "Model dipilih menggunakan AIC terendah pada data training (dengan syarat residual white noise), lalu diuji pada "
    f"**{len(test) if test is not None else '-'} bulan data testing**:\n",
    f"- **ARIMA{best_order}**: MAE {best_row['MAE']:.2f}, RMSE {best_row['RMSE']:.2f}, "
    f"MAPE {best_row['MAPE (%)']:.2f}%",
]
if best_es is not None:
    lines.append(
        f"- **Exponential Smoothing ({best_es['Konfigurasi']})**: MAE {best_es['MAE']:.2f}, "
        f"RMSE {best_es['RMSE']:.2f}, MAPE {best_es['MAPE (%)']:.2f}%"
    )

if winner:
    lines.append(f"\nMetode dengan MAPE terendah pada data testing adalah **{winner}** "
                 f"({st.session_state['winner_mape']:.2f}%).")

    if train is not None and test is not None:
        base_mape = calculate_metrics(test, pd.Series(train.mean(), index=test.index))[2]
        gap = base_mape - st.session_state["winner_mape"]
        if gap > 0.005:
            lines.append(
                f"Akurasinya lebih baik **{gap:.2f} poin persen** dibanding prediksi sederhana berupa "
                f"rata-rata data training (MAPE {base_mape:.2f}%)."
            )
        else:
            lines.append(
                f"Namun, akurasinya **tidak lebih baik** daripada prediksi sederhana berupa rata-rata data "
                f"training (MAPE {base_mape:.2f}%). Ini menunjukkan jumlah pengajuan KTP cenderung acak, tanpa "
                "pola tren atau musiman yang kuat, sehingga rata-rata historis beserta rentang kepercayaannya "
                "merupakan acuan perencanaan yang paling realistis."
            )
else:
    lines.append("\nBuka halaman **7 - Perbandingan Metode** untuk menentukan metode terbaik.")

lines.append(
    f"\nUntuk perencanaan, rekomendasi stok blangko KTP-el adalah sekitar "
    f"**{plan['Rekomendasi Blangko'].mean():.0f} blangko per bulan** (prediksi + stok pengaman {ss:.0f} blangko, "
    f"tingkat layanan {lvl}), atau **{int(plan['Rekomendasi Blangko'].sum()):,} blangko** "
    f"untuk {int(forecast_months)} bulan ke depan."
)
lines.append(
    "\nKedua model kemudian dilatih kembali menggunakan seluruh data historis untuk memprediksi "
    "jumlah pengajuan KTP pada periode mendatang di Kantor Kecamatan Sanga-Sanga."
)

with st.container(border=True):
    st.markdown("\n".join(lines))


# ---------------------------------------------------------------- Laporan lengkap
REPORT_HEADER_ROW = 4  # baris 1 judul, baris 2 keterangan, baris 3 kosong, baris 4 header tabel
REPORT_TITLES = {
    "Ringkasan": "Ringkasan Hasil Analisis",
    "Data": "Data Historis Pengajuan KTP",
    "Total per Tahun": "Rekap Pengajuan KTP per Tahun",
    "EDA": "Statistik Deskriptif (EDA)",
    "Kandidat ARIMA": "Kandidat Model ARIMA",
    "Kandidat ES": "Kandidat Model Exponential Smoothing (Holt-Winters)",
    "Evaluasi Data Uji": "Evaluasi Prediksi pada Data Uji",
    "Diagnostik Ljung-Box": "Diagnostik Residual (Uji Ljung-Box)",
    "Perbandingan Metode": "Perbandingan Metode ARIMA vs Holt-Winters",
    "Prediksi & Blangko": "Hasil Prediksi & Rekomendasi Stok Blangko KTP-el",
    "Data Aktual": "Perbandingan Prediksi dengan Data Aktual",
}


def style_report_sheet(ws, name: str, data: pd.DataFrame) -> None:
    """Rapikan tampilan satu sheet laporan: judul, warna header, garis tabel, format angka."""
    from datetime import datetime
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    navy, blue, stripe, line = "1F3864", "4F6FB5", "EEF2FA", "B4C0DC"
    thin = Side(style="thin", color=line)
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    n_cols = max(1, data.shape[1])
    hr = REPORT_HEADER_ROW
    last_row = hr + len(data)
    long_text = name == "Ringkasan"
    per_cell = name == "EDA"  # sheet "Statistik - Nilai": format angka per baris

    # Format angka per kolom: semua bilangan bulat -> tanpa desimal, selain itu 2 desimal
    col_formats = []
    for col in (data.columns if data.shape[1] else []):
        h = str(col).lower()
        nums = [v for v in data[col] if isinstance(v, (int, float, np.integer, np.floating))
                and not isinstance(v, (bool, np.bool_)) and pd.notna(v)]
        if "p-value" in h or h.endswith(" p"):
            col_formats.append("0.0000")
        elif h == "tahun":
            col_formats.append("0")
        elif nums and all(float(v).is_integer() for v in nums):
            col_formats.append("#,##0")
        else:
            col_formats.append("#,##0.00")

    # Lebar kolom
    widths = []
    for c in range(1, n_cols + 1):
        if long_text:
            widths.append(110)
            continue
        values = [ws.cell(row=r, column=c).value for r in range(hr, last_row + 1)]
        width = max(len(f"{v:,.2f}" if isinstance(v, float) else str(v if v is not None else "")) for v in values) + 4
        widths.append(min(45, max(14, width)))
    for c, wdt in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(c)].width = wdt

    # Judul besar (warna penuh selebar judul) + keterangan
    title = REPORT_TITLES.get(name, name)
    need, span, total = len(title) * 1.5 + 6, 0, 0
    while total < need or span < n_cols:
        total += widths[span] if span < n_cols else 9
        span += 1
    ws["A1"] = title
    ws["A1"].font = Font(size=16, bold=True, color="FFFFFF")
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    for c in range(1, span + 1):
        ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor=navy)
    if span > 1:
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=span)
    ws.row_dimensions[1].height = 32
    ws["A2"] = ("Sistem Prediksi Pengajuan KTP - Kantor Kecamatan Sanga-Sanga  |  "
                f"Dibuat: {datetime.now().strftime('%d-%m-%Y %H:%M')}")
    ws["A2"].font = Font(size=10, italic=True, color="595959")
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)

    # Header tabel
    ws.row_dimensions[hr].height = 22
    for cell in ws[hr][:n_cols]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=blue)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    # Isi tabel: garis, warna selang-seling, format angka
    for r in range(hr + 1, last_row + 1):
        if not long_text:
            ws.row_dimensions[r].height = 18
        fill = PatternFill("solid", fgColor=stripe) if (r - hr) % 2 == 0 else None
        for c in range(1, n_cols + 1):
            cell = ws.cell(row=r, column=c)
            cell.border = border
            if fill:
                cell.fill = fill
            v = cell.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                cell.alignment = (Alignment(horizontal="left", vertical="top", wrap_text=True, indent=1) if long_text
                                  else Alignment(horizontal="center", vertical="center"))
                continue
            cell.alignment = Alignment(horizontal="right", vertical="center", indent=1)
            if per_cell:
                cell.number_format = "#,##0" if float(v).is_integer() else "#,##0.00"
            elif c <= len(col_formats):
                cell.number_format = col_formats[c - 1]

    # Kunci header saat scroll, siap cetak
    ws.freeze_panes = ws.cell(row=hr + 1, column=1)
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.tabColor = blue
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = f"{hr}:{hr}"


def build_report() -> bytes:
    """Laporan hasil analisis dalam satu file Excel, satu sheet per tahap."""
    ktp = df["KTP"]
    o = iqr_outliers(ktp)
    sheets = {}
    summary = [re.sub(r"\*\*|^- ", "", ln).strip() for ln in "\n".join(lines).split("\n") if ln.strip()]
    sheets["Ringkasan"] = pd.DataFrame({"Kesimpulan": summary})
    sheets["Data"] = df.reset_index().assign(**{"Bulan-Tahun": df.index.strftime("%Y-%m")})
    yr = ktp.groupby(df.index.year).agg(["count", "sum", "mean", "min", "max"]).reset_index()
    yr.columns = ["Tahun", "Jumlah Bulan", "Total Pengajuan", "Rata-rata", "Terendah", "Tertinggi"]
    sheets["Total per Tahun"] = yr
    sheets["EDA"] = pd.DataFrame([
        ["Jumlah data", len(ktp)], ["Rata-rata", ktp.mean()], ["Median", ktp.median()], ["Simpangan baku", ktp.std()],
        ["Koefisien variasi (%)", ktp.std() / ktp.mean() * 100], ["Minimum", ktp.min()], ["Maksimum", ktp.max()],
        ["Q1", o["q1"]], ["Q3", o["q3"]], ["Batas bawah IQR", o["low"]], ["Batas atas IQR", o["high"]],
        ["Jumlah outlier", len(o["outliers"])],
    ], columns=["Statistik", "Nilai"])
    sd = st.session_state.get("success_df")
    if sd is not None:
        sheets["Kandidat ARIMA"] = sd[["Model", "AIC", "BIC", "Ljung-Box p", "White Noise", "MAE", "RMSE", "MAPE (%)"]]
    es_list = st.session_state.get("es_success") or []
    if es_list:
        sheets["Kandidat ES"] = pd.DataFrame(es_list)[["Konfigurasi", "AIC", "BIC", "MAE", "RMSE", "MAPE (%)"]]
    train_, test_ = st.session_state.get("train"), st.session_state.get("test")
    fmt_ = st.session_state.get("final_model_testing")
    if test_ is not None and fmt_ is not None:
        af = fmt_.forecast(steps=len(test_))
        ev = pd.DataFrame({"Bulan": test_.index.strftime("%Y-%m"), "Aktual": test_.values,
                           f"Prediksi ARIMA{best_order}": af.values})
        if best_es is not None and best_es.get("forecast") is not None:
            ev["Prediksi ES"] = best_es["forecast"].values
        sheets["Evaluasi Data Uji"] = ev
        p_, d_, q_ = best_order
        diag = [[f"ARIMA{best_order}", *ljung_box(fmt_.resid.iloc[d_:], p_ + q_).values()]]
        esm = st.session_state.get("es_model_testing")
        if esm is not None and train_ is not None and best_es is not None:
            n_es = 1 + (best_es["trend"] is not None) + (best_es["seasonal"] is not None)
            diag.append([f"ES ({best_es['Konfigurasi']})", *ljung_box(train_ - esm.fittedvalues, n_es).values()])
        sheets["Diagnostik Ljung-Box"] = pd.DataFrame(diag, columns=["Model", "Lag", "Koreksi df", "Statistik Q", "p-value"])
    ct = st.session_state.get("comparison_table")
    if ct is not None:
        sheets["Perbandingan Metode"] = ct
    sheets["Prediksi & Blangko"] = csv_data
    if actual_result is not None:
        sheets["Data Aktual"] = actual_result
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, data in sheets.items():
            data.to_excel(w, sheet_name=name[:31], index=False, startrow=REPORT_HEADER_ROW - 1)
            style_report_sheet(w.sheets[name[:31]], name, data)
    return buf.getvalue()


st.download_button(
    label="Unduh Laporan Lengkap (Excel)",
    data=build_report(),
    file_name="laporan_analisis_prediksi_KTP.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    icon=":material/description:",
    type="primary",
)
st.caption("Berisi ringkasan, data, total per tahun, EDA, kandidat model, evaluasi, diagnostik, prediksi, "
           "rekomendasi blangko, dan data aktual (jika diisi), masing-masing dalam sheet terpisah.")

st.caption("Sistem Prediksi Pengajuan KTP | ARIMA vs Exponential Smoothing (Holt-Winters) | Python + Streamlit")

nav_footer(9)
