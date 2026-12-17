"""
adsorplab.py
AdsorpLab dalam SATU file (gabungan app.py + perhitungan.py + riwayat.py).
Jalankan dengan:  streamlit run adsorplab.py

Isi file:
  1. Pengaturan halaman dan data contoh
  2. Modul riwayat      (dulu riwayat.py)
  3. Modul perhitungan  (dulu perhitungan.py)
  4. Fungsi bantu tampilan dan 8 halaman (dulu app.py)
  5. Navigasi sidebar
"""

import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

st.set_page_config(page_title="AdsorpLab")


# ===============================================================
# 1. DATA CONTOH (dulu folder data_contoh/*.csv)
# ===============================================================
def data_contoh_isoterm():
    return pd.DataFrame({
        "C0": [25.1, 43.6, 70.2, 105.8, 135.7, 160.4],
        "Ce": [5.0, 10.0, 20.0, 40.0, 60.0, 80.0],
    })


def data_contoh_konsentrasi():
    return data_contoh_isoterm()


def data_contoh_kinetika():
    return pd.DataFrame({
        "Waktu (menit)": [5.0, 10.0, 15.0, 30.0, 45.0, 60.0, 90.0, 120.0],
        "qt (mg/g)": [8.29, 12.57, 15.05, 18.81, 20.46, 21.55, 22.33, 23.04],
    })


def data_contoh_waktu():
    return data_contoh_kinetika()


def data_contoh_perbandingan():
    return pd.DataFrame({
        "Adsorben": ["Bentonit", "Zeolit", "Karbon aktif", "Nanokomposit"],
        "C0": [100, 100, 100, 100],
        "Ce": [45, 38, 15, 8],
        "V_mL": [50, 50, 50, 50],
        "m_g": [0.1, 0.1, 0.1, 0.1],
    })


# ===============================================================
# 2. RIWAYAT (simpan dan baca riwayat analisis ke riwayat.csv)
# ===============================================================
# Catatan: di Streamlit Community Cloud file ini bisa hilang saat aplikasi
# restart, jadi gunakan tombol Download CSV untuk menyimpan salinan.
NAMA_FILE = "riwayat.csv"
KOLOM = ["Waktu", "Modul", "Input", "Hasil"]


def simpan_riwayat(modul, input_teks, hasil_teks):
    """Tambahkan satu baris riwayat ke file CSV."""
    baris_baru = pd.DataFrame([{
        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Modul": modul,
        "Input": input_teks,
        "Hasil": hasil_teks,
    }])
    # Kalau file belum ada, tulis dengan header. Kalau sudah ada, tambahkan di bawahnya.
    sudah_ada = os.path.exists(NAMA_FILE)
    baris_baru.to_csv(NAMA_FILE, mode="a", header=not sudah_ada, index=False)


def baca_riwayat():
    """Baca seluruh riwayat. Kalau belum ada, kembalikan tabel kosong."""
    if not os.path.exists(NAMA_FILE):
        return pd.DataFrame(columns=KOLOM)
    return pd.read_csv(NAMA_FILE)


def hapus_riwayat():
    """Hapus file riwayat."""
    if os.path.exists(NAMA_FILE):
        os.remove(NAMA_FILE)


# ===============================================================
# 3. PERHITUNGAN (semua rumus adsorpsi, tanpa kode tampilan)
# Kalau ada input yang salah, fungsi memunculkan ValueError
# dengan pesan jelas yang nanti ditampilkan oleh halaman.
# ===============================================================
# ---------------------------------------------------------------
# 1. VALIDASI DAN KONVERSI SEDERHANA
# ---------------------------------------------------------------
def cek_c0_ce(c0, ce):
    """Pastikan C0 dan Ce masuk akal."""
    if c0 <= 0:
        raise ValueError("C0 harus lebih besar dari 0.")
    if ce < 0:
        raise ValueError("Ce tidak boleh negatif.")
    if ce > c0:
        raise ValueError("Ce tidak boleh lebih besar dari C0 (adsorpsi tidak mungkin menambah konsentrasi).")


def cek_volume_massa(volume_l, massa_g):
    """Pastikan volume dan massa adsorben lebih besar dari 0."""
    if volume_l <= 0:
        raise ValueError("Volume larutan harus lebih besar dari 0.")
    if massa_g <= 0:
        raise ValueError("Massa adsorben harus lebih besar dari 0.")


def ml_ke_liter(volume_ml):
    """Ubah mL menjadi L."""
    return volume_ml / 1000


# ---------------------------------------------------------------
# 2. EFISIENSI DAN KAPASITAS ADSORPSI
# ---------------------------------------------------------------
def hitung_efisiensi(c0, ce):
    """%Efisiensi = (C0 - Ce) / C0 x 100"""
    cek_c0_ce(c0, ce)
    return (c0 - ce) / c0 * 100


def hitung_qe(c0, ce, volume_l, massa_g):
    """Qe (mg/g) = (C0 - Ce) x V / m, dengan V dalam liter dan m dalam gram."""
    cek_c0_ce(c0, ce)
    cek_volume_massa(volume_l, massa_g)
    return (c0 - ce) * volume_l / massa_g


def hitung_tabel_c0_ce(df, volume_l, massa_g):
    """
    df punya kolom 'C0' dan 'Ce'. Fungsi ini menambah kolom
    'Efisiensi (%)' dan 'Qe (mg/g)' untuk setiap baris.
    """
    if df is None or len(df) == 0:
        raise ValueError("Data tidak boleh kosong.")
    hasil = df.copy()
    daftar_efisiensi = []
    daftar_qe = []
    for nomor, baris in hasil.iterrows():
        try:
            daftar_efisiensi.append(hitung_efisiensi(baris["C0"], baris["Ce"]))
            daftar_qe.append(hitung_qe(baris["C0"], baris["Ce"], volume_l, massa_g))
        except ValueError as pesan:
            raise ValueError(f"Baris ke-{nomor + 1}: {pesan}")
    hasil["Efisiensi (%)"] = daftar_efisiensi
    hasil["Qe (mg/g)"] = daftar_qe
    return hasil


# ---------------------------------------------------------------
# 3. REGRESI LINEAR (dipakai oleh semua model)
# ---------------------------------------------------------------
def regresi_linear(x, y):
    """Mengembalikan slope, intercept, dan R^2 dari garis y = slope*x + intercept."""
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if len(x) < 3:
        raise ValueError("Minimal 3 titik data diperlukan untuk regresi linear.")
    if np.all(x == x[0]):
        raise ValueError("Semua nilai x sama, regresi linear tidak bisa dihitung.")
    hasil = stats.linregress(x, y)
    return hasil.slope, hasil.intercept, hasil.rvalue ** 2


def teks_persamaan(slope, intercept):
    """Ubah slope dan intercept jadi teks persamaan garis."""
    tanda = "+" if intercept >= 0 else "-"
    return f"y = {slope:.4f}x {tanda} {abs(intercept):.4f}"


# ---------------------------------------------------------------
# 4. ISOTERM ADSORPSI
# ---------------------------------------------------------------
def analisis_langmuir(ce, qe):
    """
    Langmuir (linear): Ce/qe = (1/qmax) x Ce + 1/(qmax x KL)
    sumbu x = Ce, sumbu y = Ce/qe
    """
    ce = np.array(ce, dtype=float)
    qe = np.array(qe, dtype=float)
    if np.any(ce <= 0) or np.any(qe <= 0):
        raise ValueError("Untuk isoterm, semua nilai Ce dan qe harus lebih besar dari 0.")
    x = ce
    y = ce / qe
    slope, intercept, r2 = regresi_linear(x, y)
    if slope <= 0 or intercept <= 0:
        raise ValueError("Data tidak cocok dengan Langmuir (slope atau intercept <= 0), qmax dan KL tidak bisa dihitung.")
    qmax = 1 / slope
    kl = slope / intercept
    return {"x": x, "y": y, "slope": slope, "intercept": intercept,
            "r2": r2, "qmax": qmax, "KL": kl}


def analisis_freundlich(ce, qe):
    """
    Freundlich (linear): log qe = log KF + (1/n) x log Ce
    sumbu x = log Ce, sumbu y = log qe
    """
    ce = np.array(ce, dtype=float)
    qe = np.array(qe, dtype=float)
    if np.any(ce <= 0) or np.any(qe <= 0):
        raise ValueError("Untuk isoterm, semua nilai Ce dan qe harus lebih besar dari 0.")
    x = np.log10(ce)
    y = np.log10(qe)
    slope, intercept, r2 = regresi_linear(x, y)
    if slope <= 0:
        raise ValueError("Data tidak cocok dengan Freundlich (slope <= 0), nilai n tidak bisa dihitung.")
    n = 1 / slope
    kf = 10 ** intercept
    return {"x": x, "y": y, "slope": slope, "intercept": intercept,
            "r2": r2, "n": n, "KF": kf}


# ---------------------------------------------------------------
# 5. KINETIKA ADSORPSI
# ---------------------------------------------------------------
def analisis_pfo(waktu, qt, qe_eksperimen):
    """
    Pseudo-first-order (linear): ln(qe - qt) = ln(qe) - k1 x t
    sumbu x = t, sumbu y = ln(qe - qt)
    Titik dengan qt >= qe eksperimen dibuang karena ln-nya tidak bisa dihitung.
    """
    waktu = np.array(waktu, dtype=float)
    qt = np.array(qt, dtype=float)
    if qe_eksperimen <= 0:
        raise ValueError("qe eksperimen harus lebih besar dari 0.")
    boleh = qt < qe_eksperimen
    jumlah_dibuang = int(np.sum(~boleh))
    x = waktu[boleh]
    y = np.log(qe_eksperimen - qt[boleh])
    slope, intercept, r2 = regresi_linear(x, y)
    k1 = -slope
    if k1 <= 0:
        raise ValueError("Data tidak cocok dengan PFO (k1 <= 0).")
    qe_hitung = np.exp(intercept)
    return {"x": x, "y": y, "slope": slope, "intercept": intercept,
            "r2": r2, "k1": k1, "qe_hitung": qe_hitung, "dibuang": jumlah_dibuang}


def analisis_pso(waktu, qt):
    """
    Pseudo-second-order (linear): t/qt = 1/(k2 x qe^2) + t/qe
    sumbu x = t, sumbu y = t/qt
    """
    waktu = np.array(waktu, dtype=float)
    qt = np.array(qt, dtype=float)
    if np.any(waktu <= 0) or np.any(qt <= 0):
        raise ValueError("Untuk PSO, semua nilai waktu dan qt harus lebih besar dari 0.")
    x = waktu
    y = waktu / qt
    slope, intercept, r2 = regresi_linear(x, y)
    if slope <= 0 or intercept <= 0:
        raise ValueError("Data tidak cocok dengan PSO (slope atau intercept <= 0).")
    qe_hitung = 1 / slope
    k2 = slope ** 2 / intercept
    return {"x": x, "y": y, "slope": slope, "intercept": intercept,
            "r2": r2, "k2": k2, "qe_hitung": qe_hitung}


# ---------------------------------------------------------------
# 6. KESIMPULAN MODEL TERBAIK
# ---------------------------------------------------------------
def kesimpulan_model(nama_a, r2_a, nama_b, r2_b):
    """Model dengan R^2 lebih besar dianggap lebih cocok."""
    if r2_a > r2_b:
        terbaik, r2_terbaik, lain, r2_lain = nama_a, r2_a, nama_b, r2_b
    else:
        terbaik, r2_terbaik, lain, r2_lain = nama_b, r2_b, nama_a, r2_a
    return (f"Model **{terbaik}** lebih cocok dengan data "
            f"(R² = {r2_terbaik:.4f}) dibandingkan {lain} (R² = {r2_lain:.4f}).")


# ===============================================================
# 4. TAMPILAN: FUNGSI BANTU DAN HALAMAN
# ===============================================================
# FUNGSI BANTU (dipakai di banyak halaman)
# ---------------------------------------------------------------
def ambil_tabel(data_contoh, kolom_wajib, kunci):
    """
    Menampilkan pilihan input: isi tabel langsung atau upload CSV.
    Mengembalikan DataFrame yang sudah bersih, atau None kalau data belum siap.
    """
    cara = st.radio("Cara input data", ["Isi tabel", "Upload CSV"],
                    horizontal=True, key=kunci + "_cara")

    if cara == "Upload CSV":
        file = st.file_uploader("Pilih file CSV", type="csv", key=kunci + "_file")
        if file is None:
            st.info("Silakan upload file CSV, atau pilih 'Isi tabel' untuk memakai data contoh.")
            return None
        tabel = pd.read_csv(file)
    else:
        st.caption("Klik sel untuk mengubah angka. Tambah baris lewat baris kosong paling bawah.")
        tabel = st.data_editor(data_contoh, num_rows="dynamic", key=kunci + "_tabel")

    # Cek kolom yang dibutuhkan
    kolom_hilang = [k for k in kolom_wajib if k not in tabel.columns]
    if kolom_hilang:
        st.error(f"Kolom tidak ditemukan: {', '.join(kolom_hilang)}. Kolom yang dibutuhkan: {', '.join(kolom_wajib)}.")
        return None

    # Ubah ke angka dan buang baris kosong
    tabel = tabel.copy()
    for k in kolom_wajib:
        if k != "Adsorben":
            tabel[k] = pd.to_numeric(tabel[k], errors="coerce")
    tabel = tabel.dropna(subset=kolom_wajib).reset_index(drop=True)

    if len(tabel) == 0:
        st.error("Data tidak boleh kosong. Isi minimal satu baris data.")
        return None
    return tabel


def input_volume_massa(kunci, volume_awal=50.0, massa_awal=0.1):
    """Input volume (mL atau L) dan massa (gram). Hasil volume dikembalikan dalam liter."""
    kolom1, kolom2 = st.columns(2)
    with kolom1:
        satuan = st.selectbox("Satuan volume", ["mL", "L"], key=kunci + "_satuan")
        awal = volume_awal if satuan == "mL" else volume_awal / 1000
        volume = st.number_input(f"Volume larutan V ({satuan})", min_value=0.0,
                                 value=awal, key=kunci + "_v_" + satuan)
    with kolom2:
        massa = st.number_input("Massa adsorben m (gram)", min_value=0.0,
                                value=massa_awal, format="%.4f", key=kunci + "_m")
    volume_l = ml_ke_liter(volume) if satuan == "mL" else volume
    return volume_l, massa


def tombol_simpan(modul, input_teks, hasil_teks, kunci):
    """Tombol untuk menyimpan hasil ke riwayat."""
    if st.button("Simpan ke riwayat", key=kunci + "_simpan"):
        simpan_riwayat(modul, input_teks, hasil_teks)
        st.success("Hasil disimpan. Lihat di menu 'Visualisasi dan Riwayat'.")


def gambar_linearisasi(x, y, slope, intercept, judul, label_x, label_y):
    """Grafik titik data dan garis regresi linear."""
    fig, ax = plt.subplots()
    ax.scatter(x, y, label="Data")
    garis_x = np.linspace(min(x), max(x), 50)
    ax.plot(garis_x, slope * garis_x + intercept, color="red", label="Regresi linear")
    ax.set_title(judul)
    ax.set_xlabel(label_x)
    ax.set_ylabel(label_y)
    ax.legend()
    return fig


def tampilkan_hasil_model(hasil, judul_grafik, label_x, label_y):
    """Menampilkan grafik linearisasi, persamaan garis, dan R²."""
    fig = gambar_linearisasi(hasil["x"], hasil["y"], hasil["slope"], hasil["intercept"],
                             judul_grafik, label_x, label_y)
    st.pyplot(fig)
    st.write(f"Persamaan garis: `{teks_persamaan(hasil['slope'], hasil['intercept'])}`")
    st.write(f"R² = **{hasil['r2']:.4f}**")


# ---------------------------------------------------------------
# HALAMAN 1: KALKULATOR EFISIENSI
# ---------------------------------------------------------------
def halaman_efisiensi():
    st.header("Kalkulator Efisiensi Adsorpsi")
    st.markdown("**Rumus:** %Efisiensi = (C0 − Ce) / C0 × 100")
    st.caption("C0 = konsentrasi awal (mg/L), Ce = konsentrasi akhir/kesetimbangan (mg/L)")

    c0 = st.number_input("Konsentrasi awal C0 (mg/L)", value=100.0)
    ce = st.number_input("Konsentrasi akhir Ce (mg/L)", value=20.0)

    try:
        efisiensi = hitung_efisiensi(c0, ce)
    except ValueError as pesan:
        st.error(str(pesan))
        return

    st.success(f"Efisiensi adsorpsi = {efisiensi:.2f} %")
    tombol_simpan("Efisiensi", f"C0={c0} mg/L; Ce={ce} mg/L",
                  f"Efisiensi={efisiensi:.2f} %", "efisiensi")


# ---------------------------------------------------------------
# HALAMAN 2: KALKULATOR Qe
# ---------------------------------------------------------------
def halaman_qe():
    st.header("Kalkulator Kapasitas Adsorpsi (Qe)")
    st.markdown("**Rumus:** Qe = (C0 − Ce) × V / m")
    st.caption("Qe dalam mg/g, V dalam liter, m dalam gram. Jika input dalam mL, otomatis dibagi 1000.")

    c0 = st.number_input("Konsentrasi awal C0 (mg/L)", value=100.0)
    ce = st.number_input("Konsentrasi akhir Ce (mg/L)", value=20.0)
    volume_l, massa = input_volume_massa("qe")

    try:
        qe = hitung_qe(c0, ce, volume_l, massa)
    except ValueError as pesan:
        st.error(str(pesan))
        return

    st.success(f"Kapasitas adsorpsi Qe = {qe:.4f} mg/g")
    tombol_simpan("Qe", f"C0={c0} mg/L; Ce={ce} mg/L; V={volume_l:.4f} L; m={massa} g",
                  f"Qe={qe:.4f} mg/g", "qe")


# ---------------------------------------------------------------
# HALAMAN 3: ANALISIS ISOTERM
# ---------------------------------------------------------------
def halaman_isoterm():
    st.header("Analisis Isoterm Adsorpsi")
    st.markdown("""
**Rumus:**
- Qe = (C0 − Ce) × V / m
- Langmuir (linear): Ce/qe = (1/qmax)·Ce + 1/(qmax·KL)  → plot Ce/qe terhadap Ce
- Freundlich (linear): log qe = log KF + (1/n)·log Ce  → plot log qe terhadap log Ce
""")
    st.caption("Satuan: C0 dan Ce dalam mg/L, V dalam mL atau L, m dalam gram, qmax dalam mg/g, KL dalam L/mg.")

    volume_l, massa = input_volume_massa("isoterm")
    contoh = data_contoh_isoterm()
    tabel = ambil_tabel(contoh, ["C0", "Ce"], "isoterm")
    if tabel is None:
        return

    try:
        tabel = hitung_tabel_c0_ce(tabel, volume_l, massa)
    except ValueError as pesan:
        st.error(str(pesan))
        return
    st.write("Data dan hasil Qe:")
    st.dataframe(tabel)

    ce = tabel["Ce"]
    qe = tabel["Qe (mg/g)"]

    # Hitung kedua model. Kalau salah satu gagal, tampilkan pesan error-nya.
    langmuir = None
    freundlich = None
    kolom_l, kolom_f = st.columns(2)
    with kolom_l:
        st.subheader("Langmuir")
        try:
            langmuir = analisis_langmuir(ce, qe)
            tampilkan_hasil_model(langmuir, "Linearisasi Langmuir", "Ce (mg/L)", "Ce/qe (g/L)")
            st.write(f"qmax = **{langmuir['qmax']:.4f}** mg/g")
            st.write(f"KL = **{langmuir['KL']:.4f}** L/mg")
        except ValueError as pesan:
            st.error(str(pesan))
    with kolom_f:
        st.subheader("Freundlich")
        try:
            freundlich = analisis_freundlich(ce, qe)
            tampilkan_hasil_model(freundlich, "Linearisasi Freundlich", "log Ce", "log qe")
            st.write(f"KF = **{freundlich['KF']:.4f}** (mg/g)(L/mg)^(1/n)")
            st.write(f"n = **{freundlich['n']:.4f}**")
        except ValueError as pesan:
            st.error(str(pesan))

    if langmuir is not None and freundlich is not None:
        kesimpulan = kesimpulan_model("Langmuir", langmuir["r2"], "Freundlich", freundlich["r2"])
        st.info(kesimpulan)
        tombol_simpan("Isoterm", f"{len(tabel)} titik data; V={volume_l:.4f} L; m={massa} g",
                      (f"Langmuir: qmax={langmuir['qmax']:.4f}, KL={langmuir['KL']:.4f}, R2={langmuir['r2']:.4f}; "
                       f"Freundlich: KF={freundlich['KF']:.4f}, n={freundlich['n']:.4f}, R2={freundlich['r2']:.4f}"),
                      "isoterm")


# ---------------------------------------------------------------
# HALAMAN 4: ANALISIS KINETIKA
# ---------------------------------------------------------------
def halaman_kinetika():
    st.header("Analisis Kinetika Adsorpsi")
    st.markdown("""
**Rumus:**
- Pseudo-first-order (PFO): ln(qe − qt) = ln qe − k1·t  → plot ln(qe − qt) terhadap t
- Pseudo-second-order (PSO): t/qt = 1/(k2·qe²) + t/qe  → plot t/qt terhadap t
""")
    st.caption("Satuan: waktu dalam menit, qt dan qe dalam mg/g, k1 dalam 1/menit, k2 dalam g/(mg·menit).")

    contoh = data_contoh_kinetika()
    tabel = ambil_tabel(contoh, ["Waktu (menit)", "qt (mg/g)"], "kinetika")
    if tabel is None:
        return

    waktu = tabel["Waktu (menit)"]
    qt = tabel["qt (mg/g)"]

    # PFO butuh qe eksperimen. Secara bawaan kita pakai qt paling besar dikali 1.05
    # supaya titik terakhir tidak dibuang (ln(0) tidak bisa dihitung).
    qe_eksperimen = st.number_input("qe eksperimen untuk PFO (mg/g)",
                                    value=float(round(qt.max() * 1.05, 2)),
                                    help="Biasanya diisi qt saat kesetimbangan. Harus lebih besar dari qt yang dipakai.")

    pfo = None
    pso = None
    kolom_a, kolom_b = st.columns(2)
    with kolom_a:
        st.subheader("Pseudo-first-order")
        try:
            pfo = analisis_pfo(waktu, qt, qe_eksperimen)
            tampilkan_hasil_model(pfo, "Linearisasi PFO", "t (menit)", "ln(qe − qt)")
            st.write(f"k1 = **{pfo['k1']:.5f}** 1/menit")
            st.write(f"qe hitung = **{pfo['qe_hitung']:.4f}** mg/g")
            if pfo["dibuang"] > 0:
                st.warning(f"{pfo['dibuang']} titik dibuang karena qt ≥ qe eksperimen.")
        except ValueError as pesan:
            st.error(str(pesan))
    with kolom_b:
        st.subheader("Pseudo-second-order")
        try:
            pso = analisis_pso(waktu, qt)
            tampilkan_hasil_model(pso, "Linearisasi PSO", "t (menit)", "t/qt (menit·g/mg)")
            st.write(f"k2 = **{pso['k2']:.5f}** g/(mg·menit)")
            st.write(f"qe hitung = **{pso['qe_hitung']:.4f}** mg/g")
        except ValueError as pesan:
            st.error(str(pesan))

    if pfo is not None and pso is not None:
        kesimpulan = kesimpulan_model("Pseudo-first-order", pfo["r2"], "Pseudo-second-order", pso["r2"])
        st.info(kesimpulan)
        tombol_simpan("Kinetika", f"{len(tabel)} titik data",
                      (f"PFO: k1={pfo['k1']:.5f}, qe={pfo['qe_hitung']:.4f}, R2={pfo['r2']:.4f}; "
                       f"PSO: k2={pso['k2']:.5f}, qe={pso['qe_hitung']:.4f}, R2={pso['r2']:.4f}"),
                      "kinetika")


# ---------------------------------------------------------------
# HALAMAN 5: PENGARUH WAKTU KONTAK
# ---------------------------------------------------------------
def halaman_waktu():
    st.header("Pengaruh Waktu Kontak")
    st.markdown("Grafik **qt (mg/g)** terhadap **waktu kontak (menit)**.")

    contoh = data_contoh_waktu()
    tabel = ambil_tabel(contoh, ["Waktu (menit)", "qt (mg/g)"], "waktu")
    if tabel is None:
        return
    if (tabel["Waktu (menit)"] < 0).any() or (tabel["qt (mg/g)"] < 0).any():
        st.error("Waktu dan qt tidak boleh negatif.")
        return

    tabel = tabel.sort_values("Waktu (menit)")
    fig, ax = plt.subplots()
    ax.plot(tabel["Waktu (menit)"], tabel["qt (mg/g)"], marker="o")
    ax.set_xlabel("Waktu kontak (menit)")
    ax.set_ylabel("qt (mg/g)")
    ax.set_title("Pengaruh waktu kontak terhadap qt")
    st.pyplot(fig)

    waktu_optimum = tabel.loc[tabel["qt (mg/g)"].idxmax(), "Waktu (menit)"]
    st.write(f"qt tertinggi = **{tabel['qt (mg/g)'].max():.4f} mg/g** pada menit ke-**{waktu_optimum:g}**.")
    tombol_simpan("Waktu kontak", f"{len(tabel)} titik data",
                  f"qt maks={tabel['qt (mg/g)'].max():.4f} mg/g pada {waktu_optimum:g} menit", "waktu")


# ---------------------------------------------------------------
# HALAMAN 6: PENGARUH KONSENTRASI AWAL
# ---------------------------------------------------------------
def halaman_konsentrasi():
    st.header("Pengaruh Konsentrasi Awal")
    st.markdown("""
**Rumus:**
- %Efisiensi = (C0 − Ce) / C0 × 100
- Qe = (C0 − Ce) × V / m
""")
    volume_l, massa = input_volume_massa("konsentrasi")
    contoh = data_contoh_konsentrasi()
    tabel = ambil_tabel(contoh, ["C0", "Ce"], "konsentrasi")
    if tabel is None:
        return

    try:
        tabel = hitung_tabel_c0_ce(tabel, volume_l, massa)
    except ValueError as pesan:
        st.error(str(pesan))
        return
    tabel = tabel.sort_values("C0")
    st.dataframe(tabel)

    # Dua grafik: efisiensi dan Qe terhadap C0
    kolom1, kolom2 = st.columns(2)
    with kolom1:
        fig1, ax1 = plt.subplots()
        ax1.plot(tabel["C0"], tabel["Efisiensi (%)"], marker="o", color="green")
        ax1.set_xlabel("C0 (mg/L)")
        ax1.set_ylabel("Efisiensi (%)")
        ax1.set_title("Efisiensi vs C0")
        st.pyplot(fig1)
    with kolom2:
        fig2, ax2 = plt.subplots()
        ax2.plot(tabel["C0"], tabel["Qe (mg/g)"], marker="o", color="blue")
        ax2.set_xlabel("C0 (mg/L)")
        ax2.set_ylabel("Qe (mg/g)")
        ax2.set_title("Qe vs C0")
        st.pyplot(fig2)

    tombol_simpan("Konsentrasi awal", f"{len(tabel)} variasi C0; V={volume_l:.4f} L; m={massa} g",
                  f"Efisiensi {tabel['Efisiensi (%)'].min():.2f}-{tabel['Efisiensi (%)'].max():.2f} %; "
                  f"Qe {tabel['Qe (mg/g)'].min():.4f}-{tabel['Qe (mg/g)'].max():.4f} mg/g",
                  "konsentrasi")


# ---------------------------------------------------------------
# HALAMAN 7: PERBANDINGAN ADSORBEN
# ---------------------------------------------------------------
def halaman_perbandingan():
    st.header("Perbandingan Adsorben")
    st.markdown("""
**Rumus:**
- %Efisiensi = (C0 − Ce) / C0 × 100
- Qe = (C0 − Ce) × V / m  (V dalam liter = V_mL / 1000)
""")
    st.caption("Kolom: Adsorben (nama bebas), C0 (mg/L), Ce (mg/L), V_mL (mL), m_g (gram).")

    contoh = data_contoh_perbandingan()
    kolom_wajib = ["Adsorben", "C0", "Ce", "V_mL", "m_g"]
    tabel = ambil_tabel(contoh, kolom_wajib, "banding")
    if tabel is None:
        return

    # Hitung efisiensi dan Qe untuk tiap adsorben
    daftar_efisiensi = []
    daftar_qe = []
    for nomor, baris in tabel.iterrows():
        try:
            daftar_efisiensi.append(hitung_efisiensi(baris["C0"], baris["Ce"]))
            daftar_qe.append(hitung_qe(baris["C0"], baris["Ce"],
                                           ml_ke_liter(baris["V_mL"]), baris["m_g"]))
        except ValueError as pesan:
            st.error(f"Baris ke-{nomor + 1} ({baris['Adsorben']}): {pesan}")
            return
    tabel["Efisiensi (%)"] = daftar_efisiensi
    tabel["Qe (mg/g)"] = daftar_qe
    st.dataframe(tabel)

    kolom1, kolom2 = st.columns(2)
    with kolom1:
        fig1, ax1 = plt.subplots()
        ax1.bar(tabel["Adsorben"], tabel["Efisiensi (%)"], color="green")
        ax1.set_ylabel("Efisiensi (%)")
        ax1.set_title("Perbandingan efisiensi")
        plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")
        st.pyplot(fig1)
    with kolom2:
        fig2, ax2 = plt.subplots()
        ax2.bar(tabel["Adsorben"], tabel["Qe (mg/g)"], color="blue")
        ax2.set_ylabel("Qe (mg/g)")
        ax2.set_title("Perbandingan Qe")
        plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
        st.pyplot(fig2)

    terbaik = tabel.loc[tabel["Efisiensi (%)"].idxmax(), "Adsorben"]
    st.info(f"Adsorben dengan efisiensi tertinggi: **{terbaik}**.")
    tombol_simpan("Perbandingan adsorben", ", ".join(tabel["Adsorben"].astype(str)),
                  "; ".join(f"{a}: {e:.2f} %, {q:.4f} mg/g" for a, e, q in
                            zip(tabel["Adsorben"], tabel["Efisiensi (%)"], tabel["Qe (mg/g)"])),
                  "banding")


# ---------------------------------------------------------------
# HALAMAN 8: VISUALISASI DAN RIWAYAT
# ---------------------------------------------------------------
def halaman_riwayat():
    st.header("Visualisasi dan Riwayat")
    data = baca_riwayat()

    if len(data) == 0:
        st.info("Riwayat masih kosong. Simpan hasil dari halaman lain dengan tombol 'Simpan ke riwayat'.")
        return

    st.dataframe(data)

    # Grafik batang jumlah analisis per modul
    jumlah = data["Modul"].value_counts()
    fig, ax = plt.subplots()
    ax.bar(jumlah.index, jumlah.values)
    ax.set_ylabel("Jumlah analisis tersimpan")
    ax.set_title("Jumlah analisis per modul")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    st.pyplot(fig)

    st.download_button("Download riwayat (CSV)", data.to_csv(index=False).encode("utf-8"),
                       file_name="riwayat_adsorplab.csv", mime="text/csv")

    if st.button("Hapus semua riwayat"):
        hapus_riwayat()
        st.success("Riwayat dihapus.")
        st.rerun()


# ---------------------------------------------------------------
# NAVIGASI SIDEBAR
# ---------------------------------------------------------------
HALAMAN = {
    "1. Kalkulator Efisiensi": halaman_efisiensi,
    "2. Kalkulator Kapasitas (Qe)": halaman_qe,
    "3. Analisis Isoterm": halaman_isoterm,
    "4. Analisis Kinetika": halaman_kinetika,
    "5. Pengaruh Waktu Kontak": halaman_waktu,
    "6. Pengaruh Konsentrasi Awal": halaman_konsentrasi,
    "7. Perbandingan Adsorben": halaman_perbandingan,
    "8. Visualisasi dan Riwayat": halaman_riwayat,
}

st.title("AdsorpLab")
st.sidebar.title("Menu")
pilihan = st.sidebar.radio("Pilih fitur", list(HALAMAN.keys()))
HALAMAN[pilihan]()
