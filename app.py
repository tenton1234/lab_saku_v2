"""
Lab Saku Masyarakat v2 : Kematangan Buah & Kesegaran Ikan
Jalankan:  streamlit run app.py
"""
import numpy as np
import streamlit as st

import analisis_citra as ac
import simulasi as sim

st.set_page_config(page_title="Lab Saku: Buah & Ikan", layout="wide")


def tampil(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:                       # Streamlit versi lama
        st.image(img, caption=caption, use_container_width=True)


PENAFIAN = ("Hasil ini adalah **perkiraan awal berdasarkan warna foto**, bukan pengganti penilaian ahli "
            "atau uji laboratorium. Aplikasi ini masih dalam tahap pengembangan dan **belum divalidasi dengan data lapangan**.")

st.title("🔬 Lab Saku Masyarakat: Buah & Ikan")
st.write("Alat bantu **skrining dan edukasi** untuk menilai kematangan buah dan kesegaran ikan "
         "dengan kamera ponsel, berdasarkan fisika warna (ruang warna CIELAB) dan standar organoleptik SNI.")

with st.sidebar:
    st.header("📋 Cara Memotret")
    st.info(
        "1. Taruh **kertas HVS putih** di **pojok kiri atas** foto (untuk kalibrasi cahaya).\n"
        "2. Gunakan **latar polos** yang lebih gelap dari kertas (kain/meja polos), bukan putih.\n"
        "3. Cahaya terang dan merata, **tanpa blitz** dan tanpa bayangan.\n"
        "4. Objek di tengah, foto tajam (tidak goyang).\n"
        "5. Matikan filter/HDR kamera bila bisa."
    )
    st.warning("Foto yang tidak sesuai panduan akan ditolak atau diberi peringatan.")
    st.divider()
    st.caption("Dikembangkan untuk Tugas Pengabdian Masyarakat (Fisika Komputasi 2).")

tab_buah, tab_ikan, tab_info = st.tabs(["🍌 Kematangan Buah", "🐟 Kesegaran Ikan", "📚 Dasar Ilmiah & Batasan"])

# =============================================================================
# BUAH
# =============================================================================
with tab_buah:
    st.header("Kematangan Buah")
    st.caption("Dasar: perubahan warna kulit akibat degradasi klorofil dan sintesis karotenoid, "
               "diukur di ruang warna CIELAB (L*, a*, b*, sudut hue h*).")
    kiri, kanan = st.columns([1, 1.2])
    with kiri:
        jenis_nama = st.radio("Jenis buah", ["Pisang (Cavendish)", "Tomat"], horizontal=True, key="jb")
        jenis = "pisang" if jenis_nama.startswith("Pisang") else "tomat"
        sumber = st.radio("Sumber foto", ["Simulasi", "Unggah foto", "Kamera"], horizontal=True, key="sb")
        img = None
        if sumber == "Simulasi":
            daftar = list(sim.PISANG_SIM) if jenis == "pisang" else list(sim.TOMAT_SIM)
            pil = st.selectbox("Kondisi simulasi", daftar, key="sim_buah_" + jenis)
            img = sim.buat_buah(pil, np.random.default_rng(42))
            tampil(img, "Simulasi (warna dibuat dari nilai rujukan jurnal)")
            st.caption("⚠️ Simulasi hanya untuk demo kode. Hasil benar di sini **bukan bukti akurasi** pada foto nyata.")
        elif sumber == "Unggah foto":
            f = st.file_uploader("Unggah foto buah (JPG/PNG)", type=["jpg", "jpeg", "png"], key="up_buah")
            if f:
                img = ac.buka_gambar(f)
                tampil(img, "Foto asli")
        else:
            f = st.camera_input("Ambil foto buah", key="cam_buah")
            if f:
                img = ac.buka_gambar(f)
        ada_kertas = st.checkbox("Foto memakai kertas putih di pojok kiri atas (disarankan)", value=True, key="kertas_buah")
        kekerasan = st.radio("Kekerasan saat ditekan lembut", ["Keras", "Agak lunak", "Lunak / berair"],
                             horizontal=True, key="keras_buah",
                             help="Warna saja tidak cukup menilai kematangan; kekerasan membantu mengoreksi.")
    with kanan:
        if img is not None and st.button("🔍 Analisis Kematangan", key="btn_buah"):
            hasil = ac.analisis_buah(img, jenis, pakai_ref=ada_kertas, kekerasan=kekerasan)
            if hasil["gagal"]:
                st.error("📷 Foto tidak dapat dianalisis: " + hasil["gagal"] + " Silakan ulangi sesuai panduan.")
            else:
                if hasil["label"] == "Mentah":
                    st.info(f"🍏 **{hasil['label']}**")
                elif hasil["label"] == "Menuju matang":
                    st.info(f"🍌 **{hasil['label']}**")
                elif hasil["label"] == "Matang optimal":
                    st.success(f"✅ **{hasil['label']}**")
                else:
                    st.warning(f"⚠️ **{hasil['label']}**")
                st.write(hasil["keterangan"])
                st.write("**Saran:** " + hasil["saran"])
                cols = st.columns(len(hasil["metrik"]))
                for c, (n, v) in zip(cols, hasil["metrik"]):
                    c.metric(n, v)
                st.write(f"**Tingkat keyakinan:** {hasil['keyakinan']}  |  Area objek: {hasil['metode']}")
                for p in hasil["peringatan"]:
                    st.warning("• " + p)
                tampil(hasil["overlay"], "Area yang dianalisis (garis hijau) setelah kalibrasi")
                st.caption(PENAFIAN)

# =============================================================================
# IKAN
# =============================================================================
with tab_ikan:
    st.header("Kesegaran Ikan (skor organoleptik SNI 2729:2013)")
    st.caption("Kesegaran dinilai dari beberapa ciri sekaligus (mata, insang, lendir, bau, tekstur) dengan skala 1-9; "
               "ikan dinyatakan segar bila skor rata-rata ≥ 7. Kamera hanya **membantu menyarankan** skor mata dan insang; "
               "bau, lendir, dan tekstur harus Anda nilai sendiri.")
    st.info("Aplikasi ini **tidak dapat mendeteksi formalin atau bahan pengawet**. Warna tidak cukup untuk itu. "
            "Gunakan test kit formalin atau uji laboratorium bila ragu.")

    sumber_ikan = st.radio("Sumber foto mata & insang", ["Simulasi", "Unggah foto", "Tanpa foto (isi manual)"],
                           horizontal=True, key="si")
    img_insang = img_mata = None
    c1, c2 = st.columns(2)
    if sumber_ikan == "Simulasi":
        with c1:
            pi = st.selectbox("Kondisi insang (simulasi)", list(sim.INSANG_SIM), key="sim_insang")
            img_insang = sim.adegan_dekat(sim.lab_ke_rgb(*sim.INSANG_SIM[pi]), np.random.default_rng(1))
            tampil(img_insang, "Simulasi insang")
        with c2:
            pm = st.selectbox("Kondisi mata (simulasi)", list(sim.MATA_SIM), key="sim_mata")
            img_mata = sim.adegan_mata(sim.MATA_SIM[pm], np.random.default_rng(2))
            tampil(img_mata, "Simulasi mata")
        st.caption("⚠️ Simulasi hanya untuk demo kode, bukan bukti akurasi.")
    elif sumber_ikan == "Unggah foto":
        with c1:
            f = st.file_uploader("Foto dekat INSANG (JPG/PNG)", type=["jpg", "jpeg", "png"], key="up_insang")
            if f:
                img_insang = ac.buka_gambar(f)
        with c2:
            f = st.file_uploader("Foto dekat MATA (JPG/PNG)", type=["jpg", "jpeg", "png"], key="up_mata")
            if f:
                img_mata = ac.buka_gambar(f)
    ada_kertas_ikan = st.checkbox("Foto memakai kertas putih di pojok kiri atas", value=True, key="kertas_ikan")

    saran = {"insang": None, "mata": None}
    infos = {}
    for bagian, im in (("insang", img_insang), ("mata", img_mata)):
        if im is not None:
            h = ac.analisis_ikan_foto(im, bagian, pakai_ref=ada_kertas_ikan)
            infos[bagian] = h
            if not h["gagal"]:
                saran[bagian] = h["skor"]

    st.subheader("Penilaian organoleptik")
    st.caption("Pilih deskripsi yang paling sesuai dengan ikan. Untuk mata dan insang, pilihan awal diisi dari saran kamera "
               "(jika ada) dan **boleh Anda ubah**.")
    pilihan = {}
    for bagian, judul in (("mata", "👁️ Mata"), ("insang", "🩸 Insang"), ("lendir", "💧 Lendir permukaan badan"),
                          ("bau", "👃 Bau"), ("tekstur", "✋ Tekstur daging (tekan dengan jari)")):
        opsi = ac.SNI_OPSI[bagian]
        label = [f"{s}: {d}" for s, d in opsi]
        idx = ac.indeks_opsi(bagian, saran[bagian]) if saran.get(bagian) else 0
        ket = ""
        if bagian in infos:
            h = infos[bagian]
            ket = ("⚠️ " + h["gagal"]) if h["gagal"] else f"Saran kamera: skor sekitar {h['skor']}"
        pilih = st.selectbox(judul + (f"  ({ket})" if ket else ""), label, index=idx, key=f"{bagian}_{saran.get(bagian)}")
        pilihan[bagian] = opsi[label.index(pilih)][0]

    if st.button("🔍 Hitung Skor Kesegaran", key="btn_ikan"):
        hs = ac.hitung_skor_sni(pilihan)
        m1, m2 = st.columns(2)
        m1.metric("Skor rata-rata (dari 5 parameter)", f"{hs['rata']:.1f} / 9")
        m2.metric("Skor terendah", f"{hs['minimum']}")
        if hs["segar"] and hs["minimum"] > 5:
            st.success("✅ **Indikasi segar** (skor ≥ 7). Tetap cium dan periksa sendiri sebelum dimasak.")
        elif hs["segar"]:
            st.warning("⚠️ Rata-rata ≥ 7 tetapi ada ciri yang buruk. **Hati-hati**, sebaiknya jangan dibeli.")
        else:
            st.error("🚨 **Kurang segar** (skor < 7). Tidak memenuhi batas mutu ikan segar. Sebaiknya tidak dibeli atau dimasak segera dengan matang sempurna.")
        for c in hs["catatan"]:
            st.warning(c)
        st.caption("Catatan: SNI menilai 6 parameter (termasuk sayatan daging). Sayatan daging tidak dinilai di sini karena "
                   "membutuhkan ikan dipotong. " + PENAFIAN)
        for bagian, h in infos.items():
            if not h["gagal"] and h["peringatan"]:
                for p in h["peringatan"]:
                    st.warning(f"Foto {bagian}: {p}")

# =============================================================================
# INFO
# =============================================================================
with tab_info:
    st.header("Dasar Ilmiah dan Batasan")
    st.subheader("Rujukan yang dipakai")
    st.markdown(
        "- **Pisang (Cavendish):** sudut hue CIELAB kulit menurun selama pematangan, dari sekitar 98,7° (R2) ke 82,0° (R7); "
        "stadium mengikuti skala warna kulit 1-7. *(Lengkapi sitasi lengkap sebelum dikutip di makalah.)*\n"
        "- **Tomat:** tahap kematangan USDA (hijau, breaker, turning, pink, light red, red). Nilai a* kulit: negatif "
        "(hijau/breaker), 0-10 (turning), 10-20 (pink), > 20 (matang); L* menurun dari sekitar 66 ke 40.\n"
        "- **Ikan:** SNI 2729:2013 Ikan Segar, uji organoleptik skala 1-9, nilai minimal 7 untuk mutu segar; "
        "parameter mata, insang, lendir, daging, bau, tekstur."
    )
    st.subheader("Hal yang ditandai [ASUMSI] di kode (perlu kalibrasi dengan data nyata)")
    st.markdown(
        "- Ambang warna insang dan kejernihan mata dari foto.\n"
        "- Ambang bercak cokelat pisang.\n"
        "- Ambang kualitas foto (buram, silau).\n"
        "- Rentang hue/a* dari alat colorimeter belum tentu sama dengan hasil kamera ponsel."
    )
    st.subheader("Batasan penting")
    st.markdown(
        "- Warna hanya satu indikator; kematangan dan kesegaran juga ditentukan bau, tekstur, dan rasa.\n"
        "- Pisang dan tomat berbeda varietas dapat berbeda warna matang. Aplikasi ini baru mencakup Cavendish dan tomat umum.\n"
        "- **Tidak mendeteksi formalin/pengawet.**\n"
        "- Hasil simulasi bukan bukti akurasi. Validasi dengan data lapangan adalah tahap berikutnya."
    )
