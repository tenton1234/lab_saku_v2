"""
analisis_citra.py
=================
Inti perhitungan (tanpa Streamlit) untuk modul:
  - Kematangan buah (pisang Cavendish, tomat)
  - Kesegaran ikan (skor organoleptik SNI 2729:2013 + estimasi warna insang & mata)

Prinsip desain
--------------
1. Semua ambang diletakkan di bagian "PARAMETER RUJUKAN" dan diberi status:
     [JURNAL]   = berasal dari publikasi (lihat komentar sumber)
     [ASUMSI]   = tebakan awal yang WAJIB dikalibrasi dengan data nyata nanti
2. Warna dihitung di ruang CIELAB (L*, a*, b*, h*), bukan rata-rata Hue HSV.
3. Foto dikalibrasi dengan kertas putih di pojok kiri atas (di ruang cahaya linear),
   dan kalibrasi DITOLAK bila kertas tidak valid (terlalu gelap/silau/tidak rata).
4. Hasil selalu disertai peringatan kualitas foto dan tingkat keyakinan kualitatif.
"""
import numpy as np
import cv2
from PIL import Image, ImageOps

# =============================================================================
# PARAMETER RUJUKAN
# =============================================================================

# --- PISANG (Cavendish) -----------------------------------------------------
# [JURNAL] Sudut hue (h*) kulit pisang menurun selama pematangan:
#   R2=98.7, R3=97.3, R4=92.7, R5=89.4, R6=87.5, R7=82.0 derajat
#   (publikasi pematangan pisang non-invasif, Univ. Bonn, 2021 -> LENGKAPI sitasi
#    lengkap (penulis, jurnal) sebelum dikutip di makalah).
#   Skala R1-R7 mengikuti skala warna kulit pisang (mis. von Loesecke):
#   R1 hijau penuh ... R6 kuning penuh ... R7 kuning dengan bercak cokelat.
PISANG_HUE_RUJUKAN = {"R2": 98.7, "R3": 97.3, "R4": 92.7, "R5": 89.4, "R6": 87.5, "R7": 82.0}

# Batas kelompok = titik tengah antar stadium rujukan (dihitung, bukan dari jurnal):
#   R3|R4 = (97.3+92.7)/2 = 95.0 ; R5|R6 = (89.4+87.5)/2 = 88.45 ; R6|R7 = (87.5+82.0)/2 = 84.75
PISANG_BATAS_HUE = (95.0, 88.45, 84.75)

# [ASUMSI] Bercak cokelat: piksel jauh lebih gelap (L* < median-15) dan hue < 80.
#          Literatur memakai "brown spot area (%BSA)" sebagai fitur; ambang ini perlu kalibrasi.
PISANG_BERCAK_TINGGI = 0.10     # >= 10% permukaan -> dianggap R7 / sangat matang
PISANG_BERCAK_SEDANG = 0.04

# --- TOMAT -------------------------------------------------------------------
# [JURNAL] Tahap kematangan USDA (hijau, breaker, turning, pink, light red, red) dan
#   nilai a* kulit: breaker & hijau a* < 0 ; turning 0-10 ; pink 10-20 ; matang (light red) > 20.
#   (sumber nilai a*: dokumen paten/penelitian warna tomat; ambang bergantung kultivar
#    -> cek ulang dengan jurnal kultivar tomat yang dipakai).
TOMAT_BATAS_A = (0.0, 10.0, 20.0)
# [JURNAL] L* menurun saat matang: hijau ~65.9, breaker ~59.9, turning ~54.8, pink ~47.9, merah ~40.5
TOMAT_L_RUJUKAN = {"hijau": 65.9, "breaker": 59.9, "turning": 54.8, "pink": 47.9, "merah": 40.5}

# --- IKAN: SNI 2729:2013 (skala 1-9, batas mutu segar minimal 7) -------------
# [JURNAL/SNI] Skor dan deskripsi mata, insang, bau mengikuti tabel SNI yang dikutip jurnal
#   organoleptik ikan (mis. jurnal BRIN 2024 & jurnal Univ. Ponorogo). Deskripsi lendir dan
#   tekstur di bawah adalah RINGKASAN -> cocokkan dengan dokumen SNI 2729:2013 resmi.
SNI_BATAS_SEGAR = 7.0
SNI_OPSI = {
    "mata": [
        (9, "Cerah, bola mata menonjol, kornea jernih"),
        (8, "Cerah, bola mata rata, kornea jernih"),
        (7, "Agak cerah, bola mata rata, pupil agak keabu-abuan, kornea agak keruh"),
        (6, "Bola mata agak cekung, pupil berubah keabu-abuan, kornea agak keruh"),
        (5, "Bola mata agak cekung, pupil keabu-abuan, kornea agak keruh"),
        (3, "Bola mata cekung, pupil mulai putih susu, kornea keruh"),
        (1, "Bola mata sangat cekung, kornea agak kuning"),
    ],
    "insang": [
        (9, "Merah cemerlang, tanpa lendir"),
        (7, "Merah muda, agak pudar"),
        (5, "Mulai berubah, merah kecokelatan, sedikit lendir"),
        (3, "Merah cokelat, lendir tebal"),
        (1, "Merah cokelat dengan sedikit putih, lendir tebal"),
    ],
    "lendir": [
        (9, "Lapisan lendir jernih, transparan, mengkilap cerah"),
        (7, "Lendir mulai agak keruh"),
        (5, "Lendir mulai keruh dan lebih tebal"),
        (3, "Lendir tebal, menggumpal, putih susu"),
        (1, "Lendir sangat tebal, kuning kecokelatan"),
    ],
    "bau": [
        (9, "Sangat segar, khas jenis ikan"),
        (8, "Segar, khas jenis ikan"),
        (7, "Netral"),
        (6, "Mulai berubah dari netral"),
        (5, "Sedikit bau indol"),
        (3, "Bau indol"),
        (1, "Busuk dan indol tajam"),
    ],
    "tekstur": [
        (9, "Padat, kompak, sangat elastis (bekas tekanan jari cepat kembali)"),
        (7, "Padat, elastis"),
        (5, "Agak lunak, kurang elastis"),
        (3, "Lunak, bekas tekanan jari lambat kembali"),
        (1, "Sangat lunak, mudah hancur"),
    ],
}
# [ASUMSI] Titik acuan warna insang dari deskripsi SNI (merah cemerlang -> pudar -> kecokelatan).
#          Nilai a* dan h* di bawah WAJIB dikalibrasi dengan foto insang nyata + skor panelis.
INSANG_ATURAN = [   # (a*_min, h*_maks, skor)
    (35.0, 38.0, 9),
    (22.0, 42.0, 7),
    (12.0, 50.0, 5),
    (6.0, 90.0, 3),
]
# [ASUMSI] Kejernihan kornea mata dari kegelapan pupil (persentil 5 L*): pupil jernih sangat gelap,
#          kornea keruh/putih susu menaikkan L*. Kecembungan bola mata tidak bisa dinilai dari foto.
MATA_ATURAN = [(22.0, 8), (32.0, 7), (45.0, 5)]   # (p5_L_maks, skor); selebihnya 3


# =============================================================================
# UTILITAS GAMBAR & WARNA
# =============================================================================
def buka_gambar(file_atau_path, sisi_maks=800):
    """Buka foto, putar sesuai EXIF, ubah ke RGB uint8, kecilkan agar cepat."""
    img = ImageOps.exif_transpose(Image.open(file_atau_path)).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]
    s = max(h, w)
    if s > sisi_maks:
        f = sisi_maks / s
        arr = cv2.resize(arr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return arr


def srgb_ke_linear(x):
    x = np.asarray(x, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_ke_srgb(l):
    l = np.clip(l, 0.0, 1.0)
    s = np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)
    return s * 255.0


def rgb_ke_lab(rgb_uint8):
    """RGB uint8 -> CIELAB float32 satuan asli (L* 0-100; a*, b* sekitar -128..127)."""
    return cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def wilayah_referensi(shape):
    h, w = shape[:2]
    return slice(int(h * 0.05), int(h * 0.18)), slice(int(w * 0.05), int(w * 0.22))


def cek_referensi(roi):
    """Periksa apakah area pojok kiri atas benar-benar kertas putih yang layak dipakai."""
    px = roi.reshape(-1, 3).astype(np.float64)
    m = px.mean(axis=0)
    cerah = float(m.mean())
    sat = float((m.max() - m.min()) / max(m.max(), 1.0))
    sebaran = float(px.std(axis=0).mean())
    gagal, peringatan = None, []
    if cerah > 252:
        gagal = "Area putih terlalu silau (jenuh). Kurangi cahaya langsung/blitz."
    elif cerah < 150:
        gagal = "Kertas putih tidak terlihat atau terlalu gelap di pojok kiri atas."
    elif sat > 0.40:
        gagal = "Area pojok kiri atas bukan kertas putih (warnanya terlalu pekat)."
    elif sebaran > 15:
        gagal = "Kertas tidak rata (ada bayangan, lipatan, atau benda lain)."
    else:
        if cerah < 180:
            peringatan.append("Kertas putih agak gelap; tambah cahaya agar kalibrasi lebih baik.")
        if sat > 0.20:
            peringatan.append("Cahaya tampak berwarna (mis. lampu kuning); kalibrasi mengoreksi sebagian saja.")
    return gagal, peringatan, {"cerah": cerah, "saturasi": sat, "sebaran": sebaran}


def kalibrasi_putih(img, roi, target=240.0):
    """Skala per-kanal di ruang cahaya LINEAR agar kertas menjadi putih netral (target)."""
    ref = srgb_ke_linear(np.median(roi.reshape(-1, 3), axis=0))
    tgt = srgb_ke_linear(np.array([target] * 3))
    gain = tgt / np.maximum(ref, 1e-4)
    lin = srgb_ke_linear(img) * gain
    return np.clip(linear_ke_srgb(lin), 0, 255).astype(np.uint8)


def mask_tengah(shape, bagian=0.5):
    h, w = shape[:2]
    m = np.zeros((h, w), bool)
    y0, y1 = int(h * (0.5 - bagian / 2)), int(h * (0.5 + bagian / 2))
    x0, x1 = int(w * (0.5 - bagian / 2)), int(w * (0.5 + bagian / 2))
    m[y0:y1, x0:x1] = True
    ys, xs = wilayah_referensi(shape)
    m[ys, xs] = False
    return m


def latar_tepi(lab):
    """Warna latar (median Lab) dari pita tepi foto, di luar area kertas referensi."""
    h, w = lab.shape[:2]
    valid = np.ones((h, w), bool)
    ys, xs = wilayah_referensi(lab.shape)
    valid[max(0, ys.start - 4):ys.stop + 4, max(0, xs.start - 4):xs.stop + 4] = False
    b = max(2, int(min(h, w) * 0.04))
    tepi = np.zeros((h, w), bool)
    tepi[:b, :] = tepi[-b:, :] = tepi[:, :b] = tepi[:, -b:] = True
    tepi &= valid
    return np.median(lab[tepi], axis=0), valid


def segmentasi_objek(img):
    """Pisahkan objek dari latar dengan jarak warna terhadap warna tepi foto."""
    h, w = img.shape[:2]
    lab = rgb_ke_lab(img)
    latar, valid = latar_tepi(lab)
    dE = np.linalg.norm(lab - latar, axis=2)
    m = ((dE > 18) & valid).astype(np.uint8)
    k = max(3, int(min(h, w) * 0.015) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    n, lbl, stat, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        i = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
        m = (lbl == i).astype(np.uint8)
    m = cv2.erode(m, ker).astype(bool)
    frac = float(m.mean())
    if 0.03 <= frac <= 0.90:
        return m, "otomatis (segmentasi terhadap warna latar)"
    return mask_tengah(img.shape), "cadangan (kotak tengah foto)"


def statistik(lab, mask, buang_sorotan=True):
    """Median L*, a*, b* pada objek; h* dihitung dari median a*, b* (aman untuk warna merah)."""
    px = lab[mask]
    if len(px) == 0:
        raise ValueError("Area objek kosong.")
    if buang_sorotan:
        C = np.hypot(px[:, 1], px[:, 2])
        keep = ~((px[:, 0] > 88) & (C < 12))
        if keep.sum() >= 50:
            px = px[keep]
    med = np.median(px, axis=0)
    h = float(np.degrees(np.arctan2(med[2], med[1])) % 360)
    return {"L": float(med[0]), "a": float(med[1]), "b": float(med[2]),
            "C": float(np.hypot(med[1], med[2])), "h": h, "n": int(len(px)), "px": px}


def fraksi_bercak(px):
    L = px[:, 0]
    h = np.degrees(np.arctan2(px[:, 2], px[:, 1])) % 360
    C = np.hypot(px[:, 1], px[:, 2])
    return float(np.mean((L < np.median(L) - 15) & (h < 80) & (C > 8)))


def cek_kualitas(img):
    """Peringatan kualitas foto: buram dan terlalu gelap/terang."""
    pesan = []
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    var_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if var_lap < 20:       # [ASUMSI] ambang awal
        pesan.append("Foto kemungkinan buram; ulangi dengan fokus yang tajam.")
    klip_terang = float(np.mean((img >= 250).all(axis=2)))
    klip_gelap = float(np.mean((img <= 5).all(axis=2)))
    if klip_terang > 0.10:
        pesan.append("Terlalu banyak area terlalu terang (silau).")
    if klip_gelap > 0.10:
        pesan.append("Terlalu banyak area terlalu gelap; tambah cahaya.")
    return pesan


def proses_foto(img, pakai_ref=True, mode="segmentasi"):
    """Kalibrasi + pemilihan area objek + statistik warna. Mengembalikan dict atau {'gagal': pesan}."""
    peringatan = []
    if pakai_ref:
        ys, xs = wilayah_referensi(img.shape)
        roi = img[ys, xs]
        gagal, p_ref, info = cek_referensi(roi)
        if gagal:
            return {"gagal": gagal}
        # Kertas harus tampak LEBIH TERANG dari latar; jika tidak, kemungkinan itu bukan kertas
        # (mis. meja abu-abu polos yang kebetulan rata dan netral).
        L_ref = float(rgb_ke_lab(roi.reshape(-1, 1, 3))[:, 0, 0].mean())
        L_latar = float(latar_tepi(rgb_ke_lab(img))[0][0])
        if L_ref < L_latar + 4.0:
            return {"gagal": "Kertas putih tidak tampak lebih terang dari latar. Pastikan kertas putih ada di pojok "
                             "kiri atas dan latar foto polos berwarna lebih gelap/berbeda dari kertas."}
        peringatan += p_ref
        kal = kalibrasi_putih(img, roi)
    else:
        kal = img.copy()
        peringatan.append("Tanpa kertas putih: warna TIDAK dikalibrasi, hasil jauh kurang andal.")
    lab = rgb_ke_lab(kal)
    if mode == "segmentasi":
        mask, metode = segmentasi_objek(kal)
        if metode.startswith("cadangan"):
            peringatan.append("Objek tidak terpisah jelas dari latar; dipakai kotak tengah foto. Taruh objek di latar polos.")
    else:
        mask, metode = mask_tengah(kal.shape), "kotak tengah foto"
    st = statistik(lab, mask)
    peringatan += cek_kualitas(img)
    overlay = kal.copy()
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnt, -1, (0, 200, 0), 2)
    return {"gagal": None, "kal": kal, "lab": lab, "mask": mask, "metode": metode,
            "stat": st, "peringatan": peringatan, "overlay": overlay}


# =============================================================================
# BUAH
# =============================================================================
SARAN_BUAH = {
    "Mentah": "Belum siap dimakan. Simpan di suhu ruang. Pisang hijau jangan dimasukkan ke kulkas (suhu dingin dapat merusak kulit dan menghambat pematangan).",
    "Menuju matang": "Sedang proses pematangan. Cocok dibeli jika akan dimakan dalam beberapa hari ke depan.",
    "Matang optimal": "Warna menunjukkan tingkat matang yang umumnya dicari untuk dimakan langsung.",
    "Sangat matang / lewat matang": "Segera dimakan atau diolah (kue, smoothie, selai). Periksa bagian yang busuk, berair, atau berbau asam.",
}


def klasifikasi_pisang(st, bercak, kekerasan):
    h = st["h"]
    jarak = min(abs(h - b) for b in PISANG_BATAS_HUE)
    if kekerasan == "Lunak / berair":
        label, kode = "Sangat matang / lewat matang", "R7"
        ket = "Dipilih karena buah terasa lunak/berair saat ditekan (warna saja tidak cukup)."
    elif bercak >= PISANG_BERCAK_TINGGI or h < PISANG_BATAS_HUE[2]:
        label, kode = "Sangat matang / lewat matang", "R7"
        ket = f"Hue {h:.1f}° rendah atau bercak cokelat {bercak*100:.0f}% (rujukan R7: hue sekitar 82°)."
    elif h >= PISANG_BATAS_HUE[0]:
        label, kode = "Mentah", "R1-R3"
        ket = f"Hue {h:.1f}° masih tinggi (hijau); rujukan R2-R3 sekitar 97-99°."
    elif h >= PISANG_BATAS_HUE[1]:
        label, kode = "Menuju matang", "R4-R5"
        ket = f"Hue {h:.1f}° (rujukan R4 sekitar 92,7°, R5 sekitar 89,4°)."
    else:
        label, kode = "Matang optimal", "R6"
        ket = f"Hue {h:.1f}° (rujukan R6 sekitar 87,5°)."
    return label, kode, ket, jarak


def klasifikasi_tomat(st, kekerasan):
    a = st["a"]
    jarak = min(abs(a - b) for b in TOMAT_BATAS_A)
    if kekerasan == "Lunak / berair":
        return "Sangat matang / lewat matang", "lunak", "Dipilih karena buah terasa lunak/berair; periksa busuk.", 99.0
    if a < TOMAT_BATAS_A[0]:
        return "Mentah", "hijau-breaker", f"a* = {a:.1f} (< 0: hijau atau breaker).", jarak
    if a < TOMAT_BATAS_A[1]:
        return "Menuju matang", "turning", f"a* = {a:.1f} (0-10: tahap turning).", jarak
    if a < TOMAT_BATAS_A[2]:
        return "Menuju matang", "pink", f"a* = {a:.1f} (10-20: tahap pink, hampir matang).", jarak
    return "Matang optimal", "light red-red", f"a* = {a:.1f} (> 20: light red hingga merah).", jarak


def analisis_buah(img, jenis, pakai_ref=True, kekerasan="Keras"):
    """jenis: 'pisang' atau 'tomat'."""
    r = proses_foto(img, pakai_ref, mode="segmentasi")
    if r["gagal"]:
        return {"gagal": r["gagal"]}
    st = r["stat"]
    bercak = fraksi_bercak(st["px"]) if jenis == "pisang" else None
    if jenis == "pisang":
        label, kode, ket, jarak = klasifikasi_pisang(st, bercak, kekerasan)
        batas_dekat = jarak < 1.5
    else:
        label, kode, ket, jarak = klasifikasi_tomat(st, kekerasan)
        batas_dekat = jarak < 2.0
    peringatan = list(r["peringatan"])
    if batas_dekat and kekerasan != "Lunak / berair":
        peringatan.append("Nilai dekat batas antar-kelompok; hasil bisa bergeser kelompok.")
    keyakinan = "Rendah" if peringatan else "Cukup"
    metrik = [("L* (kecerahan)", f"{st['L']:.1f}"), ("a* (merah-hijau)", f"{st['a']:.1f}"),
              ("b* (kuning-biru)", f"{st['b']:.1f}"), ("h* (sudut hue)", f"{st['h']:.1f}°")]
    if bercak is not None:
        metrik.append(("Bercak cokelat", f"{bercak*100:.1f} %"))
    return {"gagal": None, "label": label, "kode": kode, "keterangan": ket, "saran": SARAN_BUAH[label],
            "metrik": metrik, "peringatan": peringatan, "keyakinan": keyakinan,
            "overlay": r["overlay"], "metode": r["metode"], "stat": st, "bercak": bercak}


# =============================================================================
# IKAN
# =============================================================================
def estimasi_skor_insang(st):
    a, h = st["a"], st["h"]
    for a_min, h_maks, skor in INSANG_ATURAN:
        if a >= a_min and h <= h_maks:
            return skor
    return 1


def estimasi_skor_mata(lab, mask):
    p5 = float(np.percentile(lab[mask][:, 0], 5))
    for p_maks, skor in MATA_ATURAN:
        if p5 < p_maks:
            return skor, p5
    return 3, p5


def analisis_ikan_foto(img, bagian, pakai_ref=True):
    """bagian: 'insang' atau 'mata'. Foto dekat; area analisis = kotak tengah foto."""
    r = proses_foto(img, pakai_ref, mode="tengah")
    if r["gagal"]:
        return {"gagal": r["gagal"]}
    st = r["stat"]
    if bagian == "insang":
        skor = estimasi_skor_insang(st)
        metrik = [("a* (kemerahan)", f"{st['a']:.1f}"), ("h* (sudut hue)", f"{st['h']:.1f}°"),
                  ("L*", f"{st['L']:.1f}"), ("Chroma C*", f"{st['C']:.1f}")]
    else:
        skor, p5 = estimasi_skor_mata(r["lab"], r["mask"])
        metrik = [("Kegelapan pupil (P5 L*)", f"{p5:.1f}")]
    return {"gagal": None, "skor": skor, "metrik": metrik, "peringatan": r["peringatan"],
            "overlay": r["overlay"]}


def indeks_opsi(bagian, skor):
    """Indeks opsi SNI dengan skor terdekat (untuk memilih default dropdown)."""
    skors = [s for s, _ in SNI_OPSI[bagian]]
    return int(np.argmin([abs(s - skor) for s in skors]))


def hitung_skor_sni(pilihan):
    """pilihan: dict bagian -> skor (1-9)."""
    nilai = list(pilihan.values())
    rata = float(np.mean(nilai))
    minimum = min(nilai)
    segar = rata >= SNI_BATAS_SEGAR
    catatan = []
    if minimum <= 5:
        catatan.append("Ada parameter bernilai rendah (<= 5). Aturan kehati-hatian aplikasi (bukan dari SNI): "
                       "jangan anggap aman hanya dari rata-rata.")
    return {"rata": rata, "minimum": minimum, "segar": segar, "catatan": catatan}
