"""
simulasi.py
===========
Pembuat gambar sintetis untuk DEMO dan UJI KODE (bukan pembuktian akurasi).

PENTING: warna simulasi dibuat dari nilai rujukan jurnal (hue pisang, a* tomat) ditambah
asumsi L* dan chroma. Karena ambang aplikasi juga berasal dari rujukan yang sama, hasil benar
pada simulasi hanya membuktikan KODE berjalan konsisten, bukan bahwa metode akurat pada foto nyata.
"""
import numpy as np
import cv2

# (L*, chroma, hue h*) -- hue dari jurnal; L* dan chroma [ASUMSI]
PISANG_SIM = {
    "Pisang mentah (R2)":               (68.0, 50.0, 98.7),
    "Pisang menuju matang (R4)":        (72.0, 52.0, 92.7),
    "Pisang matang optimal (R6)":       (76.0, 54.0, 87.5),
    "Pisang sangat matang (R7, bercak)": (66.0, 46.0, 82.0),
}
# (L*, a*, b*) -- L* dari jurnal; a* dipilih di dalam rentang kelas USDA; b* [ASUMSI]
TOMAT_SIM = {
    "Tomat mentah (hijau)":     (65.9, -10.0, 30.0),
    "Tomat breaker":            (59.9, -2.0, 35.0),
    "Tomat turning":            (54.8, 6.0, 35.0),
    "Tomat pink":               (47.9, 15.0, 28.0),
    "Tomat matang (merah)":     (40.5, 30.0, 22.0),
}
# insang: (L*, a*, b*) [ASUMSI] mengikuti deskripsi SNI
INSANG_SIM = {
    "Insang merah cemerlang (skor 9)":      (40.0, 48.0, 28.0),
    "Insang merah muda pudar (skor 7)":     (55.0, 28.0, 17.0),
    "Insang merah kecokelatan (skor 5)":    (38.0, 20.0, 20.0),
    "Insang cokelat, lendir tebal (skor 3)": (32.0, 12.0, 18.0),
}
# mata: gelap pupil (L*) [ASUMSI]
MATA_SIM = {
    "Mata jernih (skor 8-9)":        10.0,
    "Mata agak keruh (skor 7)":      28.0,
    "Mata keruh putih susu (skor 3)": 50.0,
}


def lab_ke_rgb(L, a, b):
    arr = np.array([[[L, a, b]]], dtype=np.float32)
    rgb = cv2.cvtColor(arr, cv2.COLOR_LAB2RGB)[0, 0]
    return np.clip(rgb, 0, 1) * 255.0


def lab_hc(L, C, h):
    return lab_ke_rgb(L, C * np.cos(np.radians(h)), C * np.sin(np.radians(h)))


def _akhir(img, rng, cast, noise, gradien=True):
    h, w = img.shape[:2]
    out = img.astype(np.float64)
    if gradien:
        out *= np.linspace(0.96, 1.04, w)[None, :, None]
    out *= np.array(cast)[None, None, :]
    out += rng.normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _kertas(img, terang=238.0):
    h, w = img.shape[:2]
    img[int(h * 0.03):int(h * 0.20), int(w * 0.03):int(w * 0.25)] = terang


def adegan_objek(warna_rgb, rng, cast=(1, 1, 1), kertas=True, terang_kertas=238.0,
                 noise=3.0, bercak=0, latar=(205, 203, 198), ukuran=480):
    """Objek elips di atas latar polos + kertas putih di pojok kiri atas."""
    img = np.empty((ukuran, ukuran, 3), np.float64)
    img[:] = latar
    cv2.ellipse(img, (int(ukuran * 0.52), int(ukuran * 0.56)), (int(ukuran * 0.30), int(ukuran * 0.20)),
                20, 0, 360, tuple(float(x) for x in warna_rgb), -1)
    if bercak:
        coklat = lab_ke_rgb(33.0, 14.0, 22.0)
        for _ in range(bercak):
            x = int(rng.uniform(0.40, 0.66) * ukuran)
            y = int(rng.uniform(0.50, 0.62) * ukuran)
            cv2.circle(img, (x, y), int(ukuran * rng.uniform(0.012, 0.022)), tuple(float(v) for v in coklat), -1)
    if kertas:
        _kertas(img, terang_kertas)
    return _akhir(img, rng, cast, noise)


def adegan_dekat(warna_rgb, rng, cast=(1, 1, 1), kertas=True, terang_kertas=238.0, noise=3.0, ukuran=480):
    """Foto dekat (insang) memenuhi bingkai."""
    img = np.empty((ukuran, ukuran, 3), np.float64)
    img[:] = warna_rgb
    if kertas:
        _kertas(img, terang_kertas)
    return _akhir(img, rng, cast, noise)


def adegan_mata(L_pupil, rng, cast=(1, 1, 1), kertas=True, terang_kertas=238.0, noise=3.0, ukuran=480):
    img = np.empty((ukuran, ukuran, 3), np.float64)
    img[:] = lab_ke_rgb(72.0, 2.0, 4.0)       # iris keperakan
    pupil = lab_ke_rgb(L_pupil, 0.0, 0.0)
    cv2.circle(img, (ukuran // 2, ukuran // 2), int(ukuran * 0.13), tuple(float(v) for v in pupil), -1)
    if kertas:
        _kertas(img, terang_kertas)
    return _akhir(img, rng, cast, noise)


def buat_buah(nama, rng, **kw):
    if nama in PISANG_SIM:
        L, C, h = PISANG_SIM[nama]
        return adegan_objek(lab_hc(L, C, h), rng, bercak=(14 if "R7" in nama else 0), **kw)
    L, a, b = TOMAT_SIM[nama]
    return adegan_objek(lab_ke_rgb(L, a, b), rng, **kw)
