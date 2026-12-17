##!pip install -q -U ultralytics
# ============================================================
#  Deteksi + tracking shuttlecock di video asli
#  Shuttle: TrackNetV3 + InpaintNet dari shuttle.pt (1 file, dibuat oleh m_gabung_shuttle.py)
#  Gabungan metode:
#   - Good-Badminton : ROI (dari keypoint court, diperpanjang ke atas) + filter ukuran/aspect box
#   - Track_Scoring  : Kalman (prediksi posisi) + gate + re-acquire, conf rendah boleh kalau dekat prediksi
#   - Punya kamu     : peta benda diam + blacklist, reset per ganti kamera, buang outlier,
#                      isi lubang, smoothing, trail pendek berwarna kecepatan
#   - Badminton-VisionAI: TrackNetV3 + InpaintNet (shuttle), ByteTrack (ID pemain konsisten)
#   - Good-Badminton : kecepatan pemain (km/h) dari posisi di lapangan
#  Tambahan: mini top view posisi pemain, tunggal/ganda otomatis per angle,
#            deteksi SMASH (momen pukul + pose overhead + lintasan cepat) -> zoom ke pemain + teks kecepatan.
#  Deteksi disimpan ke cache, jadi kalau cuma ganti setting tracking/trail, jalan ulang cepat.
# ============================================================
import os, re, json, glob, time, shutil, subprocess, warnings
from datetime import datetime, timezone, timedelta
import numpy as np, cv2, pandas as pd
from scipy.signal import savgol_filter
from google.colab import drive
from IPython.display import Image, display
from ultralytics import YOLO
warnings.filterwarnings("ignore", category=RuntimeWarning)

drive.mount('/content/drive')
BASE = "/content/drive/MyDrive/NEW_TRAIN"

# ===== PENGATURAN =====
VIDEO_PATH    = f"{BASE}/video_broadcast/testing.mp4"
COURT_MODEL   = f"{BASE}/court_key_dete/models/v4-best.pt"
SHUTTLE_PT    = f"{BASE}/shuttlecock_dete_train/models/shuttle.pt"   # TrackNet + InpaintNet + model.py dalam 1 file
RUN_NAME      = "smash"                # nama output, ditambah jam supaya tidak menimpa
OUT_ROOT      = f"{BASE}/output"         # semua hasil: output/<nama_video>/<RUN_NAME>__<jam>/
CACHE_DIR     = f"{BASE}/shuttlecock_dete_train/cache_deteksi"

# Lapangan
COURT_CONF    = 0.5
KPT_CONF      = 0.5
COURT_IMGSZ   = 960
COURT_STRIDE  = 3         # court dideteksi tiap 3 frame (kamera broadcast diam, cukup). 1 = tiap frame
RATA          = "median"
HIST_CUT      = 0.6       # korelasi warna antar frame < ini = ganti kamera
CUT_FRAC      = 0.03
STATIC_FRAC   = 0.008
WIN_GERAK     = 15
MIN_DET       = 5
SHOW_COURT    = False     # True = gambar titik keypoint court (untuk cek), nomor titik + label angle hanya saat DEBUG
REFINE_COURT  = True      # rapikan 30 titik pakai homography (ukuran asli lapangan), titik yang meleset ditarik ke posisi benar
RANSAC_PX     = 0.004     # titik yang meleset > 0.4% lebar frame dari lapangan ideal = outlier, tidak ikut menghitung
MIN_INLIER    = 8         # minimal titik bagus untuk homography, kalau kurang titik asli dipakai

# Deteksi shuttle (TrackNetV3)
TN_BATCH      = 16        # turunkan ke 8 kalau GPU out of memory
TN_THRESH     = 0.5       # heatmap > ini = shuttle (sama dengan TrackNetV3)
TN_ENSEMBLE   = True      # tiap frame dirata-rata dari beberapa jendela frame (mode 'weight' TrackNetV3, lebih akurat)
TN_TOP        = 3         # maks kandidat per frame dari heatmap, tracking Kalman yang memilih
TN_BG_N       = 120       # jumlah frame untuk background median, dihitung per angle kamera
PAKAI_INPAINT = True      # InpaintNet: isi lubang lintasan (shuttle ketutup pemain / blur)
INPAINT_MAX_DTK = 1.0     # lubang lebih panjang dari ini (detik) tidak diisi

# [Good-Badminton] ROI + ukuran box
ROI_UP        = 1.2       # ROI diperpanjang ke atas = ROI_UP x tinggi court di layar (shuttle terbang tinggi)
ROI_PAD_X     = 0.10      # ROI dilebarkan 10% ke samping
ROI_PAD_Y     = 0.06      # dan 6% ke atas/bawah
ROI_FALLBACK  = (0.02, 0.0, 0.98, 1.0)   # kalau court tidak terdeteksi: kotak (x1,y1,x2,y2) fraksi frame
MIN_BOX       = 0.002     # sisi box terpendek >= 0.2% lebar frame
MAX_BOX       = 0.035     # sisi box terpanjang <= 3.5% lebar frame
ASPECT_MAX    = 8.0       # panjang/lebar box maks (shuttle blur bisa memanjang)

# [Track_Scoring] Kalman + gate + re-acquire
ACQ_CONF      = 0.30      # mulai track baru butuh conf >= ini
TRACK_CONF    = 0.15      # selama track jalan, conf >= ini diterima kalau dekat prediksi
GATE_FRAC     = 0.04      # radius gate dari posisi prediksi (fraksi lebar frame)
MAX_JUMP      = 0.06      # atau dekat posisi terakhir: maks 6% lebar frame per frame
CONF_BONUS    = 0.3       # makin besar, conf makin diutamakan dibanding jarak
MAX_MISS      = 8         # hilang > 8 frame = track selesai
SWITCH_MISS   = 3         # sudah hilang >= 3 frame dan ada deteksi kuat di tempat lain = pindah track
SWITCH_CONF   = 0.55
MIN_TRACK     = 3         # track dengan deteksi < 3 dibuang (FP sekali muncul)

# [Punya kamu] benda diam
STATIC_CELL   = 0.008     # ukuran sel peta benda diam (fraksi lebar frame)
STATIC_MAP_FRAC = 0.15    # sel yang ada deteksi di >= 15% frame satu angle = benda diam
STATIC_MAP_MIN  = 20      # minimal 20 frame
STATIC_PX     = 0.006
STATIC_N      = 12
BLACK_R       = 0.015

# [Punya kamu] smoothing
OUTLIER_FRAC  = 0.04      # titik yang menyimpang > 4% lebar frame dari median tetangganya dibuang
MAX_GAP       = 6
SMOOTH_WIN    = 7

# Trail (gaya pendek yang kamu suka)
TRAIL_STYLE   = "pendek"  # "pendek" atau "panjang"
TRAIL_PENDEK  = 1
TRAIL_LEN     = 25
TRAIL_FADE_POW = 1.6
SPEED_COLOR   = True
MAX_SPEED_FRAC = 0.03
SHOW_HEAD     = False

DEBUG         = False     # True = gambar ROI (hijau tipis) + kandidat yang ditolak (abu-abu) untuk tuning

# Pemain + mini top view
PERSON_MODEL  = "yolo26m-pose.pt"   # model POSE (17 titik tubuh): perlu untuk tahu tangan di atas kepala saat smash
PERSON_CADANGAN = "yolo11m-pose.pt" # dipakai kalau model di atas gagal dimuat
PERSON_IMGSZ  = 1280      # resolusi tinggi supaya pemain jauh (kecil di layar) tetap terdeteksi
PERSON_CONF   = 0.30
PERSON_STRIDE = 2         # deteksi pemain tiap 2 frame (25 fps), frame di antaranya diinterpolasi
PEMAIN_PER_SISI = "auto"  # "auto" = ditentukan per angle (video kompilasi tunggal + ganda aman), 1 = tunggal, 2 = ganda
GANDA_FRAC    = 0.4       # angle dianggap ganda kalau >= 40% frame-nya ada 2 orang di DALAM lapangan di satu sisi
BATAS_X_M     = 1.2       # orang dihitung pemain kalau kakinya maks 1.2 m di luar sideline (wasit/hakim garis tidak masuk)
BATAS_Y_M     = 2.5       # dan maks 2.5 m di belakang baseline
GATE_PEMAIN_M = 1.5       # pemain di frame berikutnya harus dalam 1.5 m (+ kecepatan lari maks) dari posisi terakhir
MAX_GAP_PEMAIN = 8        # pemain hilang <= 8 frame (25 fps) diisi interpolasi
PEMAIN_VISUAL = "elips"   # "elips" = lingkaran di bawah kaki, "kotak", "keduanya", "" = tidak digambar
PAKAI_BYTETRACK = True    # [Badminton-VisionAI] ID pemain konsisten, penting di ganda saat pemain bersilangan
SHOW_SPEED    = True      # [Good-Badminton] kecepatan pemain (km/h) di atas kotak
MAX_SPEED_KMH = 30.0      # lebih cepat dari ini = salah deteksi, tidak ditampilkan
MINIMAP       = True
MINIMAP_POS   = "kanan_atas"   # kanan_atas, kiri_atas, kanan_bawah, kiri_bawah
MINIMAP_TINGGI = 0.28     # tinggi minimap = 28% tinggi video

# Smash: zoom ke pemain + teks kecepatan
DETEKSI_SMASH = True
SMASH_MIN_KMH = 60.0      # kecepatan rata-rata minimal (pukul -> jatuh / dikembalikan / titik terakhir) untuk dihitung smash
SMASH_MAX_DTK = 1.0       # waktu terbang maksimal smash (detik)
SMASH_MAX_JARAK_M = 16.0  # jarak pukul -> akhir lebih dari ini tidak mungkin (lapangan 13.4 m) = salah ukur, dibuang
SMASH_MIN_TERBANG_DTK = 0.24   # lebih cepat dari ini (6 frame di 25 fps) = titik akhir salah (benda diam / deteksi nyangkut)
SMASH_MAX_KMH = 200.0     # rata-rata di atas ini tidak masuk akal (smash tercepat pun melambat drastis) = salah ukur
TINGGI_PUKUL_M = 2.6      # perkiraan tinggi shuttle saat smash (pemain lompat + panjang raket)
TINGGI_TERIMA_M = 0.8     # perkiraan tinggi shuttle saat dikembalikan lawan
ZOOM_SMASH    = True
ZOOM_MAX      = 1.25      # zoom maksimal (1.25 = 25%), jangan terlalu besar supaya gambar tidak pecah
ZOOM_PRE_DTK  = 1.2       # zoom mulai 1.2 detik sebelum kontak raket
ZOOM_PENUH_DTK = 0.35     # zoom sudah penuh 0.35 detik sebelum kontak (pemain sudah dekat saat memukul)
ZOOM_TAHAN_DTK = 0.8      # zoom ditahan 0.8 detik setelah kontak, lalu kembali normal
TEKS_DTK      = 2.2       # lama teks SMASH tampil (detik)
LOMPAT_SEBELUM_DTK = 1.5  # di smash.json: tombol timestamp di website melompat ke 1.5 dtk sebelum kontak raket

# Tampilan tulisan
FONT_URL      = "https://github.com/google/fonts/raw/main/ofl/barlowcondensed/BarlowCondensed-ExtraBoldItalic.ttf"
FONT_URL_2    = "https://github.com/google/fonts/raw/main/ofl/barlowcondensed/BarlowCondensed-SemiBold.ttf"
WARNA_AKSEN   = (255, 196, 0)     # RGB kuning-emas untuk kata SMASH + garis aksen
WARNA_PANEL   = (14, 18, 28)      # RGB panel gelap di belakang tulisan

# Kecepatan
BATCH         = 16        # frame per batch saat deteksi court + pemain (T4 aman di 16, turunkan ke 8 kalau out of memory)
PAKAI_TRT     = False     # True = export model court ke TensorRT FP16 sekali (5-10 menit, disimpan di Drive), ~2x lebih cepat
PAKAI_NVENC   = True      # encode video pakai GPU kalau tersedia, kalau tidak otomatis libx264
SHOW_SAMPLE   = True      # tampilkan frame contoh di output cell
# ======================

for p in [VIDEO_PATH, COURT_MODEL, SHUTTLE_PT]:
    assert os.path.exists(p), f"Tidak ditemukan: {p}" + (" (jalankan m_gabung_shuttle.py dulu)" if p == SHUTTLE_PT else "")

court = YOLO(COURT_MODEL)
try:
    NK = int(court.model.yaml["kpt_shape"][0])
except Exception:
    NK = 30
try:
    person = YOLO(PERSON_MODEL)
except Exception as ex:
    print(f"{PERSON_MODEL} gagal dimuat ({ex}), pakai {PERSON_CADANGAN}")
    PERSON_MODEL = PERSON_CADANGAN
    person = YOLO(PERSON_MODEL)

if PAKAI_TRT:
    import torch
    GPU = re.sub(r"\W", "", torch.cuda.get_device_name(0))[-6:]
    def ke_engine(path, imgsz, task):
        eng = f"{os.path.splitext(path)[0]}_img{imgsz}_b{BATCH}_{GPU}.engine"
        if not os.path.exists(eng):
            print("Export TensorRT (sekali saja, disimpan):", os.path.basename(eng))
            m = YOLO(path)
            try:
                out = m.export(format="engine", imgsz=imgsz, quantize=16, dynamic=True, batch=BATCH, verbose=False)
            except Exception:
                out = m.export(format="engine", imgsz=imgsz, half=True, dynamic=True, batch=BATCH, verbose=False)
            shutil.move(out, eng)
        return YOLO(eng, task=task)
    try:
        court = ke_engine(COURT_MODEL, COURT_IMGSZ, "pose")
        print("Pakai TensorRT FP16")
    except Exception as ex:
        print("TensorRT gagal, lanjut pakai .pt biasa:", ex)
        PAKAI_TRT = False
        court = YOLO(COURT_MODEL)

STEM = os.path.splitext(os.path.basename(VIDEO_PATH))[0].replace(" ", "_")
STAMP = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M")
RUN = f"tracknet_{RUN_NAME}__{STAMP}"
OUT_DRIVE = f"{OUT_ROOT}/{STEM}/{RUN}"
VIDEO_OUT = f"{STEM}__{RUN}.mp4"
TMP = "/content/out_shuttle"
OUT = f"{TMP}/{RUN}"
os.makedirs(OUT, exist_ok=True)

VIDEO = "/content/video_baru.mp4"
shutil.copy(VIDEO_PATH, VIDEO)
cap = cv2.VideoCapture(VIDEO)
assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0, "Video tidak bisa dibuka"
W, H, FPS = int(cap.get(3)), int(cap.get(4)), cap.get(5)
cap.release()
SC = W / 1920

# Semua setting di atas ditulis untuk video 25 fps. Di fps lain, setting berbasis frame
# dikonversi supaya artinya tetap sama dalam DETIK (50 fps: gerak per frame setengahnya, jumlah frame 2x).
FPS_REF = 25.0
kf_ = max(0.5, FPS / FPS_REF)
def _n(v):
    return max(1, int(round(v * kf_)))
STATIC_N, MAX_GAP, MAX_MISS, SWITCH_MISS = _n(STATIC_N), _n(MAX_GAP), _n(MAX_MISS), _n(SWITCH_MISS)
MIN_TRACK, TRAIL_PENDEK, TRAIL_LEN = _n(MIN_TRACK), _n(TRAIL_PENDEK), _n(TRAIL_LEN)
SMOOTH_WIN = _n(SMOOTH_WIN) | 1
PERSON_STRIDE, MAX_GAP_PEMAIN = _n(PERSON_STRIDE), _n(MAX_GAP_PEMAIN)
STATIC_PX, MAX_JUMP, MAX_SPEED_FRAC = STATIC_PX / kf_, MAX_JUMP / kf_, MAX_SPEED_FRAC / kf_
print(f"Video  : {W}x{H} | {FPS:.1f} fps | setting frame dikali {kf_:.2f} "
      f"(STATIC_N {STATIC_N}, MAX_GAP {MAX_GAP}, MAX_MISS {MAX_MISS}, TRAIL_PENDEK {TRAIL_PENDEK}, SMOOTH_WIN {SMOOTH_WIN})")
print(f"Shuttle: {os.path.basename(SHUTTLE_PT)} (TrackNetV3) | ensemble {TN_ENSEMBLE} | inpaint {PAKAI_INPAINT}")
print(f"Court  : {os.path.basename(COURT_MODEL)} | imgsz {COURT_IMGSZ} | {NK} keypoint")
print(f"Pemain : {PERSON_MODEL} | imgsz {PERSON_IMGSZ} | tiap {PERSON_STRIDE} frame | {PEMAIN_PER_SISI} per sisi (per angle)")
print(f"Output : {OUT_DRIVE}/{VIDEO_OUT}")

# ---------- FUNGSI ----------
from PIL import Image as PImage, ImageDraw, ImageFont
import urllib.request

def siapkan_font(url, nama):
    """Font disimpan di Drive (NEW_TRAIN/fonts) supaya cukup download sekali. Gagal -> DejaVu Sans Bold bawaan matplotlib."""
    lok = f"/content/fonts/{nama}"; drv = f"{BASE}/fonts/{nama}"
    os.makedirs("/content/fonts", exist_ok=True)
    try:
        if not os.path.exists(lok):
            if os.path.exists(drv):
                shutil.copy(drv, lok)
            else:
                urllib.request.urlretrieve(url, lok)
                os.makedirs(os.path.dirname(drv), exist_ok=True); shutil.copy(lok, drv)
        ImageFont.truetype(lok, 20)
        return lok
    except Exception as ex:
        import matplotlib
        print(f"Font {nama} gagal ({ex}), pakai DejaVu Sans Bold")
        return os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf")

_FONT = {}
def font(path, sz):
    k = (path, int(sz))
    if k not in _FONT:
        _FONT[k] = ImageFont.truetype(path, int(sz))
    return _FONT[k]

def tempel_rgba(f, img, x0, y0, alpha=1.0):
    """Tempel gambar RGBA (PIL) ke frame BGR di (x0, y0), terpotong otomatis di tepi frame."""
    a = np.asarray(img, np.float32)
    h, w = a.shape[:2]
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(f.shape[1], x0 + w), min(f.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return f
    sub = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    al = sub[..., 3:4] / 255.0 * alpha
    roi = f[Y0:Y1, X0:X1].astype(np.float32)
    f[Y0:Y1, X0:X1] = (roi * (1 - al) + sub[..., 2::-1] * al).astype(np.uint8)
    return f

def pil_label(txt, fpath, sz, warna, panel=None, pad=(10, 5), radius=None, garis=None):
    """Label: teks di atas panel bulat (opsional) + garis aksen bawah. Kembali gambar RGBA."""
    fn = font(fpath, sz)
    l, t, r, b = fn.getbbox(txt)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    img = PImage.new("RGBA", (w, h + (garis[1] if garis else 0)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if panel is not None:
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius if radius is not None else h // 3, fill=panel)
    if garis:
        d.rectangle([0, h, w - 1, h + garis[1] - 1], fill=garis[0])
    d.text((pad[0] - l, pad[1] - t), txt, font=fn, fill=warna)
    return img

LOKAL = "/content/cache_lokal"                         # salinan cache di runtime: tetap ada walau Drive bermasalah

def simpan_cache(tmp, dest):
    """Simpan cache ke Drive + salinan lokal, lalu cek ukurannya di Drive sama (tulisan ke Drive kadang hilang)."""
    os.makedirs(LOKAL, exist_ok=True)
    shutil.copy(tmp, f"{LOKAL}/{os.path.basename(dest)}")
    for coba in range(3):
        try:
            lewat_drive(os.makedirs, os.path.dirname(dest), exist_ok=True)
            lewat_drive(shutil.copy, tmp, dest)
            if lewat_drive(os.path.getsize, dest) == os.path.getsize(tmp):
                return
        except OSError as ex:
            print("Simpan cache ke Drive gagal, coba lagi:", ex)
    print("PERINGATAN: cache tidak tersimpan ke Drive (hanya lokal, hilang kalau runtime direset):", dest)

def cari_cache(dest):
    """Pakai salinan lokal kalau ada, kalau tidak dari Drive. None = belum ada."""
    lok = f"{LOKAL}/{os.path.basename(dest)}"
    if os.path.exists(lok):
        return lok
    return dest if lewat_drive(os.path.exists, dest) else None

def lewat_drive(fn, *a, **k):
    """Google Drive kadang terputus ([Errno 107] Transport endpoint is not connected): mount ulang lalu coba lagi."""
    for coba in range(3):
        try:
            return fn(*a, **k)
        except OSError as ex:
            if ex.errno != 107 or coba == 2:
                raise
            print("Google Drive terputus, mount ulang lalu coba lagi...")
            drive.mount("/content/drive", force_remount=True)

def hist_hs(f):
    small = cv2.resize(f, (160, max(1, int(160 * f.shape[0] / f.shape[1]))))
    h = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()

def segmen_court(K, cut_hist):
    K = K.copy(); N = len(K); lim = CUT_FRAC * W
    segh = np.cumsum(np.isin(np.arange(N), cut_hist))
    cuts = set(int(c) for c in cut_hist)
    valid = [t for t in range(N) if not np.isnan(K[t, :, 0]).all()]
    prev = None
    for n, t in enumerate(valid):
        if prev is None or segh[t] != segh[prev]:
            prev = t; continue
        d = np.nanmedian(np.linalg.norm(K[t] - K[prev], axis=1))
        if np.isnan(d) or d <= lim:
            prev = t; continue
        nxt = [u for u in valid[n + 1:n + 6] if segh[u] == segh[t]]
        if nxt and np.nanmedian(np.linalg.norm(K[nxt[0]] - K[t], axis=1)) <= lim:
            cuts.add(t); prev = t
        else:
            K[t] = np.nan
    starts = sorted({0} | cuts)
    return K, list(zip(starts, starts[1:] + [N]))

def ratakan(K, segs):
    agg = np.nanmedian if RATA == "median" else np.nanmean
    F = np.full_like(K, np.nan); info = []
    for s, e in segs:
        blk = K[s:e]
        ndet = int((~np.isnan(blk[:, :, 0])).any(1).sum())
        if ndet < MIN_DET:
            info.append((s, e, ndet, "tanpa lapangan")); continue
        m = agg(blk, axis=0)
        per_frame = np.nanmedian(np.linalg.norm(blk - m, axis=2), axis=1)
        if np.nanpercentile(per_frame, 90) < STATIC_FRAC * W:
            F[s:e] = m; mode = "diam"
        else:
            h = WIN_GERAK // 2
            for t in range(s, e):
                F[t] = agg(K[max(s, t - h):min(e, t + h + 1)], axis=0)
            mode = "bergerak"
        info.append((s, e, ndet, mode))
    return F, info

# Lapangan ideal (meter) per nomor keypoint. Susunannya dibaca dari court_layout.json
# (dibuat otomatis oleh e_diagnosa_court.py dari label dataset), bukan ditebak.
LAYOUT_JSON = f"{BASE}/court_key_dete/models/court_layout.json"
COURT_M = np.array(json.load(open(LAYOUT_JSON))["court_m"], np.float32) if os.path.exists(LAYOUT_JSON) else None
if REFINE_COURT and COURT_M is None:
    print("REFINE_COURT dimatikan: court_layout.json belum ada (jalankan e_diagnosa_court.py dulu)")
    REFINE_COURT = False

def refine_court(F):
    """Hitung homography lapangan ideal -> gambar per frame (RANSAC), lalu proyeksikan ulang ke-30 titik."""
    G = F.copy(); HS = np.full((len(F), 3, 3), np.nan)
    geser = np.full((len(F), len(COURT_M)), np.nan)    # seberapa jauh tiap titik dipindah (px), untuk diagnosa
    memo = {}
    n_ok = 0
    for t in range(len(F)):
        pts = F[t]
        ok = ~np.isnan(pts[:, 0])
        if COURT_M is None or ok.sum() < MIN_INLIER or len(pts) != len(COURT_M):
            continue
        key = pts.tobytes()
        if key not in memo:
            Hm, inl = cv2.findHomography(COURT_M[ok], pts[ok].astype(np.float32), cv2.RANSAC, RANSAC_PX * W)
            if Hm is None or inl is None or int(inl.sum()) < MIN_INLIER:
                memo[key] = None
            else:
                Hm, _ = cv2.findHomography(COURT_M[ok][inl.ravel() == 1], pts[ok][inl.ravel() == 1].astype(np.float32), 0)
                memo[key] = (Hm, cv2.perspectiveTransform(COURT_M[None], Hm)[0].astype(float)) if Hm is not None else None
        r = memo[key]
        if r is None:
            continue
        HS[t], G[t] = r
        geser[t, ok] = np.linalg.norm(G[t, ok] - pts[ok], axis=1)
        n_ok += 1
    return G, HS, geser, n_ok

def buat_roi(pts):
    """[Good-Badminton] ROI dari keypoint court, diperpanjang ke atas karena shuttle terbang di atas lapangan."""
    v = pts[~np.isnan(pts[:, 0])]
    if len(v) < 4:
        x1, y1, x2, y2 = ROI_FALLBACK
        return np.array([[x1 * W, y1 * H], [x2 * W, y1 * H], [x2 * W, y2 * H], [x1 * W, y2 * H]], np.float32)
    ch = v[:, 1].max() - v[:, 1].min()
    semua = np.vstack([v, v - [0, ROI_UP * ch]])
    hull = cv2.convexHull(semua.astype(np.float32)).reshape(-1, 2)
    c = hull.mean(0)
    return (c + (hull - c) * [1 + ROI_PAD_X, 1 + ROI_PAD_Y]).astype(np.float32)

def di_roi(roi, xy):
    return np.array([cv2.pointPolygonTest(roi, (float(x), float(y)), False) >= 0 for x, y in xy], bool)

def ukuran_ok(wh):
    """[Good-Badminton] buang box yang terlalu kecil, terlalu besar, atau terlalu memanjang."""
    lo, hi = wh.min(1), wh.max(1)
    return (lo >= MIN_BOX * W) & (hi <= MAX_BOX * W) & (hi / np.maximum(lo, 1e-6) <= ASPECT_MAX)

def peta_diam(cand, segs):
    """[Punya kamu] sel yang hampir selalu ada deteksi dalam satu angle = benda diam (ornamen, logo, lampu)."""
    cell = max(4.0, STATIC_CELL * W)
    diam = {}
    for n, (s, e) in enumerate(segs):
        cnt = {}
        for t in range(s, e):
            if len(cand[t]):
                for key in {(int(x // cell), int(y // cell)) for x, y in cand[t][:, :2]}:
                    cnt[key] = cnt.get(key, 0) + 1
        thr = max(STATIC_MAP_MIN, STATIC_MAP_FRAC * (e - s))
        diam[n] = {k for k, v in cnt.items() if v >= thr}
    return diam, cell

def kena_diam(xy, cells, cell):
    if not cells:
        return np.zeros(len(xy), bool)
    out = []
    for x, y in xy:
        cx, cy = int(x // cell), int(y // cell)
        out.append(any((cx + a, cy + b) in cells for a in (-1, 0, 1) for b in (-1, 0, 1)))
    return np.array(out, bool)

FM = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
HM = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

class KF:
    """[Track_Scoring] Kalman kecepatan konstan: tebak posisi shuttle di frame berikutnya."""
    def __init__(s, z):
        s.x = np.array([z[0], z[1], 0, 0], float)
        s.P = np.diag([25, 25, 400, 400]) * SC ** 2
        s.Q = np.diag([4, 4, 64, 64]) * SC ** 2
        s.R = np.diag([9, 9]) * SC ** 2
    def predict(s):
        s.x = FM @ s.x; s.P = FM @ s.P @ FM.T + s.Q
        return s.x[:2]
    def update(s, z):
        y = z - HM @ s.x
        S = HM @ s.P @ HM.T + s.R
        Kg = s.P @ HM.T @ np.linalg.inv(S)
        s.x = s.x + Kg @ y
        s.P = (np.eye(4) - Kg @ HM) @ s.P
    def speed(s):
        return float(np.hypot(s.x[2], s.x[3]))

def lacak(cand, N, cut_set):
    """Tracking per frame. Mulai track butuh conf tinggi, lanjut track boleh conf rendah asal dekat prediksi."""
    P = np.full((N, 2), np.nan); CF = np.zeros(N); TID = -np.ones(N, int)
    kf, miss, cur, ntid = None, 0, -1, 0
    last, last_i, black, diam = None, -10**9, [], 0
    st = dict(gate=0, diam=0, ganti_track=0, blacklist=0)
    for i in range(N):
        if i in cut_set:
            kf, black, diam, last_i = None, [], 0, -10**9
        c = cand[i]
        if black and len(c):
            jauh = np.linalg.norm(c[:, None, :2] - np.array(black)[None], axis=2).min(1) > BLACK_R * W
            st["blacklist"] += int((~jauh).sum()); c = c[jauh]
        pred = kf.predict() if kf is not None else None
        j, baru = None, False
        if kf is not None and len(c):
            ok = c[:, 4] >= TRACK_CONF
            gate = GATE_FRAC * W * (1 + 0.5 * miss) + 0.5 * kf.speed()
            jump = MAX_JUMP * W * max(1, i - last_i)
            score = np.minimum(np.linalg.norm(c[:, :2] - pred, axis=1) / gate,
                               np.linalg.norm(c[:, :2] - last, axis=1) / jump)
            valid = ok & (score <= 1)
            if valid.any():
                j = int(np.argmin(np.where(valid, score - CONF_BONUS * c[:, 4], np.inf)))
            else:
                st["gate"] += int(ok.sum())
        if j is None and len(c) and c[:, 4].max() >= ACQ_CONF:
            if kf is None or (miss >= SWITCH_MISS and c[:, 4].max() >= SWITCH_CONF):
                if kf is not None:
                    st["ganti_track"] += 1
                j = int(c[:, 4].argmax()); baru = True
                kf = KF(c[j, :2]); ntid += 1; cur = ntid; diam = 0
        if j is not None:
            z = c[j, :2].astype(float)
            if not baru:
                kf.update(z)
                diam = diam + 1 if i - last_i == 1 and np.linalg.norm(z - last) < STATIC_PX * W else 0
            P[i], CF[i], TID[i] = z, c[j, 4], cur
            last, last_i, miss = z, i, 0
            if diam >= STATIC_N:                     # nyangkut di benda diam: buang, blacklist, lepas track
                lo = max(0, i - STATIC_N)
                m = TID[lo:i + 1] == cur
                P[lo:i + 1][m] = np.nan; CF[lo:i + 1][m] = 0; TID[lo:i + 1][m] = -1
                black.append(z); st["diam"] += 1
                kf, diam, last_i = None, 0, -10**9
        elif kf is not None:
            miss += 1
            if miss > MAX_MISS:
                kf = None
    # track pendek = FP yang muncul sekali-dua kali
    ids, cnt = np.unique(TID[TID >= 0], return_counts=True)
    pendek = ids[cnt < MIN_TRACK]
    m = np.isin(TID, pendek)
    st["track_pendek"] = int(len(pendek)); st["titik_track_pendek"] = int(m.sum())
    P[m] = np.nan; CF[m] = 0; TID[m] = -1
    st["jumlah_track"] = int(len(ids) - len(pendek))
    return P, CF, TID, st

def buang_outlier(P, s, e):
    """Buang titik yang melenceng dari tetangganya. Pembanding: median tetangga DAN tebakan gerak lurus dari titik
    terdekat. Titik baru dibuang kalau jauh dari keduanya, supaya ujung lintasan cepat (smash yang videonya
    terpotong) tidak ikut terbuang: di ujung lintasan tetangganya cuma di satu sisi, jadi mediannya tertinggal."""
    Q = P.copy(); n = 0
    for t in range(s, e):
        if np.isnan(P[t, 0]):
            continue
        sb = [u for u in range(max(s, t - 3), t) if not np.isnan(P[u, 0])]
        sa = [u for u in range(t + 1, min(e, t + 4)) if not np.isnan(P[u, 0])]
        if len(sb) + len(sa) < 2:
            continue
        ref = [np.median(P[sb + sa], 0)]
        if sb and sa:                                  # interpolasi antara titik terdekat sebelum dan sesudah
            a, b = sb[-1], sa[0]
            ref.append(P[a] + (P[b] - P[a]) * (t - a) / (b - a))
        elif len(sb) >= 2 or len(sa) >= 2:             # ujung lintasan: lanjutkan gerak lurus 2 titik terdekat
            a, b = (sb[-2], sb[-1]) if len(sb) >= 2 else (sa[1], sa[0])
            ref.append(P[b] + (P[b] - P[a]) * (t - b) / (b - a))
        if min(np.linalg.norm(P[t] - r) for r in ref) > OUTLIER_FRAC * W:
            Q[t] = np.nan; n += 1
    return Q, n

def isi_lubang(P, max_gap):
    Q = P.copy()
    idx = np.flatnonzero(~np.isnan(P[:, 0]))
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1 and np.linalg.norm(P[b] - P[a]) <= MAX_JUMP * W * (b - a):
            t = ((np.arange(a + 1, b) - a) / (b - a))[:, None]
            Q[a + 1:b] = P[a] + (P[b] - P[a]) * t
    return Q

def haluskan(Q, win):
    S = Q.copy()
    valid = ~np.isnan(Q[:, 0])
    e = np.diff(np.r_[0, valid.astype(int), 0])
    for s, t in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)):
        n = t - s
        if n >= 5:
            w = min(win, n if n % 2 else n - 1)
            S[s:t] = savgol_filter(Q[s:t], w, 2, axis=0)
    return S

def catmull(pts, k=6):
    if len(pts) < 3:
        return pts
    p = np.vstack([pts[0], pts, pts[-1]])
    t = np.linspace(0, 1, k, endpoint=False)[:, None]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1:])
    return np.vstack(out)

TH = max(2, W // 400)

def speed_color(v, vmax):
    t = float(np.clip(v / max(vmax, 1e-6), 0, 1))
    c0, c1, c2 = np.array([255, 220, 60]), np.array([0, 230, 255]), np.array([40, 40, 255])
    c = c0 + (c1 - c0) * (t / 0.5) if t < 0.5 else c1 + (c2 - c1) * ((t - 0.5) / 0.5)
    return tuple(int(x) for x in c)

def gambar_trail(f, S, i, s0):
    pendek = TRAIL_STYLE == "pendek"
    a0 = max(s0, i - (TRAIL_PENDEK if pendek else TRAIL_LEN - 1))
    seg = S[a0:i + 1]
    valid = ~np.isnan(seg[:, 0])
    if valid.sum() >= 2:
        pts = seg[valid]
        m = 12 + TH * 3
        x1, x2 = max(0, int(pts[:, 0].min()) - m), min(W, int(pts[:, 0].max()) + m)
        y1, y2 = max(0, int(pts[:, 1].min()) - m), min(H, int(pts[:, 1].max()) + m)
        if x2 > x1 and y2 > y1:
            region = f[y1:y2, x1:x2]
            overlay = region.copy()
            off = np.array([x1, y1], float)
            k = 1 if pendek else 6
            e = np.diff(np.r_[0, valid.astype(int), 0])
            for s, t in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)):
                d = seg[s:t] if pendek else catmull(seg[s:t], k=k)
                for j in range(len(d) - 1):
                    umur = i - (a0 + s + (j + 1) / k)
                    a = 1.0 if pendek else float(np.clip(1 - umur / (TRAIL_LEN - 1), 0, 1)) ** TRAIL_FADE_POW
                    if a <= 0.02:
                        continue
                    fr = min(i, a0 + s + int(np.ceil((j + 1) / k)))
                    col = speed_color(SPD[fr], MAX_SPEED_FRAC * W) if SPEED_COLOR else (60, 220, 255)
                    th = 1 + int(round(TH * 0.8 * a))
                    layer = overlay.copy()
                    cv2.line(layer, tuple(np.round(d[j] - off).astype(int)), tuple(np.round(d[j + 1] - off).astype(int)),
                             col, th, cv2.LINE_AA)
                    cv2.addWeighted(layer, a, overlay, 1 - a, 0, overlay)
            f[y1:y2, x1:x2] = overlay
    if SHOW_HEAD and not np.isnan(S[i, 0]):
        cv2.circle(f, tuple(np.round(S[i]).astype(int)), TH * 3, (0, 220, 255), TH, cv2.LINE_AA)
    return f

def gambar_court(f, pts, label):
    if SHOW_COURT or DEBUG:
        for idx, (x, y) in enumerate(pts):
            if np.isnan(x):
                continue
            cv2.circle(f, (int(x), int(y)), 4, (0, 255, 0), -1, cv2.LINE_AA)
            if DEBUG:
                cv2.putText(f, str(idx), (int(x) + 7, int(y) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    if DEBUG:
        cv2.putText(f, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return f

# --- [Badminton-VisionAI] TrackNetV3 + InpaintNet ---
TNW, TNH = 512, 288                                   # ukuran input TrackNetV3
_TN = {}

def siapkan_tn():
    """Muat TrackNet + InpaintNet dari shuttle.pt (kode model.py + bobot keduanya dalam 1 file)."""
    if _TN:
        return _TN
    import torch, types
    pk = torch.load(SHUTTLE_PT, map_location="cpu", weights_only=False)
    assert pk.get("format") == "shuttle_tracknetv3_v1", f"{SHUTTLE_PT} bukan file shuttle.pt yang dikenal"
    mod = types.ModuleType("tracknet_model")
    exec(compile(pk["model_py"], "shuttle.pt/model.py", "exec"), mod.__dict__)
    sd, pdt = pk["tracknet"], pk["tracknet_param"]
    seq = int(pdt.get("seq_len", sd["predictor.weight"].shape[0]))
    cin = int(sd["down_block_1.conv_1.conv.weight"].shape[1])
    assert cin in ((seq + 1) * 3, seq * 3), f"bg_mode TrackNet tidak didukung (input {cin} channel, seq {seq})"
    tn = mod.TrackNet(cin, seq); tn.load_state_dict(sd); tn.cuda().eval()
    sdi, pdi = pk["inpaint"], pk["inpaint_param"]
    inp = mod.InpaintNet(); inp.load_state_dict(sdi); inp.cuda().eval()
    _TN.update(torch=torch, tn=tn, inp=inp, seq=seq, concat=cin == (seq + 1) * 3, seq_i=int(pdi.get("seq_len", 16)))
    print(f"TrackNetV3 dimuat: {seq} frame per jendela | background median {'ya' if _TN['concat'] else 'tidak'} | "
          f"InpaintNet {_TN['seq_i']} frame per jendela")
    return _TN

def tn_forward(chunk, rel, bg):
    """chunk (n, 288, 512, 3) uint8 RGB, rel = awal tiap jendela di chunk, bg (3, 288, 512) -> heatmap (B, seq, 288, 512)."""
    T = _TN; torch = T["torch"]; seq = T["seq"]
    x = torch.from_numpy(chunk).cuda().permute(0, 3, 1, 2).float().div_(255)
    xb = torch.stack([x[r:r + seq].reshape(seq * 3, TNH, TNW) for r in rel])
    if T["concat"]:                                     # background median di depan, sama seperti TrackNetV3
        xb = torch.cat([torch.from_numpy(bg).cuda()[None].expand(len(rel), -1, -1, -1), xb], 1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        y = T["tn"](xb)
    return y.float().cpu().numpy()

def inp_forward(x, m):
    """InpaintNet: x (B, L, 2) koordinat 0-1, m (B, L, 1) 1 = lubang -> (B, L, 2)."""
    torch = _TN["torch"]
    with torch.no_grad():
        return _TN["inp"](torch.from_numpy(x).cuda(), torch.from_numpy(m).cuda()).cpu().numpy()

def blob_heat(h, t):
    """Heatmap satu frame -> kandidat [t, x, y, w, h, conf]. Semua blob (maks TN_TOP) dikirim, tracking yang memilih
    (TrackNetV3 asli hanya ambil blob terbesar)."""
    n, lab, st, cen = cv2.connectedComponentsWithStats((h > TN_THRESH).astype(np.uint8), connectivity=8)
    out = sorted(((float(h[lab == c].max()), cen[c]) for c in range(1, n)), key=lambda z: -z[0])[:TN_TOP]
    bw = max(8.0, 0.008 * W)
    return [[t, cx * W / TNW, cy * H / TNH, bw, bw, conf] for conf, (cx, cy) in out]

def jalankan_tracknet(segs):
    T = siapkan_tn(); seq = T["seq"]
    MMP = "/content/tn_frames.u8"                      # frame 512x288 disimpan di disk, bukan RAM (video panjang aman)
    MM = np.memmap(MMP, np.uint8, "w+", shape=(N, TNH, TNW, 3))
    cap = cv2.VideoCapture(VIDEO); nb = 0
    while nb < N:
        ok, f = cap.read()
        if not ok:
            break
        MM[nb] = cv2.cvtColor(cv2.resize(f, (TNW, TNH)), cv2.COLOR_BGR2RGB)
        if nb % 2000 == 0:
            print("TrackNet: baca frame", nb)
        nb += 1
    cap.release()
    wts = (np.minimum(np.arange(1, seq + 1), np.arange(seq, 0, -1)) if TN_ENSEMBLE else np.ones(seq)).astype(np.float32)
    rows, cetak = [], 0
    for s, e in segs:
        e = min(e, nb); L = e - s
        if L <= 0:
            continue
        idx = np.linspace(s, e - 1, min(L, TN_BG_N)).astype(int)
        bg = np.ascontiguousarray((np.median(MM[idx], axis=0).astype(np.float32) / 255).transpose(2, 0, 1))
        fi = np.r_[np.arange(s, e), np.full(max(0, seq - L), e - 1)]   # angle lebih pendek dari jendela: frame terakhir diulang
        Lp = len(fi)
        starts = list(range(0, Lp - seq + 1, 1 if TN_ENSEMBLE else seq))
        if starts[-1] + seq < Lp:
            starts.append(Lp - seq)
        acc, wsum = {}, {}
        def selesai(batas):
            for li in sorted(k for k in acc if k < batas):
                h = acc.pop(li) / wsum.pop(li)
                if h.max() > TN_THRESH:
                    rows.extend(blob_heat(h, s + li))
        for b0 in range(0, len(starts), TN_BATCH):
            sb = starts[b0:b0 + TN_BATCH]
            lo, hi = sb[0], sb[-1] + seq
            y = tn_forward(np.ascontiguousarray(MM[fi[lo:hi]]), [r - lo for r in sb], bg)
            for k, st0 in enumerate(sb):
                for j in range(seq):
                    li = st0 + j
                    if li >= L:
                        break
                    if li in acc:
                        acc[li] += wts[j] * y[k, j]; wsum[li] += wts[j]
                    else:
                        acc[li] = wts[j] * y[k, j]; wsum[li] = wts[j]
            selesai(starts[b0 + TN_BATCH] if b0 + TN_BATCH < len(starts) else Lp)
            if s + sb[-1] >= cetak:
                print(f"TrackNet: frame {s + sb[-1]}/{N}"); cetak += 1000
        selesai(Lp)
    del MM
    os.remove(MMP)
    return np.array(rows, float) if rows else np.zeros((0, 6))


def inpaint(Qs):
    """InpaintNet isi lubang lintasan di antara dua titik shuttle. Lubang karena shuttle keluar frame lewat atas
    tidak diisi (aturan yang sama dengan TrackNetV3)."""
    L = len(Qs); idx = np.flatnonzero(~np.isnan(Qs[:, 0]))
    mask = np.zeros(L, bool); maxg = max(2, int(INPAINT_MAX_DTK * FPS))
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= maxg + 1 and min(Qs[a, 1], Qs[b, 1]) > 0.03 * H:
            mask[a + 1:b] = True
    if not mask.any():
        return Qs, 0
    sq = _TN["seq_i"]; Lp = max(L, sq)
    coor = np.vstack([np.nan_to_num(Qs / [W, H], nan=0.0), np.zeros((Lp - L, 2))]).astype(np.float32)
    mk = np.r_[mask, np.zeros(Lp - L, bool)].astype(np.float32)
    starts = np.array([st for st in range(Lp - sq + 1) if mk[st:st + sq].any()])
    w = np.minimum(np.arange(1, sq + 1), np.arange(sq, 0, -1)).astype(np.float32)
    acc = np.zeros((Lp, 2), np.float32); ws = np.zeros(Lp, np.float32)
    for b0 in range(0, len(starts), 1024):
        ii = starts[b0:b0 + 1024, None] + np.arange(sq)[None]
        y = inp_forward(coor[ii], mk[ii][..., None])
        np.add.at(acc, ii.ravel(), (y * w[None, :, None]).reshape(-1, 2))
        np.add.at(ws, ii.ravel(), np.broadcast_to(w, ii.shape).ravel())
    R = Qs.copy(); ok = mask & (ws[:L] > 0)
    R[ok] = np.clip(acc[:L][ok] / ws[:L][ok, None], 0, 1) * [W, H]
    return R, int(ok.sum())

def byte_track(D, segs):
    """[Badminton-VisionAI] ByteTrack (ditulis ulang di sini, tanpa library supervision): ID tiap orang tetap sama
    antar frame. Deteksi yakin dicocokkan dulu ke posisi prediksi (IoU), lalu deteksi kurang yakin dipakai untuk
    melanjutkan track yang tersisa. Direset tiap ganti kamera."""
    from scipy.optimize import linear_sum_assignment
    tid = -np.ones(len(D))
    if not len(D):
        return tid
    by_t = {}
    for j, t in enumerate(D[:, 0].astype(int)):
        by_t.setdefault(t, []).append(j)
    HIGH, IOU_MIN = 0.5, 0.2
    BUF = max(2, int(round(FPS / PERSON_STRIDE)))      # track yang hilang > 1 detik dihapus
    def iou(a, b):
        x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
        x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
        it = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
        return it / (ar(a)[:, None] + ar(b)[None] - it + 1e-9)
    nid = 0
    for n, (s, e) in enumerate(segs):
        tracks = []
        for t in range(s, e):
            if t % PERSON_STRIDE:
                continue
            ii = by_t.get(t, [])
            for tr in tracks:
                tr["pred"] = tr["box"] + tr["v"] * (tr["lost"] + 1)
            bebas, dipakai = list(range(len(tracks))), set()
            hi = [j for j in ii if D[j, 5] >= HIGH]
            lo = [j for j in ii if D[j, 5] < HIGH]
            for grp in (hi, lo):                       # tahap 1: deteksi yakin, tahap 2: deteksi kurang yakin
                if not grp or not bebas:
                    continue
                M = iou(np.array([tracks[k]["pred"] for k in bebas]), D[grp, 1:5])
                kena = set()
                for a, b in zip(*linear_sum_assignment(-M)):
                    if M[a, b] < IOU_MIN:
                        continue
                    tr, j = tracks[bebas[a]], grp[b]
                    tr["v"] = 0.5 * tr["v"] + 0.5 * (D[j, 1:5] - tr["box"]) / (tr["lost"] + 1)
                    tr["box"], tr["lost"] = D[j, 1:5].copy(), 0
                    tid[j] = n * 100000 + tr["id"]; kena.add(bebas[a]); dipakai.add(j)
                bebas = [k for k in bebas if k not in kena]
            for j in hi:                               # deteksi yakin tanpa pasangan = orang baru
                if j not in dipakai:
                    nid += 1
                    tracks.append(dict(id=nid, box=D[j, 1:5].copy(), v=np.zeros(4), lost=0))
                    tid[j] = n * 100000 + nid
            for k in bebas:
                tracks[k]["lost"] += 1
            tracks = [tr for tr in tracks if tr["lost"] <= BUF]
    print(f"ByteTrack: {len(np.unique(tid[tid >= 0]))} ID orang")
    return tid

# ---------- AKHIR FUNGSI ----------

# ---------- 1. Deteksi court + ganti kamera (pakai cache kalau sudah pernah) ----------
bersih = lambda x: re.sub(r"[^A-Za-z0-9_.\-]", "_", x)
tag_c = bersih(f"{os.path.splitext(os.path.basename(COURT_MODEL))[0]}_img{COURT_IMGSZ}_s{COURT_STRIDE}"
               + ("_trt" if PAKAI_TRT else ""))
CACHE = f"{CACHE_DIR}/court__{bersih(STEM)}__{tag_c}.npz"
# court dari cache run lama (model v3) juga boleh dipakai: court-nya sama, jadi tidak perlu deteksi ulang
ada_cache = [c for c in (cari_cache(c_) for c_ in [CACHE] + sorted(glob.glob(f"{CACHE_DIR}/{bersih(STEM)}__*__{tag_c}.npz"))) if c]

if ada_cache:
    with np.load(ada_cache[0]) as z:
        K_raw, cut_hist, N = z["K"], list(z["cut"]), int(z["N"])
    print("Deteksi court diambil dari cache:", ada_cache[0])
else:
    K_list, cut_hist, prev_h = [], [], None

    def proses_batch(frames, idxs):
        """Deteksi court untuk satu batch frame (tiap COURT_STRIDE frame, sisanya kosong)."""
        cidx = [n for n, t in enumerate(idxs) if t % COURT_STRIDE == 0]
        rc_list = court.predict([frames[n] for n in cidx], imgsz=COURT_IMGSZ, conf=0.25, verbose=False) if cidx else []
        rcd = dict(zip(cidx, rc_list))
        for n, t in enumerate(idxs):
            k = np.full((NK, 2), np.nan)
            rc = rcd.get(n)
            if rc is not None and rc.keypoints is not None and len(rc.boxes):
                j = int(rc.boxes.conf.argmax())
                if float(rc.boxes.conf[j]) >= COURT_CONF:
                    k = rc.keypoints.xy[j].cpu().numpy().astype(float)
                    if rc.keypoints.conf is not None:
                        k[rc.keypoints.conf[j].cpu().numpy() < KPT_CONF] = np.nan
                    k[(k == 0).all(1)] = np.nan
            K_list.append(k)

    cap = cv2.VideoCapture(VIDEO); i = 0
    frames, idxs = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        hh = hist_hs(f)
        if prev_h is not None and cv2.compareHist(prev_h, hh, cv2.HISTCMP_CORREL) < HIST_CUT:
            cut_hist.append(i)
        prev_h = hh
        frames.append(f); idxs.append(i)
        if len(frames) == BATCH:
            proses_batch(frames, idxs); frames, idxs = [], []
        if i % 500 == 0:
            print("deteksi frame", i)
        i += 1
    if frames:
        proses_batch(frames, idxs)
    cap.release()
    N = i
    K_raw = np.stack(K_list)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed("/content/cache_tmp.npz", K=K_raw, cut=np.array(cut_hist, int), N=N)
    simpan_cache("/content/cache_tmp.npz", CACHE)
    print("Deteksi court disimpan ke cache:", CACHE)

# ---------- 1b. Deteksi pemain (cache terpisah) ----------
ptag = re.sub(r"[^A-Za-z0-9_.\-]", "_", f"{STEM}__{os.path.splitext(os.path.basename(PERSON_MODEL))[0]}"
              f"_img{PERSON_IMGSZ}_c{PERSON_CONF}_s{PERSON_STRIDE}")
PCACHE = f"{CACHE_DIR}/pemain__{ptag}.npz"

def titik_kaki(box, kp, kc):
    """Titik kaki: rata-rata 2 pergelangan kaki (COCO 15, 16) kalau yakin, kalau tidak bawah-tengah kotak."""
    ok = [j for j in (15, 16) if kc is not None and kc[j] >= 0.3]
    if ok:
        p = kp[ok].mean(0)
        return float(p[0]), float(max(p[1], box[3] - 0.04 * (box[3] - box[1])))
    return float((box[0] + box[2]) / 2), float(box[3])

PC_PAKAI = cari_cache(PCACHE)
ada_pc = PC_PAKAI is not None
def _punya_kp(path):
    with np.load(path) as z_:
        return "kp" in z_.files
if ada_pc and not lewat_drive(_punya_kp, PC_PAKAI):          # cache lama tanpa titik tubuh -> deteksi ulang (perlu untuk smash)
    print("Cache pemain lama tidak punya titik tubuh (pose), deteksi pemain diulang:", PCACHE)
    ada_pc = False
if ada_pc:
    with np.load(PC_PAKAI) as _z:
        PDET = _z["det"]
        PKP = _z["kp"] if "kp" in _z.files else np.full((len(PDET), 17, 3), np.nan)
    print("Deteksi pemain diambil dari cache:", PC_PAKAI)
else:
    prow, pkp = [], []
    def proses_pemain(frames, idxs):
        for t, r in zip(idxs, person.predict(frames, imgsz=PERSON_IMGSZ, conf=PERSON_CONF, classes=[0], verbose=False)):
            if not len(r.boxes):
                continue
            bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
            kp = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
            kc = r.keypoints.conf.cpu().numpy() if r.keypoints is not None and r.keypoints.conf is not None else None
            for j in range(len(bx)):
                fx, fy = titik_kaki(bx[j], kp[j] if kp is not None else None, kc[j] if kc is not None else None) \
                    if kp is not None else ((bx[j, 0] + bx[j, 2]) / 2, bx[j, 3])
                prow.append([t, *bx[j], cf[j], fx, fy])
                pkp.append(np.c_[kp[j], kc[j] if kc is not None else np.ones(len(kp[j]))][:17]
                           if kp is not None and len(kp[j]) >= 17 else np.full((17, 3), np.nan))
    cap = cv2.VideoCapture(VIDEO); i = 0; frames, idxs = [], []
    while True:
        if i % PERSON_STRIDE:
            if not cap.grab():
                break
            i += 1; continue
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f); idxs.append(i)
        if len(frames) == BATCH:
            proses_pemain(frames, idxs); frames, idxs = [], []
        if i % 1000 == 0:
            print("deteksi pemain frame", i)
        i += 1
    if frames:
        proses_pemain(frames, idxs)
    cap.release()
    PDET = np.array(prow, float) if prow else np.zeros((0, 8))
    PKP = np.array(pkp, float) if pkp else np.zeros((0, 17, 3))
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed("/content/pcache_tmp.npz", det=PDET, kp=PKP)
    simpan_cache("/content/pcache_tmp.npz", PCACHE)
    print("Deteksi pemain disimpan ke cache:", PCACHE)

# ---------- 2. Lapangan per angle + ROI per frame ----------
K, segs = segmen_court(K_raw, cut_hist)
F, info = ratakan(K, segs)
HS = np.full((N, 3, 3), np.nan)
if REFINE_COURT:
    F, HS, GESER, n_ok = refine_court(F)
    g = np.nanmedian(GESER, axis=0)
    print(f"\nRefine homography: {n_ok}/{N} frame | geser median semua titik {np.nanmedian(GESER):.1f} px")
    urut = [k for k in np.argsort(-np.nan_to_num(g, nan=-1)) if not np.isnan(g[k])][:8]
    print("  titik yang paling banyak dikoreksi (nomor: px):",
          ", ".join(f"{k}: {g[k]:.1f}" for k in urut))
seg_id = np.zeros(N, int); seg_s = np.zeros(N, int)
for n, (s, e) in enumerate(segs):
    seg_id[s:e] = n; seg_s[s:e] = s
mode_of = {n: inf[3] for n, inf in enumerate(info)}
ROI = [buat_roi(F[t]) for t in range(N)]
print(f"\n{len(segs)} angle terdeteksi:")
for n, (s, e, ndet, mode) in enumerate(info):
    print(f"  angle {n:>3} | frame {s:>6}-{e - 1:<6} | {(e - s) / FPS:6.1f} dtk | deteksi court {ndet:>5} | {mode}")

# ---------- 2b. Shuttle dari TrackNetV3 (pakai cache kalau sudah pernah) ----------
sig = f"{len(segs)}_{sum(s for s, e in segs) % 1000003}"
TCACHE = f"{CACHE_DIR}/tracknet__{bersih(STEM)}__ens{int(TN_ENSEMBLE)}_th{TN_THRESH}_top{TN_TOP}_bg{TN_BG_N}_seg{sig}.npz"
TC_PAKAI = cari_cache(TCACHE)
if TC_PAKAI:
    with np.load(TC_PAKAI) as _z:
        CAND = _z["cand"]
    print("\nShuttle TrackNet diambil dari cache:", TCACHE)
else:
    t0 = time.time()
    CAND = jalankan_tracknet(segs)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed("/content/tcache_tmp.npz", cand=CAND)
    simpan_cache("/content/tcache_tmp.npz", TCACHE)
    print(f"TrackNet selesai dalam {(time.time() - t0) / 60:.1f} menit, disimpan ke cache: {TCACHE}")
print(f"TrackNet: {len(np.unique(CAND[:, 0])) if len(CAND) else 0}/{N} frame ada kandidat shuttle")

# ---------- 3. Filter kandidat: ukuran -> ROI -> peta benda diam ----------
per = [CAND[CAND[:, 0] == t][:, 1:] for t in range(N)] if len(CAND) else [np.zeros((0, 5))] * N
st_f = dict(total=0, ukuran=0, luar_roi=0, benda_diam=0)
REJ = [[] for _ in range(N)]                 # untuk DEBUG
lolos = []
for t in range(N):
    c = per[t]; st_f["total"] += len(c)
    if len(c):
        m = ukuran_ok(c[:, 2:4]); st_f["ukuran"] += int((~m).sum()); REJ[t] += list(c[~m, :2]); c = c[m]
    if len(c):
        m = di_roi(ROI[t], c[:, :2]); st_f["luar_roi"] += int((~m).sum()); REJ[t] += list(c[~m, :2]); c = c[m]
    lolos.append(c)
DIAM, CELL = peta_diam(lolos, segs)
cand = []
for t in range(N):
    c = lolos[t]
    if len(c):
        m = ~kena_diam(c[:, :2], DIAM[seg_id[t]], CELL)
        st_f["benda_diam"] += int((~m).sum()); REJ[t] += list(c[~m, :2]); c = c[m]
    cand.append(c)
print(f"\nKandidat (heatmap > {TN_THRESH}): {st_f['total']} | dibuang ukuran {st_f['ukuran']} | "
      f"luar ROI {st_f['luar_roi']} | benda diam {st_f['benda_diam']} "
      f"({sum(len(v) for v in DIAM.values())} sel diam)")

# ---------- 4. Tracking Kalman ----------
cut_set = {s for s, e in segs}
P, CF, TID, st_t = lacak(cand, N, cut_set)
print(f"Tracking: {st_t['jumlah_track']} track | track pendek dibuang {st_t['track_pendek']} "
      f"({st_t['titik_track_pendek']} titik) | ditolak gate {st_t['gate']} | "
      f"nyangkut benda diam {st_t['diam']}x | kena blacklist {st_t['blacklist']} | pindah track {st_t['ganti_track']}x")

# ---------- 5. Buang outlier, isi lubang, haluskan (per angle) ----------
asli = ~np.isnan(P[:, 0])
S = np.full_like(P, np.nan); SR = np.full_like(P, np.nan); n_out = n_inp = 0
pakai_inp = PAKAI_INPAINT
if pakai_inp:
    try:
        lewat_drive(siapkan_tn)
    except Exception as ex:
        print("InpaintNet tidak dipakai:", ex); pakai_inp = False
for s, e in segs:
    Q, n = buang_outlier(P, s, e); n_out += n
    Qs = Q[s:e]
    if pakai_inp:
        Qs, ni = inpaint(Qs); n_inp += ni
    SR[s:e] = isi_lubang(Qs, MAX_GAP)                 # sebelum dihaluskan: momen pukul tetap tajam
    S[s:e] = haluskan(SR[s:e], SMOOTH_WIN)
SPD = np.r_[0.0, np.hypot(*np.diff(S, axis=0).T)]
SPD[np.isnan(SPD)] = 0.0
ada_court = np.array([mode_of[seg_id[t]] != "tanpa lapangan" for t in range(N)])
print(f"\nShuttle: terdeteksi {asli.sum()}/{N} frame ({100 * asli.mean():.1f}%) | "
      f"tampil setelah isi lubang {int((~np.isnan(S[:, 0])).sum())} ({100 * (~np.isnan(S[:, 0])).mean():.1f}%) | "
      f"outlier dibuang {n_out} | diisi InpaintNet {n_inp}")
print(f"Di frame yang ada lapangan: {100 * (~np.isnan(S[ada_court, 0])).mean():.1f}% frame ada trail")

# ---------- 5b. Posisi pemain & shuttle di lapangan (meter) ----------
LW, LL = 6.1, 13.4                                   # lebar, panjang lapangan (m); y = 0 di baseline jauh
HI = np.full((N, 3, 3), np.nan); FLIP = np.zeros(N, bool); memo_h = {}
for t in range(N):
    if np.isnan(HS[t, 0, 0]):
        continue
    key = HS[t].tobytes()
    if key not in memo_h:
        Hinv = np.linalg.inv(HS[t])
        a, b = cv2.perspectiveTransform(np.float32([[[0, 6.7], [LW, 6.7]]]), HS[t])[0]
        memo_h[key] = (Hinv, bool(a[0] > b[0]))       # x = 0 m ada di kanan layar -> minimap dibalik
    HI[t], FLIP[t] = memo_h[key]
ADA_H = ~np.isnan(HI[:, 0, 0])

def ke_meter(t, x, y):
    p = HI[t] @ np.array([x, y, 1.0])
    return p[:2] / p[2]

TIDP = byte_track(PDET, segs) if PAKAI_BYTETRACK else -np.ones(len(PDET))
per_p = {}
for r in (np.c_[PDET, TIDP, np.arange(len(PDET))] if len(PDET) else np.zeros((0, 10))):   # kolom 8 = ID ByteTrack, 9 = nomor baris (untuk pose)
    per_p.setdefault(int(r[0]), []).append(r)
KAND = {}; n_kand = n_luar = 0                        # kandidat pemain per frame (di dalam area lapangan)
for t in range(N):
    if not ADA_H[t] or t not in per_p:
        continue
    kand = []
    for r in per_p[t]:
        m = ke_meter(t, r[6], r[7]); n_kand += 1
        if -BATAS_X_M <= m[0] <= LW + BATAS_X_M and -BATAS_Y_M <= m[1] <= LL + BATAS_Y_M:
            kand.append((m, r))
        else:
            n_luar += 1
    KAND[t] = kand
def dalam(m):                                          # benar-benar di dalam garis (+0.3 m): hakim garis tidak terhitung
    return -0.3 <= m[0] <= LW + 0.3 and -0.3 <= m[1] <= LL + 0.3
PPS_SEG = {}                                           # jumlah pemain per sisi, per angle
for n, (s, e) in enumerate(segs):
    if PEMAIN_PER_SISI != "auto":
        PPS_SEG[n] = int(PEMAIN_PER_SISI); continue
    dua = [max(sum(dalam(k[0]) and k[0][1] < LL / 2 for k in KAND[t]),
               sum(dalam(k[0]) and k[0][1] >= LL / 2 for k in KAND[t])) >= 2 for t in range(s, e) if t in KAND]
    PPS_SEG[n] = 2 if len(dua) >= 10 and np.mean(dua) >= GANDA_FRAC else 1
ang_l = [n for n, inf in enumerate(info) if inf[3] != "tanpa lapangan"]
n_g = sum(PPS_SEG[n] == 2 for n in ang_l)
print(f"\nJenis pertandingan per angle: {len(ang_l) - n_g} angle TUNGGAL, {n_g} angle GANDA"
      + (f" (ganda: angle {', '.join(str(n) for n in ang_l if PPS_SEG[n] == 2)})" if n_g else ""))
PPS_T = np.array([PPS_SEG[seg_id[t]] for t in range(N)])
NS = 4                                                 # slot: 0-1 atas, 2-3 bawah (slot ke-2 tiap sisi hanya dipakai di angle ganda)
PM = np.full((NS, N, 2), np.nan); PF = np.full((NS, N, 2), np.nan); PB = np.full((NS, N, 4), np.nan)
PR = -np.ones((NS, N), int)                            # baris deteksi (untuk ambil pose) per slot per frame
last_pos = [None] * NS; last_t = [-10**9] * NS; last_tid = [-1] * NS
for t in range(N):
    if t in cut_set:
        last_pos, last_t, last_tid = [None] * NS, [-10**9] * NS, [-1] * NS
    if t not in KAND:
        continue
    kand = KAND[t]
    for sisi in (0, 1):                                # 0 = atas (jauh), 1 = bawah (dekat)
        slots = [sisi * 2 + k for k in range(PPS_T[t])]
        ks = [k for k in kand if (k[0][1] < LL / 2) == (sisi == 0)]
        pakai = set()
        pasangan = []                                  # cocokkan ke posisi terakhir (terdekat dulu)
        for sl in slots:
            if last_pos[sl] is None or t - last_t[sl] > FPS:
                continue
            gate = GATE_PEMAIN_M + 6.0 * (t - last_t[sl]) / FPS
            for j, (m, r) in enumerate(ks):
                d = float(np.linalg.norm(m - last_pos[sl]))
                if r[8] >= 0 and r[8] == last_tid[sl] and d <= 2 * gate:   # ID ByteTrack sama = orang yang sama, didahulukan
                    pasangan.append((d - 100.0, sl, j))
                elif d <= gate:
                    pasangan.append((d, sl, j))
        isi = set()
        for d, sl, j in sorted(pasangan):
            if sl in isi or j in pakai:
                continue
            isi.add(sl); pakai.add(j)
            m, r = ks[j]; PM[sl, t], PF[sl, t], PB[sl, t], PR[sl, t] = m, r[6:8], r[1:5], int(r[9])
            last_pos[sl], last_t[sl], last_tid[sl] = m, t, r[8]
        for sl in sorted(isi):                         # slot sedang memegang orang di luar garis (hakim garis), padahal
            if dalam(PM[sl, t]):                       # ada orang tanpa slot di dalam lapangan: pindah ke orang itu
                continue
            cal = [j for j in range(len(ks)) if j not in pakai and dalam(ks[j][0])]
            if cal:
                j = max(cal, key=lambda j: ks[j][1][5]); pakai.add(j)
                m, r = ks[j]; PM[sl, t], PF[sl, t], PB[sl, t], PR[sl, t] = m, r[6:8], r[1:5], int(r[9])
                last_pos[sl], last_t[sl], last_tid[sl] = m, t, r[8]
        sisa = sorted([j for j in range(len(ks)) if j not in pakai],
                      key=lambda j: (not dalam(ks[j][0]), -ks[j][1][5]))   # slot kosong: utamakan orang di dalam lapangan
        for sl in slots:                               # slot kosong / lama hilang: ambil yang paling yakin
            if sl in isi or not sisa or (last_pos[sl] is not None and t - last_t[sl] <= FPS):
                continue
            j = sisa.pop(0); m, r = ks[j]
            PM[sl, t], PF[sl, t], PB[sl, t], PR[sl, t] = m, r[6:8], r[1:5], int(r[9])
            last_pos[sl], last_t[sl], last_tid[sl] = m, t, r[8]

def isi_interp(A, max_gap):
    Q = A.copy()
    idx = np.flatnonzero(~np.isnan(A[:, 0]))
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            w = ((np.arange(a + 1, b) - a) / (b - a))[:, None]
            Q[a + 1:b] = A[a] + (A[b] - A[a]) * w
    return Q

WIN_P = _n(9) | 1
for sl in range(NS):
    for s, e in segs:
        PM[sl, s:e] = haluskan(isi_interp(PM[sl, s:e], MAX_GAP_PEMAIN), WIN_P)
        PF[sl, s:e] = haluskan(isi_interp(PF[sl, s:e], MAX_GAP_PEMAIN), WIN_P)
        PB[sl, s:e] = isi_interp(PB[sl, s:e], MAX_GAP_PEMAIN)
# [Good-Badminton] kecepatan pemain dari perpindahan di lapangan (meter), lompatan > 0.5 m/frame dianggap salah deteksi
SPD_P = np.full((NS, N), np.nan)
kv = max(1, int(round(0.2 * FPS)))
for sl in range(NS):
    for s, e in segs:
        A = PM[sl, s:e]
        if len(A) > kv:
            v = np.linalg.norm(A[kv:] - A[:-kv], axis=1) / (kv / FPS) * 3.6
            SPD_P[sl, s + kv:e] = np.where(v <= MAX_SPEED_KMH, v, np.nan)
JARAK = []
for sl in range(NS):
    dd = np.linalg.norm(np.diff(PM[sl], axis=0), axis=1)
    JARAK.append(float(np.nansum(np.where(dd < 0.5, dd, 0.0))))
SM = np.full((N, 2), np.nan)                           # shuttle diproyeksikan ke lantai
for t in np.flatnonzero(ADA_H & ~np.isnan(S[:, 0])):
    SM[t] = ke_meter(t, *S[t])
ada_l = ADA_H & ada_court
print(f"\nPemain: {n_kand} deteksi orang | {n_luar} di luar area lapangan (wasit, hakim garis, penonton) dibuang")
for sl in range(NS):
    nama = ("atas" if sl < 2 else "bawah") + str(sl % 2 + 1)
    berlaku = ada_l & (PPS_T == 2) if sl % 2 else ada_l   # slot ke-2 dihitung di frame ganda saja
    if not berlaku.any():
        continue
    vmax = np.nanpercentile(SPD_P[sl], 95) if (~np.isnan(SPD_P[sl])).any() else 0.0
    print(f"  pemain {nama}: ada di {100 * (~np.isnan(PM[sl, berlaku, 0])).mean():.1f}% frame "
          f"{'ganda ' if sl % 2 else ''}yang ada lapangan | "
          f"jarak lari {JARAK[sl]:.0f} m | kecepatan tinggi (p95) {vmax:.1f} km/h")

# ---------- 5c. Smash: momen pukul + pose overhead + lintasan cepat ke sisi lawan ----------
def kotak_dekat(sl, t):
    for d in range(_n(4) + 1):
        for tt in (t - d, t + d):
            if 0 <= tt < N and not np.isnan(PB[sl, tt, 0]):
                return PB[sl, tt]
    return None

def overhead(sl, t0):
    """Pose: pergelangan tangan di atas kepala (hidung), atau jauh di atas bahu kalau hidung tidak terlihat."""
    for t in range(t0 - _n(8), t0 + _n(3) + 1):
        if not (0 <= t < N) or PR[sl, t] < 0:
            continue
        k = PKP[PR[sl, t]]
        if np.isnan(k[0, 0]):
            continue
        wr = [k[j, 1] for j in (9, 10) if k[j, 2] >= 0.3]
        if not wr:
            continue
        hb = PB[sl, t, 3] - PB[sl, t, 1]
        if k[0, 2] >= 0.3:
            ref = k[0, 1]
        elif max(k[5, 2], k[6, 2]) >= 0.3:
            ref = min(k[j, 1] for j in (5, 6) if k[j, 2] >= 0.3) - 0.15 * hb
        else:
            continue
        if min(wr) < ref:
            return True
    return False

def momen_kontak(sl, t0):
    """Kontak raket = frame pergelangan tangan paling tinggi di sekitar momen pukul (lebih tepat dari arah shuttle,
    yang baru kelihatan berubah beberapa frame setelah dipukul)."""
    best = None
    for t in range(t0 - _n(5), t0 + _n(2) + 1):
        if 0 <= t < N and PR[sl, t] >= 0:
            k = PKP[PR[sl, t]]
            wr = [k[j, 1] for j in (9, 10) if not np.isnan(k[j, 0]) and k[j, 2] >= 0.3]
            if wr and (best is None or min(wr) < best[0]):
                best = (min(wr), t)
    return best[1] if best else t0

NET_Y = LL / 2

def cari_jatuh(t, lim, sl):
    """Shuttle yang jatuh lalu diam di lantai sering dibuang filter benda diam, jadi tidak ada di lintasan.
    Cari di kandidat mentah (sebelum filter diam): titik yang diam >= 4 frame, BARU muncul setelah pukulan
    (bukan benda diam yang sudah ada sebelumnya), di dekat lapangan, di sisi lawan."""
    r = 0.004 * W; k4 = _n(4)
    for u in range(t + int(SMASH_MIN_TERBANG_DTK * FPS), min(lim, N - 1 - k4) + 1):
        if not ADA_H[u]:
            continue
        for c in lolos[u]:
            p = c[:2]
            if not any(np.linalg.norm(q[:2] - p) < r for q in lolos[u + k4]):
                continue
            if any(np.linalg.norm(q[:2] - p) < r for tt in range(max(0, t - _n(10)), t + 1) for q in lolos[tt]):
                continue
            m_ = ke_meter(u, *p)
            if -1.5 <= m_[0] <= LW + 1.5 and -1.5 <= m_[1] <= LL + 1.5 and (m_[1] - NET_Y) * (PM[sl, t, 1] - NET_Y) < 0:
                return u, m_
    return None

def titik_terakhir(t, lim, sl, e):
    """Tidak terlihat jatuh dan tidak dipukul balik (video dipotong / shuttle hilang dari layar): titik terakhir
    lintasan dipakai sebagai titik akhir PERKIRAAN. Hanya diterima kalau titik itu di sisi lawan dan dekat lapangan
    (smash menukik, jadi titik terakhirnya sudah dekat lantai). Lintasan yang masih berlanjut lewat batas waktu
    terbang tidak dihitung."""
    u, v = t, t + 1
    while v <= min(e - 1, lim + MAX_GAP + 1) and v - u <= MAX_GAP + 1:
        if not np.isnan(SR[v, 0]):
            u = v
        v += 1
    if u > lim or u - t < SMASH_MIN_TERBANG_DTK * FPS or not ADA_H[u]:
        return None
    m_ = ke_meter(u, *SR[u])
    if -1.5 <= m_[0] <= LW + 1.5 and -1.5 <= m_[1] <= LL + 1.5 and (m_[1] - NET_Y) * (PM[sl, t, 1] - NET_Y) < 0:
        return u, m_
    return None

HITS, SMASH = [], []
if DETEKSI_SMASH:
    kk = _n(2); vmin = 0.004 * W / kf_                  # shuttle bergerak minimal 0.4% lebar frame per frame (25 fps)
    maxF = int(SMASH_MAX_DTK * FPS) + 1
    for n, (s, e) in enumerate(segs):
        if mode_of[n] == "tanpa lapangan":
            continue
        T = SR[s:e]; L = e - s
        cand_h = []
        for i in range(kk, L - kk):
            a, b, c = T[i - kk], T[i], T[i + kk]
            if np.isnan(a[0]) or np.isnan(b[0]) or np.isnan(c[0]):
                continue
            vi, vo = (b - a) / kk, (c - b) / kk
            ni, no = np.linalg.norm(vi), np.linalg.norm(vo)
            if max(ni, no) < vmin:
                continue
            ang = float(np.degrees(np.arccos(np.clip(vi @ vo / (ni * no + 1e-9), -1, 1))))
            rasio = no / (ni + 1e-9)
            if ang < 50 and rasio < 1.8:               # arah berbalik / tiba-tiba jauh lebih cepat = dipukul
                continue
            t = s + i; best = None
            for sl in range(NS):                       # shuttle harus di sekitar badan atas / atas kepala pemain
                bx = kotak_dekat(sl, t)
                if bx is None:
                    continue
                x1, y1, x2, y2 = bx; w, h = x2 - x1, y2 - y1
                if x1 - 0.6 * w <= b[0] <= x2 + 0.6 * w and y1 - 0.9 * h <= b[1] <= y1 + 0.6 * h:
                    dd = np.hypot(b[0] - (x1 + x2) / 2, b[1] - y1)
                    if best is None or dd < best[0]:
                        best = (dd, sl)
            if best is not None:
                cand_h.append((t, best[1], ang / 180 + min(rasio, 4) / 4))
        pilih = []
        for c in sorted(cand_h, key=lambda z: -z[2]):  # satu pukulan = satu momen (ambil yang paling jelas)
            if all(abs(c[0] - q[0]) > _n(6) for q in pilih):
                pilih.append(c)
        pilih.sort()
        for idx, (t, sl, skor) in enumerate(pilih):
            sisi = 0 if sl < 2 else 1
            te, akhir, em, hz = None, None, None, 0.0
            nxt = next((q for q in pilih[idx + 1:] if (0 if q[1] < 2 else 1) != sisi and q[0] - t <= maxF
                        and q[0] - t >= SMASH_MIN_TERBANG_DTK * FPS), None)
            lim = min(e - 1, t + maxF, nxt[0] if nxt else e - 1)
            for u in range(t + _n(3), min(lim, e - 1 - _n(4)) + 1):   # jatuh = shuttle DIAM di lantai selama _n(4) frame
                u2 = u + _n(4)                                       # (sebelum potongan video tidak bisa dicek diam)
                if not np.isnan(SR[u, 0]) and not np.isnan(SR[u2, 0]) and np.linalg.norm(SR[u2] - SR[u]) < 0.003 * W:
                    if u - t < SMASH_MIN_TERBANG_DTK * FPS:    # "diam" terlalu cepat setelah dipukul = bukan jatuh, lanjut cari
                        continue
                    if ADA_H[u]:
                        m_ = ke_meter(u, *SR[u])
                        di_lap = -1.5 <= m_[0] <= LW + 1.5 and -1.5 <= m_[1] <= LL + 1.5
                        if di_lap and (m_[1] - NET_Y) * (PM[sl, t, 1] - NET_Y) < 0:   # jatuh di sisi lawan, dekat lapangan
                            te, akhir, em = u, "jatuh", m_
                    break
            if te is None and not np.isnan(PM[sl, t, 1]):
                jt = cari_jatuh(t, lim, sl)
                if jt is not None:
                    te, akhir, em = jt[0], "jatuh", jt[1]
            if te is None and nxt is not None:
                te, akhir, hz = nxt[0], "dikembalikan", TINGGI_TERIMA_M
                em = PM[nxt[1], te]
            if te is None and not np.isnan(PM[sl, t, 1]):    # video terpotong / shuttle hilang: titik terakhir = perkiraan
                ak = titik_terakhir(t, lim, sl, e)
                if ak is not None:
                    te, akhir, em = ak[0], "perkiraan", ak[1]
            hm = PM[sl, t]
            oh = overhead(sl, t)
            tk = momen_kontak(sl, t) if oh else t
            row = dict(frame_pukul=tk, detik=round(tk / FPS, 2), angle=n, pemain=("atas" if sl < 2 else "bawah") + str(sl % 2 + 1),
                       overhead=oh, akhir=akhir, frame_akhir=te, terbang_dtk=np.nan, jarak_m=np.nan, kecepatan_kmh=np.nan,
                       smash=False, alasan="", slot=sl)
            if te is not None and em is not None and not np.isnan(em[0]) and not np.isnan(hm[0]) and te > tk:
                dt = (te - tk) / FPS
                dist = float(np.hypot(np.linalg.norm(em - hm), TINGGI_PUKUL_M - hz))
                v = dist / dt * 3.6
                lewat_net = (hm[1] - NET_Y) * (em[1] - NET_Y) < 0 and dist <= SMASH_MAX_JARAK_M
                row.update(terbang_dtk=round(dt, 2), jarak_m=round(dist, 2), kecepatan_kmh=round(v, 1),
                           smash=bool(oh and lewat_net and dt <= SMASH_MAX_DTK and SMASH_MIN_KMH <= v <= SMASH_MAX_KMH))
                row["alasan"] = (("smash" + (" (titik akhir perkiraan)" if akhir == "perkiraan" else "")) if row["smash"]
                                 else "bukan overhead" if not oh else
                                 "tidak lewat net / jarak salah" if not lewat_net else "terbang terlalu lama" if dt > SMASH_MAX_DTK
                                 else "terlalu pelan" if v < SMASH_MIN_KMH else "angka tidak masuk akal")
            else:
                row["alasan"] = "akhir lintasan tidak terukur" + ("" if oh else " + bukan overhead")
            HITS.append(row)
            if row["smash"]:
                SMASH.append(row)
    print(f"\nPukulan terdeteksi: {len(HITS)} | dengan pose overhead: {sum(h['overhead'] for h in HITS)} | "
          f"SMASH: {len(SMASH)}")
    for h in SMASH:
        mm, dd = divmod(h["detik"], 60)
        # (frame_pukul = momen kontak raket dari pose)
        print(f"  {int(mm):02d}:{dd:05.2f} | frame {h['frame_pukul']:>5} | angle {h['angle']:>2} | pemain {h['pemain']:<6} | "
              f"{h['akhir']:<12} | terbang {h['terbang_dtk']:.2f} dtk | jarak {h['jarak_m']:.1f} m | ~{h['kecepatan_kmh']:.0f} km/h")
    if HITS:
        pd.DataFrame(HITS).drop(columns="slot").to_csv(f"{OUT}/pukulan.csv", index=False)

# zoom + teks per frame
ZF = np.ones(N); ZC = np.tile([W / 2, H / 2], (N, 1)); TXT = [None] * N
ease = lambda x: x * x * (3 - 2 * x)
ease_out = lambda x: 1 - (1 - x) ** 3                  # cepat di awal: zoom langsung terasa
for h in SMASH:
    t = h["frame_pukul"]; sl = h["slot"]; s0, e0 = segs[h["angle"]]
    bx = kotak_dekat(sl, t)
    if ZOOM_SMASH and bx is not None:
        tgt = np.array([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2 - 0.2 * (bx[3] - bx[1])])
        a, b = t - ZOOM_PRE_DTK * FPS, t - ZOOM_PENUH_DTK * FPS
        c, d = t + ZOOM_TAHAN_DTK * FPS, t + (ZOOM_TAHAN_DTK + 0.5) * FPS
        for u in range(max(s0, int(a)), min(e0, int(d) + 1)):
            pr = ease_out(np.clip((u - a) / (b - a), 0, 1)) if u < b else (1.0 if u <= c else 1 - ease(np.clip((u - c) / (d - c), 0, 1)))
            z = 1 + (ZOOM_MAX - 1) * pr
            if z > ZF[u]:
                ZF[u] = z; ZC[u] = np.array([W / 2, H / 2]) + pr * (tgt - [W / 2, H / 2])
    for u in range(t, min(N, t + int(TEKS_DTK * FPS))):
        masuk = (u - t + 1) / (0.2 * FPS)
        al = min(1.0, masuk, (t + TEKS_DTK * FPS - u) / (0.35 * FPS))
        TXT[u] = (h["kecepatan_kmh"], float(np.clip(al, 0, 1)), float(np.clip(masuk, 0, 1)))

rows_p = []
for sl in range(NS):
    v = ~np.isnan(PM[sl, :, 0])
    for t in np.flatnonzero(v):
        rows_p.append((t, sl, "atas" if sl < 2 else "bawah", *PM[sl, t].round(3), *PF[sl, t].round(1),
                       round(float(SPD_P[sl, t]), 2)))
pd.DataFrame(rows_p, columns=["frame", "slot", "sisi", "x_m", "y_m", "kaki_x_px", "kaki_y_px", "kecepatan_kmh"]) \
    .to_csv(f"{OUT}/pemain_track.csv", index=False)

pd.DataFrame({"frame": np.arange(N), "angle": seg_id, "track": TID, "x_raw": P[:, 0], "y_raw": P[:, 1],
              "conf": CF, "x_smooth": S[:, 0], "y_smooth": S[:, 1],
              "interpolasi": ~asli & ~np.isnan(S[:, 0]),
              "x_m_lantai": SM[:, 0].round(3), "y_m_lantai": SM[:, 1].round(3)}).to_csv(f"{OUT}/shuttle_track.csv", index=False)
pd.DataFrame(info, columns=["frame_awal", "frame_akhir_excl", "deteksi", "mode"]).to_csv(f"{OUT}/angle.csv", index_label="angle")

def waktu_str(dtk):
    m, d = divmod(max(0.0, float(dtk)), 60)
    return f"{int(m):02d}:{d:05.2f}"

def _angka(v, nd=2):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)

# smash.json: daftar timestamp smash untuk website (tombol lompat ke detik smash)
SMASH_JSON = {
    "video": VIDEO_OUT,
    "fps": round(float(FPS), 3),
    "durasi_detik": round(N / FPS, 2),
    "resolusi": [W, H],
    "jumlah_smash": len(SMASH),
    "smash": [{
        "no": i + 1,
        "detik": round(h["frame_pukul"] / FPS, 2),                              # momen kontak raket
        "waktu": waktu_str(h["frame_pukul"] / FPS),
        "detik_lompat": round(max(0.0, h["frame_pukul"] / FPS - LOMPAT_SEBELUM_DTK), 2),   # untuk video.currentTime
        "frame": int(h["frame_pukul"]),
        "pemain": h["pemain"],
        "kecepatan_kmh": _angka(h["kecepatan_kmh"], 0),
        "akhir": h["akhir"],                                                   # jatuh / dikembalikan / perkiraan
        "perkiraan": h["akhir"] == "perkiraan",
        "terbang_detik": _angka(h["terbang_dtk"]),
        "jarak_m": _angka(h["jarak_m"], 1),
    } for i, h in enumerate(sorted(SMASH, key=lambda z: z["frame_pukul"]))],
}
with open(f"{OUT}/smash.json", "w") as fh:
    json.dump(SMASH_JSON, fh, indent=2, ensure_ascii=False)
print(f"\nTimestamp smash ({len(SMASH)}) disimpan ke smash.json:")
for z in SMASH_JSON["smash"]:
    print(f"  #{z['no']:<3} {z['waktu']} | lompat ke {waktu_str(z['detik_lompat'])} | {z['pemain']:<6} | "
          f"{'~%.0f km/h' % z['kecepatan_kmh'] if z['kecepatan_kmh'] is not None else '- km/h'} | {z['akhir']}")
np.save(f"{OUT}/court_keypoints_per_frame.npy", F)
np.save(f"{OUT}/court_homography_per_frame.npy", HS)   # meter lapangan -> pixel, nanti dipakai hitung kecepatan
with open(f"{OUT}/setting.txt", "w") as fh:
    fh.write(f"shuttle: {SHUTTLE_PT}\n")
    for k_, v_ in list(globals().items()):
        if k_.isupper() and isinstance(v_, (int, float, str, tuple, bool)) and not k_.startswith("_"):
            fh.write(f"{k_} = {v_}\n")

# ---------- 6. Render ----------
# Mini top view: gambar lapangan statis sekali, tiap frame tinggal tempel + titik pemain/shuttle
MX, MY = 1.5, 1.5                                       # ruang di luar lapangan yang ikut digambar (m)
MMH = int(H * MINIMAP_TINGGI); MSC = MMH / (LL + 2 * MY); MMW = int((LW + 2 * MX) * MSC)
PAD = int(0.015 * W)
MOX = W - MMW - PAD if "kanan" in MINIMAP_POS else PAD
MOY = PAD if "atas" in MINIMAP_POS else H - MMH - PAD
WARNA_SISI = [(0, 150, 255), (255, 170, 0)]             # BGR: atas = oranye, bawah = biru

def m2p(xm, ym, flip=False):
    x = LW - xm if flip else xm
    return int(round((x + MX) * MSC)), int(round((ym + MY) * MSC))

def buat_bg_minimap():
    bg = np.full((MMH, MMW, 3), (35, 35, 35), np.uint8)
    cv2.rectangle(bg, m2p(0, 0), m2p(LW, LL), (70, 125, 45), -1)
    lt = max(1, MMH // 260)
    garis = [((0, 0), (LW, 0)), ((0, LL), (LW, LL)), ((0, 0), (0, LL)), ((LW, 0), (LW, LL)),
             ((0.46, 0), (0.46, LL)), ((5.64, 0), (5.64, LL)),
             ((0, 0.76), (LW, 0.76)), ((0, 12.64), (LW, 12.64)),
             ((0, 4.72), (LW, 4.72)), ((0, 8.68), (LW, 8.68)),
             ((3.05, 0), (3.05, 4.72)), ((3.05, 8.68), (3.05, LL))]
    for a, b in garis:
        cv2.line(bg, m2p(*a), m2p(*b), (235, 235, 235), lt, cv2.LINE_AA)
    cv2.line(bg, m2p(-0.3, 6.7), m2p(LW + 0.3, 6.7), (200, 200, 200), lt + 1, cv2.LINE_AA)   # net
    cv2.rectangle(bg, (0, 0), (MMW - 1, MMH - 1), (200, 200, 200), 1)
    return bg

BG_MINI = buat_bg_minimap()

def gambar_minimap(f, t):
    roi = f[MOY:MOY + MMH, MOX:MOX + MMW]
    roi[:] = cv2.addWeighted(BG_MINI, 0.88, roi, 0.12, 0)
    fl = FLIP[t]; r = max(3, MMH // 45)
    for sl in range(NS):
        if np.isnan(PM[sl, t, 0]):
            continue
        col = WARNA_SISI[0 if sl < 2 else 1]
        c = m2p(*PM[sl, t], fl)
        cv2.circle(roi, c, r, col, -1, cv2.LINE_AA)
        cv2.circle(roi, c, r, (255, 255, 255), 1, cv2.LINE_AA)
    return f

FONT_BANNER = siapkan_font(FONT_URL, "BarlowCondensed-ExtraBoldItalic.ttf")
FONT_LABEL = siapkan_font(FONT_URL_2, "BarlowCondensed-SemiBold.ttf")
SKALA = H / 1080
_LBL = {}

def label_kecepatan(v, col_bgr):
    k = (round(v, 1), col_bgr)
    if k not in _LBL:
        if len(_LBL) > 5000:
            _LBL.clear()
        _LBL[k] = pil_label(f"{v:.1f} km/h", FONT_LABEL, 24 * SKALA, (255, 255, 255, 255), panel=(*WARNA_PANEL, 190),
                            pad=(int(9 * SKALA), int(4 * SKALA)), garis=((*col_bgr[::-1], 255), max(2, int(3 * SKALA))))
    return _LBL[k]

def gambar_pemain(f, t):
    for sl in range(NS):
        if np.isnan(PB[sl, t, 0]):
            continue
        col = WARNA_SISI[0 if sl < 2 else 1]
        x1, y1, x2, y2 = PB[sl, t].astype(int)
        kaki = PF[sl, t] if not np.isnan(PF[sl, t, 0]) else np.array([(x1 + x2) / 2, y2])
        if PEMAIN_VISUAL in ("kotak", "keduanya"):
            cv2.rectangle(f, (x1, y1), (x2, y2), col, max(1, TH // 2), cv2.LINE_AA)
        ax = max(8, int(0.55 * (x2 - x1)))
        if PEMAIN_VISUAL in ("elips", "keduanya"):     # lingkaran rebah di lantai, ukurannya ikut lebar badan
            ay = max(3, int(0.28 * ax))
            c = (int(kaki[0]), int(kaki[1]))
            cv2.ellipse(f, c, (ax, ay), 0, 0, 360, (20, 20, 20), TH + 2, cv2.LINE_AA)
            cv2.ellipse(f, c, (ax, ay), 0, 0, 360, col, TH, cv2.LINE_AA)
        if SHOW_SPEED and not np.isnan(SPD_P[sl, t]):
            img = label_kecepatan(SPD_P[sl, t], col)
            x0 = int(kaki[0] - img.width / 2)
            y0 = int(kaki[1] + 0.3 * ax + 6 * SKALA) if PEMAIN_VISUAL != "kotak" else int(y1 - img.height - 6 * SKALA)
            f = tempel_rgba(f, img, x0, y0)
    return f

def zoom(f, z, c):
    """Crop halus (sub-pixel) di sekitar c lalu diperbesar z kali ke ukuran asli."""
    cw, ch = W / z, H / z
    x0 = float(np.clip(c[0] - cw / 2, 0, W - cw)); y0 = float(np.clip(c[1] - ch / 2, 0, H - ch))
    M = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]])
    return cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR)

_BANNER = {}
def banner_smash(v):
    """Panel: SMASH (kuning, miring tebal) | ~325 km/h (putih). Dibuat sekali per angka lalu dipakai ulang."""
    if v not in _BANNER:
        sz = 64 * SKALA
        f1, f2 = font(FONT_BANNER, sz), font(FONT_BANNER, sz)
        t1, t2 = "SMASH", f"~{v:.0f} KM/H"
        b1, b2 = f1.getbbox(t1), f2.getbbox(t2)
        gap, px, py = int(44 * SKALA), int(30 * SKALA), int(14 * SKALA)
        th = max(b1[3], b2[3]) - min(b1[1], b2[1])
        w = (b1[2] - b1[0]) + gap + (b2[2] - b2[0]) + 2 * px
        h = th + 2 * py; gl = max(4, int(6 * SKALA))
        img = PImage.new("RGBA", (w, h + gl), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=int(10 * SKALA), fill=(*WARNA_PANEL, 215))
        d.rectangle([0, h, w - 1, h + gl - 1], fill=(*WARNA_AKSEN, 255))
        top = py - min(b1[1], b2[1])
        d.text((px - b1[0], top), t1, font=f1, fill=(*WARNA_AKSEN, 255))
        xs = px + (b1[2] - b1[0]) + gap
        d.line([(xs - gap // 2 + int(5 * SKALA), py), (xs - gap // 2 - int(5 * SKALA), h - py)], fill=(255, 255, 255, 110), width=max(2, int(3 * SKALA)))
        d.text((xs - b2[0], top), t2, font=f2, fill=(255, 255, 255, 255))
        _BANNER[v] = img
    return _BANNER[v]

def gambar_teks(f, v, al, masuk):
    img = banner_smash(v)
    geser = int((1 - ease_out(masuk)) * 40 * SKALA)   # masuk dari atas sambil muncul
    return tempel_rgba(f, img, (W - img.width) // 2, int(0.05 * H) - geser, al)

berlapangan = sorted([(e - s, (s + e) // 2) for s, e, nd, m in info if m != "tanpa lapangan"], reverse=True)[:4]
ada = np.flatnonzero(~np.isnan(S[:, 0]))
samples = {mid for _, mid in berlapangan} | ({int(ada[int(len(ada) * q)]) for q in (0.33, 0.66)} if len(ada) else set())
samples |= {h["frame_pukul"] + _n(2) for h in SMASH[:4]}   # contoh frame saat smash

def pilih_encoder():
    if PAKAI_NVENC:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "testsrc=size=640x360:rate=25", "-frames:v", "5", "-c:v", "h264_nvenc", "-f", "null", "-"])
        if r.returncode == 0:
            return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "21", "-b:v", "0"], "h264_nvenc (GPU)"
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"], "libx264 (CPU)"

ENC, enc_nama = pilih_encoder()
print("Encoder:", enc_nama)
# frame langsung dikirim ke ffmpeg (tidak ada file mp4v sementara + encode ulang)
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                         "-s", f"{W}x{H}", "-r", f"{FPS}", "-i", "-",
                         *ENC, "-pix_fmt", "yuv420p", f"{OUT}/{VIDEO_OUT}"],
                        stdin=subprocess.PIPE)
cap = cv2.VideoCapture(VIDEO)
i = 0
while True:
    ok, f = cap.read()
    if not ok or i >= N:
        break
    if DEBUG:
        cv2.polylines(f, [ROI[i].astype(np.int32)], True, (0, 160, 0), 1, cv2.LINE_AA)
        for x, y in REJ[i]:
            cv2.drawMarker(f, (int(x), int(y)), (150, 150, 150), cv2.MARKER_TILTED_CROSS, 10, 1)
    f = gambar_court(f, F[i], f"angle {seg_id[i]} | {mode_of[seg_id[i]]}")
    f = gambar_trail(f, S, i, seg_s[i])
    if ADA_H[i] and ada_court[i] and PEMAIN_VISUAL:
        f = gambar_pemain(f, i)
    if ZF[i] > 1.001:                                   # zoom dulu, baru minimap + teks supaya tetap tajam
        f = zoom(f, ZF[i], ZC[i])
    if ADA_H[i] and ada_court[i] and MINIMAP:
        f = gambar_minimap(f, i)
    if TXT[i] is not None:
        f = gambar_teks(f, *TXT[i])
    proc.stdin.write(np.ascontiguousarray(f).tobytes())
    if i in samples:
        cv2.imwrite(f"{OUT}/frame_{i}.jpg", f)
        if SHOW_SAMPLE:
            display(Image(f"{OUT}/frame_{i}.jpg", width=900))
    if i % 1000 == 0:
        print("render frame", i)
    i += 1
cap.release()
proc.stdin.close()
assert proc.wait() == 0, "ffmpeg gagal encode video"
lewat_drive(os.makedirs, OUT_DRIVE, exist_ok=True)
lewat_drive(shutil.copytree, OUT, OUT_DRIVE, dirs_exist_ok=True)
print("\nSelesai. Video:", f"{OUT_DRIVE}/{VIDEO_OUT}")