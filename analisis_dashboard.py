# ============================================================
#  Analisis untuk dashboard website (jalankan SETELAH sel deteksi deteksi_video_smash.py)
#  Baca hasil deteksi (pukulan.csv, pemain_track.csv) lalu tulis:
#    - analytics.json : angka dashboard (pukulan, kecepatan, akselerasi, jarak, posisi + heatmap, tunggal/ganda)
#    - smash.json     : timestamp smash (dibuat ulang kalau run lama belum punya)
#  Lalu (opsional) siapkan folder siap pakai untuk website:
#    NEW_TRAIN/website_hasil/<nama_video>/  ->  hasil.mp4, smash.json, analytics.json
#  Isi folder itu disalin ke  public/results/<nama>/  di proyek website.
# ============================================================
import os, glob, json, shutil
import numpy as np, pandas as pd, cv2
from google.colab import drive
drive.mount('/content/drive')

BASE = "/content/drive/MyDrive/NEW_TRAIN"

# ===== PENGATURAN =====
VIDEO_PATH  = f"{BASE}/video_broadcast/testing.mp4"   # video yang sama dengan di sel deteksi
OUT_ROOT    = f"{BASE}/output"
RUN_DIR     = None     # None = run terbaru video di atas (atau run dari sel deteksi barusan). Bisa diisi path folder run.
EKSPOR_WEBSITE = True  # siapkan folder website_hasil/<nama_video>/ berisi hasil.mp4 + smash.json + analytics.json
WEB_DIR     = f"{BASE}/website_hasil"
LOMPAT_SEBELUM_DTK = 1.5   # tombol timestamp melompat ke sekian detik sebelum kontak raket
LANGKAH_MAKS_M = 0.5       # perpindahan pemain > 0.5 m dalam 1 frame = salah deteksi, tidak dihitung ke jarak
AKSEL_MAKS = 15.0          # akselerasi > 15 m/s² tidak masuk akal (salah deteksi), dibuang
SEL_HEATMAP_M = 1.0        # ukuran kotak heatmap (meter)
# ======================

SLOT_KE_PEMAIN = {0: "P1", 1: "P3", 2: "P2", 3: "P4"}            # slot pipeline -> nama di dashboard
POSISI_KE_PEMAIN = {"atas1": "P1", "atas2": "P3", "bawah1": "P2", "bawah2": "P4"}
STEM = os.path.splitext(os.path.basename(VIDEO_PATH))[0].replace(" ", "_")

def cari_run():
    if RUN_DIR:
        return RUN_DIR
    od = globals().get("OUT_DRIVE")                                  # dari sel deteksi di runtime yang sama
    if od and os.path.exists(f"{od}/pukulan.csv"):
        return od
    c = sorted(d for d in glob.glob(f"{OUT_ROOT}/{STEM}/tracknet_*")
               if os.path.exists(f"{d}/pukulan.csv") and os.path.exists(f"{d}/pemain_track.csv"))
    assert c, f"Belum ada hasil deteksi (pukulan.csv + pemain_track.csv) di {OUT_ROOT}/{STEM}. Jalankan sel deteksi dulu."
    return c[-1]

def angka(v, nd=1):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)

def waktu_str(dtk):
    m, d = divmod(max(0.0, float(dtk)), 60)
    return f"{int(m):02d}:{d:05.2f}"

def info_video(run):
    """fps, jumlah frame, resolusi, path video hasil."""
    vids = sorted(glob.glob(f"{run}/*.mp4"))
    assert vids, f"Video hasil (.mp4) tidak ada di {run}"
    cap = cv2.VideoCapture(vids[0])
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(3)); h = int(cap.get(4))
    cap.release()
    return fps, n, w, h, vids[0]

def statistik_pemain(d, fps):
    """d = baris pemain_track.csv satu slot, urut frame. Hasil: kecepatan, akselerasi, jarak, posisi, heatmap."""
    d = d.sort_values("frame")
    f = d["frame"].to_numpy(); xy = d[["x_m", "y_m"]].to_numpy(float)
    v = d["kecepatan_kmh"].to_numpy(float)
    nyambung = np.diff(f) == 1                                        # pasangan frame berurutan
    # jarak: jumlah langkah antar frame berurutan, langkah > LANGKAH_MAKS_M dianggap salah deteksi
    lang = np.hypot(*np.diff(xy, axis=0).T)
    jarak = float(np.nansum(np.where(nyambung & (lang < LANGKAH_MAKS_M), lang, 0.0)))
    # kecepatan: p95 = kecepatan tinggi yang wajar (puncak tanpa lonjakan salah deteksi)
    vv = v[np.isfinite(v)]
    v_p95 = np.percentile(vv, 95) if len(vv) else np.nan
    v_rata = vv.mean() if len(vv) else np.nan
    # akselerasi: perubahan kecepatan (m/s) per detik, dihaluskan 0.3 dtk, p95 dari nilai mutlak
    ms = pd.Series(v / 3.6).rolling(max(1, int(round(0.3 * fps))) | 1, center=True, min_periods=1).median().to_numpy()
    a = np.abs(np.diff(ms)) * fps
    a = a[nyambung & np.isfinite(a) & (a <= AKSEL_MAKS)]
    a_p95 = np.percentile(a, 95) if len(a) else np.nan
    # posisi rata-rata + heatmap (kotak SEL_HEATMAP_M meter)
    ok = np.isfinite(xy).all(1)
    pos = np.median(xy[ok], axis=0) if ok.any() else None
    heat = []
    if ok.sum() >= 10:
        ex = np.arange(-1.5, 6.1 + 1.5 + 1e-6, SEL_HEATMAP_M); ey = np.arange(-2.0, 13.4 + 2.0 + 1e-6, SEL_HEATMAP_M)
        P_ok = xy[ok]
        H, _, _ = np.histogram2d(P_ok[:, 0], P_ok[:, 1], bins=[ex, ey])
        ix = np.clip(np.digitize(P_ok[:, 0], ex) - 1, 0, len(ex) - 2)
        iy = np.clip(np.digitize(P_ok[:, 1], ey) - 1, 0, len(ey) - 2)
        if H.max() > 0:
            Hn = H / H.max()
            for i, j in sorted(zip(*np.nonzero(Hn >= 0.15)), key=lambda ij: -Hn[ij])[:15]:
                c = P_ok[(ix == i) & (iy == j)].mean(axis=0)      # titik = rata-rata posisi asli di kotak itu
                heat.append({"x": round(float(c[0]), 2), "y": round(float(c[1]), 2), "w": round(float(Hn[i, j]), 2)})
    return {
        "kecepatan_kmh": angka(v_p95), "kecepatan_rata_kmh": angka(v_rata),
        "akselerasi_ms2": angka(a_p95, 2), "jarak_m": angka(jarak, 0),
        "posisi_rata": None if pos is None else {"x": round(float(pos[0]), 2), "y": round(float(pos[1]), 2)},
        "heatmap": heat, "frame_terdeteksi": int(len(d)),
    }

def buat_analytics(run):
    fps, n, w, h, video = info_video(run)
    puk = pd.read_csv(f"{run}/pukulan.csv")
    puk["smash"] = puk["smash"].astype(str).str.lower().eq("true")
    puk["P"] = puk["pemain"].map(POSISI_KE_PEMAIN)
    pem = pd.read_csv(f"{run}/pemain_track.csv")
    pem["P"] = pem["slot"].map(SLOT_KE_PEMAIN)

    # tunggal / ganda: slot ke-2 tiap sisi (P3, P4) cukup sering terisi = ganda
    n12 = int(pem["slot"].isin([0, 2]).sum()); n34 = int(pem["slot"].isin([1, 3]).sum())
    mode = "ganda" if n12 and n34 / n12 >= 0.25 else "tunggal"

    pemain = {}
    for P in ["P1", "P2", "P3", "P4"]:
        d = pem[pem["P"] == P]
        if not len(d) and P in ("P3", "P4") and mode == "tunggal":
            continue
        st = statistik_pemain(d, fps) if len(d) else {"kecepatan_kmh": None, "kecepatan_rata_kmh": None,
              "akselerasi_ms2": None, "jarak_m": None, "posisi_rata": None, "heatmap": [], "frame_terdeteksi": 0}
        st["pukulan"] = int((puk["P"] == P).sum()); st["smash"] = int(((puk["P"] == P) & puk["smash"]).sum())
        pemain[P] = st

    pukulan = []
    for _, r in puk.sort_values("frame_pukul").iterrows():
        t = r["frame_pukul"] / fps
        pukulan.append({"detik": round(t, 2), "detik_lompat": round(max(0.0, t - LOMPAT_SEBELUM_DTK), 2),
                        "pemain": r["P"] if isinstance(r["P"], str) else "P1", "smash": bool(r["smash"]),
                        "kecepatan_kmh": angka(r.get("kecepatan_kmh"), 0)})

    analytics = {"versi": 1, "fps": round(float(fps), 3), "durasi_detik": round(n / fps, 2), "mode": mode,
                 "total_pukulan": int(len(puk)), "total_smash": int(puk["smash"].sum()),
                 "pemain": pemain, "pukulan": pukulan}

    # smash.json (format sama dengan sel deteksi); dibuat kalau run lama belum punya
    if not os.path.exists(f"{run}/smash.json"):
        sm = puk[puk["smash"]].sort_values("frame_pukul")
        smash = {"video": os.path.basename(video), "fps": round(float(fps), 3), "durasi_detik": round(n / fps, 2),
                 "resolusi": [w, h], "jumlah_smash": int(len(sm)), "smash": [{
                     "no": i + 1, "detik": round(r["frame_pukul"] / fps, 2), "waktu": waktu_str(r["frame_pukul"] / fps),
                     "detik_lompat": round(max(0.0, r["frame_pukul"] / fps - LOMPAT_SEBELUM_DTK), 2),
                     "frame": int(r["frame_pukul"]), "pemain": r["pemain"], "kecepatan_kmh": angka(r["kecepatan_kmh"], 0),
                     "akhir": r["akhir"] if isinstance(r["akhir"], str) else None, "perkiraan": r["akhir"] == "perkiraan",
                     "terbang_detik": angka(r["terbang_dtk"], 2), "jarak_m": angka(r["jarak_m"], 1)}
                     for i, (_, r) in enumerate(sm.iterrows())]}
        with open(f"{run}/smash.json", "w") as fh:
            json.dump(smash, fh, indent=2, ensure_ascii=False)
        print("smash.json dibuat (run lama belum punya)")
    with open(f"{run}/analytics.json", "w") as fh:
        json.dump(analytics, fh, indent=2, ensure_ascii=False)
    return analytics, video

RUN = cari_run()
print("Hasil deteksi:", RUN)
A, VIDEO_HASIL = buat_analytics(RUN)

print(f"\nDurasi {A['durasi_detik']} dtk | {A['mode'].upper()} | total pukulan {A['total_pukulan']} | smash {A['total_smash']}")
print(f"{'':<4}{'pukulan':>8}{'smash':>7}{'kec p95':>9}{'aksel':>8}{'jarak':>8}  posisi rata-rata")
for P, s in A["pemain"].items():
    f = lambda v, u="": "-" if v is None else f"{v}{u}"
    pos = s["posisi_rata"]
    pos_txt = "-" if pos is None else "x %.1f m, y %.1f m" % (pos["x"], pos["y"])
    print(f"{P:<4}{s['pukulan']:>8}{s['smash']:>7}{f(s['kecepatan_kmh']):>9}{f(s['akselerasi_ms2']):>8}"
          f"{f(s['jarak_m'], ' m'):>8}  {pos_txt}")
print(f"\nanalytics.json disimpan di {RUN}")

if EKSPOR_WEBSITE:
    tujuan = f"{WEB_DIR}/{STEM}"
    os.makedirs(tujuan, exist_ok=True)
    shutil.copy(VIDEO_HASIL, f"{tujuan}/hasil.mp4")
    shutil.copy(f"{RUN}/smash.json", f"{tujuan}/smash.json")
    shutil.copy(f"{RUN}/analytics.json", f"{tujuan}/analytics.json")
    print(f"\nFolder website siap: {tujuan}")
    print(f"  Download 3 file di dalamnya, taruh di proyek website:  public/results/{STEM}/")
    print(f"  Lalu di .env.local:  NEXT_PUBLIC_SAMPLE_RESULT=/results/{STEM}")