# visual_ai_project_code# Badminton AI: Analisis Video Badminton Otomatis

Proyek tugas kuliah Binus (non-komersial). Sistem ini menerima video pertandingan badminton, lalu secara otomatis
mendeteksi lapangan, pemain, dan shuttlecock, menemukan setiap smash beserta kecepatannya, dan menghasilkan
video beranotasi serta data analitik untuk ditampilkan di website.

Website (frontend) ada di repo terpisah: `badminton-ai-web`.

---

## Fitur

| Fitur | Keterangan singkat |
| --- | --- |
| Deteksi lapangan | Titik kunci (keypoint) lapangan dideteksi, lalu dipetakan ke ukuran asli lapangan dalam meter |
| Tracking shuttlecock | Shuttle dilacak dari beberapa frame sekaligus, jadi tetap terdeteksi walau buram karena cepat |
| Deteksi dan tracking pemain | Pemain diberi ID tetap, wasit dan penonton dibuang otomatis |
| Tunggal / ganda | Mode pertandingan dikenali otomatis per potongan kamera |
| Deteksi pukulan | Setiap pukulan dikenali dari perubahan arah lintasan shuttle di dekat pemain |
| Deteksi smash | Smash dibedakan dari pukulan lain memakai pose pemain dan lintasan shuttle |
| Kecepatan smash | Kecepatan rata-rata shuttle (km/h) dihitung dalam satuan meter sungguhan |
| Efek zoom + banner | Saat smash, video zoom ke pemain dan menampilkan kecepatan smash di tengah atas |
| Minimap | Tampilan lapangan dari atas dengan posisi pemain |
| Multi-angle | Video kompilasi dengan banyak potongan kamera dipecah dan diproses per angle |
| Analitik pemain | Kecepatan lari, akselerasi, jarak tempuh, posisi rata-rata, heatmap, jumlah pukulan dan smash |
| Output untuk website | `hasil.mp4`, `smash.json` (timestamp smash), `analytics.json` (data dashboard) |
| Cache | Video yang sama diproses ulang jauh lebih cepat |

---

## Isi repo

```
.
├── models/                  file model (court, shuttle)
├── Training_Code/
│   ├── Court_Training.py    training model keypoint lapangan
│   └── shuttle_training.py  training model deteksi shuttle
├── video_proccessing.py     pipeline utama: deteksi, smash, render video, smash.json
├── analisis_dashboard.py    hitung analitik, tulis analytics.json, siapkan folder hasil untuk website
└── README.md
```

| File | Fungsi |
| --- | --- |
| `video_proccessing.py` | Dijalankan pertama. Membaca video, menjalankan semua model, mendeteksi smash, merender video hasil, menulis `smash.json` dan CSV hasil tracking |
| `analisis_dashboard.py` | Dijalankan setelahnya. Membaca CSV hasil, menghitung statistik pemain, menulis `analytics.json`, lalu menyalin video dan JSON ke satu folder untuk website |
| `Training_Code/Court_Training.py` | Training model keypoint lapangan (YOLO pose) |
| `Training_Code/shuttle_training.py` | Training model deteksi shuttle per frame (YOLO detect), dipakai sebagai pembanding |
| `models/` | Bobot model yang dipakai pipeline |

### Model

| Model | Arsitektur | Dipakai untuk |
| --- | --- | --- |
| Court v4 + `court_layout.json` | YOLO pose | Keypoint lapangan + posisi tiap keypoint dalam meter |
| `shuttle.pt` | Model multi-frame berbasis heatmap + model pengisi celah lintasan, dalam 1 file | Tracking shuttle |
| Pose pemain | YOLO pose (unduh otomatis) | Deteksi dan pose pemain |

---

## Cara pakai (Google Colab)

1. Runtime GPU, mount Google Drive.
2. Taruh model di Drive sesuai path di bagian pengaturan `video_proccessing.py`.
3. Isi `VIDEO_PATH`, jalankan `video_proccessing.py`.
4. Jalankan `analisis_dashboard.py`.
5. Hasil ada di `NEW_TRAIN/output/<video>/<run>/`, folder siap website di `NEW_TRAIN/website_hasil/<video>/`.

---

## Algoritma dan logika

### 1. Lapangan: keypoint + homography

- Model YOLO pose mendeteksi keypoint lapangan di video.
- **Homography (RANSAC)**: titik di gambar dipasangkan dengan posisi aslinya dalam meter (`court_layout.json`),
  lalu dihitung matriks yang mengubah piksel ke koordinat lapangan (meter) dan sebaliknya.
  Titik yang meleset dibuang oleh RANSAC.
- **Refine per frame**: homography diperhalus antar frame supaya tidak bergetar, dan kamera yang bergerak tetap terlacak.
- **Pemisahan angle**: video kompilasi dipotong per pergantian kamera. Tiap angle dikelompokkan menjadi diam, bergerak,
  atau tanpa lapangan (close-up, replay). Angle tanpa lapangan tidak dianalisis.

Semua perhitungan jarak dan kecepatan memakai meter hasil homography, bukan piksel.

### 2. Shuttlecock: model multi-frame + tracking

Shuttle bergerak sangat cepat, sehingga di satu frame sering terlihat buram, berupa garis tipis, atau tertutup pemain.
Karena itu shuttle tidak dicari dari satu frame saja.

- **Model multi-frame berbasis heatmap** (`shuttle.pt`): input berupa beberapa frame berurutan ditambah gambar latar
  (median beberapa frame, jadi benda diam seperti lapangan dan penonton bisa dibedakan dari benda bergerak).
  Arsitekturnya encoder-decoder (U-Net). Output-nya bukan kotak, tapi **heatmap**: peta peluang posisi shuttle
  di setiap frame. Titik paling terang di heatmap = posisi shuttle.
- **Kandidat**: titik heatmap di atas ambang dipilih sebagai kandidat, hanya di area lapangan
  (ROI dari keypoint, diperpanjang ke atas untuk shuttle yang tinggi). Benda yang diam terlalu lama (lampu, logo) dibuang.
- **Tracking**: kandidat disambung menjadi lintasan dengan gating jarak, jadi lompatan yang tidak masuk akal ditolak.
- **Model pengisi celah lintasan**: frame yang shuttle-nya hilang (tertutup badan atau raket) diisi oleh model kedua
  yang membaca pola lintasan di frame sebelum dan sesudahnya.
- **Pembuangan outlier**: titik dibuang kalau jauh dari tetangganya **dan** jauh dari prediksi arah geraknya.
  Dua syarat ini mencegah ujung lintasan yang cepat ikut terbuang.
- **Smoothing**: lintasan dihaluskan untuk trail di video dan perhitungan kecepatan.

Kedua model dan kode arsitekturnya digabung menjadi satu file `shuttle.pt` supaya mudah dipindah dan dipakai.

### 3. Pemain: pose + tracking

- Model YOLO pose mendeteksi orang dan titik-titik tubuhnya.
- **Tracking ala ByteTrack** (implementasi sendiri): deteksi berskor tinggi dan rendah dicocokkan ke track lama
  berdasarkan IoU, sehingga ID pemain tetap walau sempat tertutup.
- Posisi pemain = titik kaki yang dipetakan ke lapangan lewat homography. Orang di luar area lapangan
  (wasit, hakim garis, penonton) dibuang.
- Pemain diberi slot berdasarkan sisi lapangan (atas dan bawah net).
- **Tunggal / ganda**: per angle, dianggap ganda kalau pemain kedua di tiap sisi muncul cukup sering.

### 4. Deteksi pukulan

Pukulan dikenali dari **perubahan arah atau kecepatan lintasan shuttle yang tajam** yang terjadi di dekat
badan bagian atas salah satu pemain.

### 5. Deteksi smash

Sebuah pukulan dianggap smash kalau:

- **Pose overhead**: pergelangan tangan pemain berada di atas kepala saat memukul.
- **Arah**: shuttle menyeberang net ke sisi lawan dengan lintasan menukik.
- **Jarak dan waktu terbang** masuk akal untuk smash (tidak terlalu jauh dan tidak terlalu lama).
- **Kecepatan rata-rata** berada di rentang kecepatan smash.

Detail:

- **Frame kontak** = frame saat pergelangan tangan pemain paling tinggi.
- **Titik akhir** dicari berurutan:
  1. **Jatuh**: shuttle diam di lantai sisi lawan.
  2. **Dikembalikan**: pukulan berikutnya oleh lawan.
  3. **Perkiraan**: titik terakhir lintasan, kalau video terpotong atau shuttle hilang.

### 6. Kecepatan smash

```
kecepatan = jarak 3D dari titik kontak ke titik akhir / waktu terbang
```

- Jarak horizontal diambil dari posisi di lapangan (meter), tinggi titik kontak diperkirakan dari tinggi smash umumnya.
- Hasilnya adalah **kecepatan rata-rata** selama terbang, bukan kecepatan awal. Shuttle melambat sangat cepat
  karena hambatan udara, jadi kecepatan rata-rata selalu jauh di bawah rekor kecepatan awal smash.

### 7. Video hasil

- **Zoom**: saat smash, frame di-zoom halus ke arah pemain yang melakukan smash.
- **Banner**: kecepatan smash ditampilkan di tengah atas video.
- **Trail shuttle**, lingkaran di bawah kaki pemain, dan **minimap** lapangan.

### 8. Analitik (`analytics.json`)

| Data | Cara hitung |
| --- | --- |
| Kecepatan lari tertinggi | Persentil atas kecepatan pemain, supaya lonjakan karena salah deteksi tidak ikut |
| Akselerasi | Perubahan kecepatan setelah dihaluskan, dengan batas atas untuk membuang nilai tidak wajar |
| Jarak tempuh | Jumlah langkah antar frame, langkah yang terlalu jauh dianggap salah deteksi dan dilewati |
| Posisi rata-rata | Median posisi pemain di lapangan (meter) |
| Heatmap | Lapangan dibagi kotak, bobot = lama pemain berada di kotak itu |
| Pukulan dan smash | Jumlah per pemain, beserta timestamp |

### 9. Cache

Hasil deteksi disimpan per video. Kunci cache = nama file + sidik isi file (MD5),
jadi video yang sama tidak perlu diproses ulang dari awal.

---

## Proses training

### Model lapangan (court keypoint)

Model ini dilatih sendiri dari dataset lapangan badminton berlabel keypoint.

1. **Versi awal (v1 sampai v3)**: training YOLO pose dari dataset gabungan beberapa sumber.
2. **Diagnosa**: error dihitung per keypoint dan per sumber dataset. Ditemukan sebagian label tidak cocok
   dengan bentuk lapangan (salah klik, salah nomor titik, titik di luar frame diklik di pinggir gambar).
3. **Perbaikan label otomatis**: setiap gambar dicocokkan ke lapangan ideal memakai homography RANSAC.
   - Titik yang meleset tapi posisi benarnya ada di dalam gambar dipindah ke posisi yang benar.
   - Titik yang sebenarnya di luar frame ditandai tidak terlihat.
   - Gambar yang tidak bisa diperbaiki otomatis tidak dipakai.
4. **v4**: fine-tune dari v3 dengan label hasil perbaikan.

Pengaturan penting di `Court_Training.py`:

- **Fine-tune** dari model sebelumnya, bukan dari nol.
- **Resolusi tinggi**, karena titik lapangan kecil di video Full HD.
- **Mosaic dimatikan**: mosaic memotong lapangan, padahal model perlu melihat lapangan utuh.
- **Flip kiri-kanan aktif**, aman karena pasangan titik kiri-kanan (`flip_idx`) sudah benar.
- **Early stopping**: berhenti otomatis kalau tidak membaik.
- **Backup tiap epoch ke Drive**, lanjut otomatis kalau Colab terputus.

Evaluasi: pose mAP di test set, ditambah error per keypoint dalam piksel.

### Model shuttle (deteksi per frame)

Model deteksi shuttle per frame (YOLO) dilatih sendiri sebagai percobaan dan pembanding.

1. **Ekstraksi frame + pseudo-label**: frame diambil dari beberapa video broadcast (turnamen dan venue berbeda),
   diberi label awal otomatis oleh model sebelumnya (dibatasi ke area lapangan dari model court),
   lalu dikoreksi manual di Roboflow.
2. **Model v2 ke v3**: fine-tune YOLO dengan resolusi tinggi karena shuttle sangat kecil di frame.
3. **Hard negative**: frame tempat model salah mendeteksi benda lain sebagai shuttle ditambahkan sebagai
   contoh negatif (gambar tanpa label shuttle).
4. **Evaluasi berdasarkan jarak**: prediksi dianggap benar kalau titik tengahnya cukup dekat dengan label,
   karena untuk tracking yang penting posisi, bukan bentuk kotak.

Pengaturan penting di `shuttle_training.py`:

- **Fine-tune** dari model v2.
- **Resolusi tinggi** untuk objek kecil.
- **Mosaic aktif**, dimatikan di epoch terakhir supaya model menyesuaikan ke gambar utuh.
- **Backup tiap epoch ke Drive**.

### Kenapa pipeline akhir memakai model multi-frame

Model YOLO hasil training melihat satu frame saja. Di momen paling penting, yaitu saat smash, shuttle paling cepat
sehingga paling buram, dan di situ deteksi per frame paling sering hilang. Dari hasil training dan perbandingan:

- **Eksperimen input multi-frame**: input YOLO diganti beberapa frame hitam-putih yang ditumpuk menjadi satu gambar,
  supaya benda bergerak terlihat berbeda dari benda diam. Ini menguji ide bahwa informasi gerak membantu menemukan shuttle.
- **Perbandingan di video yang sama**: model multi-frame berbasis heatmap menghasilkan lintasan yang jauh lebih lengkap
  di sekitar smash, ditambah model pengisi celah untuk frame yang tertutup. Hasil deteksi smash jadi lebih akurat.

Karena itu pipeline akhir memakai `shuttle.pt` (model multi-frame), sedangkan model YOLO hasil training sendiri
menjadi bagian dari proses riset dan pembanding.

---

## Dataset

| Dataset | Dipakai untuk | Link |
| --- | --- | --- |
| Court keypoint | Training model lapangan | (isi link) |
| Shuttle | Training model shuttle | (isi link) |
| Video uji | Testing pipeline | (isi link) |

---

## Sumber dan referensi

- Ultralytics YOLO (court keypoint, shuttle, dan pose pemain): https://github.com/ultralytics/ultralytics (AGPL-3.0)
- Model shuttle multi-frame (`shuttle.pt`) memakai bobot TrackNetV3 dan InpaintNet dari
  https://github.com/qaz812345/TrackNetV3, berdasarkan metode TrackNet (Huang dkk., 2019)
- ByteTrack (ide tracking pemain): https://github.com/ifzhang/ByteTrack
- Roboflow (pelabelan dataset): https://roboflow.com

Proyek ini dibuat untuk tugas kuliah dan tidak digunakan untuk tujuan komersial.