#  INI HANYA KODE BENTUK UMUM DARI YANG BIASA KAMI PAKAI UNTUK TRAINING.
#  BANYAK VARIASI MODIFIKASI UNTUK TRAINING.
#  


import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)

import os, glob, shutil, zipfile, yaml
from ultralytics import YOLO
from google.colab import drive
drive.mount("/content/drive")

CK = "/content/drive/MyDrive/NEW_TRAIN/court_key_dete"
ZIP_DS = f"{CK}/dataset_court.zip"
START_W = f"{CK}/models/v3-best.pt"
SAVE_W = f"{CK}/models/v4-best.pt"
BACKUP = f"{CK}/runs_backup/court_v4"
EPOCHS, PATIENCE, IMGSZ, BATCH = 60, 15, 960, 16

DS = "/content/court_ds"
shutil.rmtree(DS, ignore_errors=True)
zipfile.ZipFile(ZIP_DS).extractall(DS)
YAML = glob.glob(f"{DS}/**/data.yaml", recursive=True)[0]
cfg = yaml.safe_load(open(YAML))
cfg["path"] = os.path.dirname(YAML)
yaml.safe_dump(cfg, open(YAML, "w"), sort_keys=False)

RUN = "/content/runs/court"

def backup(trainer):
    shutil.copytree(trainer.save_dir, BACKUP, dirs_exist_ok=True)

if os.path.exists(f"{BACKUP}/weights/last.pt"):
    shutil.copytree(BACKUP, RUN, dirs_exist_ok=True)
    model = YOLO(f"{RUN}/weights/last.pt")
    model.add_callback("on_model_save", backup)
    model.train(resume=True)
else:
    model = YOLO(START_W)
    model.add_callback("on_model_save", backup)
    model.train(data=YAML, epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=BATCH,
                optimizer="AdamW", lr0=0.001, lrf=0.05, warmup_epochs=2,
                mosaic=0.0, fliplr=0.5, scale=0.3, translate=0.1, hsv_s=0.6,
                project="/content/runs", name="court", exist_ok=True, workers=2)

shutil.copy(f"{RUN}/weights/best.pt", SAVE_W)
print("Model tersimpan:", SAVE_W)

for nama, w in [("v3", START_W), ("v4", SAVE_W)]:
    r = YOLO(w).val(data=YAML, split="test", imgsz=IMGSZ, batch=8, plots=False, verbose=False)
    print(f"{nama}: pose mAP50 {r.pose.map50:.3f} | mAP50-95 {r.pose.map:.3f}")