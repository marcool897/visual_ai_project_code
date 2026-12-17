#  INI HANYA KODE BENTUK UMUM DARI YANG BIASA KAMI PAKAI UNTUK TRAINING.
#  BANYAK VARIASI MODIFIKASI UNTUK TRAINING.
#  

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)

import os, glob, shutil, zipfile, yaml
from ultralytics import YOLO
from google.colab import drive
drive.mount("/content/drive")

SH = "/content/drive/MyDrive/NEW_TRAIN/shuttlecock_dete_train"
ZIP_DS = f"{SH}/dataset_shuttle.zip"
START_W = f"{SH}/models/model v2.pt"
SAVE_W = f"{SH}/models/model v3.pt"
BACKUP = f"{SH}/runs_backup/shuttle_v3"
EPOCHS, PATIENCE, IMGSZ, BATCH = 25, 8, 1280, 8

DS = "/content/shuttle_ds"
shutil.rmtree(DS, ignore_errors=True)
zipfile.ZipFile(ZIP_DS).extractall(DS)
YAML = glob.glob(f"{DS}/**/data.yaml", recursive=True)[0]
cfg = yaml.safe_load(open(YAML))
cfg["path"] = os.path.dirname(YAML)
cfg["nc"], cfg["names"] = 1, ["shuttle"]
yaml.safe_dump(cfg, open(YAML, "w"), sort_keys=False)

RUN = "/content/runs/shuttle"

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
                optimizer="AdamW", lr0=0.0005, lrf=0.1, warmup_epochs=1,
                close_mosaic=5, scale=0.3, hsv_s=0.6,
                project="/content/runs", name="shuttle", exist_ok=True, workers=2)

shutil.copy(f"{RUN}/weights/best.pt", SAVE_W)
print("Model tersimpan:", SAVE_W)

for nama, w in [("v2", START_W), ("v3", SAVE_W)]:
    r = YOLO(w).val(data=YAML, split="test", imgsz=IMGSZ, batch=BATCH, plots=False, verbose=False)
    print(f"{nama}: P {r.box.mp:.3f} | R {r.box.mr:.3f} | mAP50 {r.box.map50:.3f}")