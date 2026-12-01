"""Ultralytics YOLO ile NEU-DET hata tespiti (her hatanın yerini kutuyla bulmak)."""

from pathlib import Path

from ultralytics import YOLO

from train_classifier import get_device
from voc_to_yolo import write_data_yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_DIR / "data" / "yolo" / "data.yaml"
RUNS_DIR = PROJECT_DIR / "runs"
MODEL_DIR = PROJECT_DIR / "models"

BASE_MODEL = "yolo11n.pt"   # COCO'da eğitilmiş en küçük YOLO11 modeli (n = nano)
EPOCHS = 50
IMG_SIZE = 640
BATCH = 16
SEED = 42


def main():
    # data.yaml içindeki klasör yolunu güncelle (proje klasörü taşınırsa eski yol bozulur)
    write_data_yaml()

    device = str(get_device())   # "mps", "cuda" ya da "cpu"
    print("Cihaz:", device)

    model = YOLO(BASE_MODEL)     # transfer learning: hazır ağırlıklarla başla
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=device,
        seed=SEED,
        patience=15,             # val sonucu 15 epoch iyileşmezse erken dur
        fliplr=0.5,              # yatay aynalama (hata yönü önemsiz)
        flipud=0.5,              # dikey aynalama (EDA'da güvenli bulduk)
        project=str(RUNS_DIR),
        name="yolo_neu",
        exist_ok=True,
        plots=True,
    )

    best = Path(model.trainer.best)
    MODEL_DIR.mkdir(exist_ok=True)
    target = MODEL_DIR / "yolo_best.pt"
    target.write_bytes(best.read_bytes())
    print("En iyi model kopyalandı:", target)


if __name__ == "__main__":
    main()
