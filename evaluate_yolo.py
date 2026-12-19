
from pathlib import Path
from ultralytics import YOLO

# Chemins
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "prepared"
MODEL_PATH = BASE_DIR / "results" / "yolo" / "yolo_cls" / "weights" / "best.pt"

# Charger le meilleur modèle
model = YOLO(str(MODEL_PATH))

# Évaluation sur les images de test
metrics = model.val(
    data=str(DATASET_DIR),
    split="test",
    imgsz=224,
    batch=8,
    device="cpu",
    workers=0,
    plots=True
)

# Afficher les résultats
print("\n===== RESULTATS YOLO SUR TEST =====")
print("Accuracy Top-1 :", metrics.top1)
print("Accuracy Top-5 :", metrics.top5)
