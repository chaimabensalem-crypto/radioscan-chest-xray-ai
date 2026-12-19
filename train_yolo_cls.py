
from pathlib import Path
from ultralytics import YOLO

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "prepared"
RESULTS_DIR = BASE_DIR / "results" / "yolo"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Vérification du dataset
assert (DATASET_DIR / "train").exists(), "Dossier train introuvable"
assert (DATASET_DIR / "val").exists(), "Dossier val introuvable"

# Chargement du modèle YOLO Classification
model = YOLO("yolo11n-cls.pt")

# Entraînement
model.train(
    data=str(DATASET_DIR),
    epochs=10,
    imgsz=224,
    batch=8,
    device="cpu",
    workers=0,
    project=str(RESULTS_DIR),
    name="yolo_cls",
    patience=5,
    seed=42,
    plots=True
)

print("\nEntraînement YOLO terminé !")
