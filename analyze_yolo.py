
from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_DIR = BASE_DIR / "dataset" / "prepared" / "test"
MODEL_PATH = BASE_DIR / "results" / "yolo" / "yolo_cls" / "weights" / "best.pt"

model = YOLO(str(MODEL_PATH))

y_true = []
y_pred = []

classes = ["NORMAL", "PNEUMONIA"]

for class_name in classes:
    folder = TEST_DIR / class_name

    for image_path in folder.glob("*"):
        if not image_path.is_file():
            continue

        result = model.predict(str(image_path), imgsz=224, device="cpu", verbose=False)[0]

        predicted_class = result.probs.top1

        y_true.append(classes.index(class_name))
        y_pred.append(predicted_class)

print("\n===== MATRICE DE CONFUSION =====")
print(confusion_matrix(y_true, y_pred))

print("\n===== RAPPORT DE CLASSIFICATION =====")
print(classification_report(
    y_true,
    y_pred,
    target_names=classes,
    digits=4
))
