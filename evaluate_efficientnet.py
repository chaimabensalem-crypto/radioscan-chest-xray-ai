
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

# Chemins
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "prepared" / "test"
MODEL_PATH = BASE_DIR / "models" / "efficientnet_b0.pth"

# Prétraitement
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Chargement des données de test
test_data = datasets.ImageFolder(DATA_DIR, transform=transform)
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

# Chargement d'EfficientNet-B0
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features, 2
)

model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Prédictions
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.numpy())

# Affichage des résultats
print("\n===== MATRICE DE CONFUSION =====")
print(confusion_matrix(y_true, y_pred))

print("\n===== RAPPORT DE CLASSIFICATION =====")
print(classification_report(
    y_true,
    y_pred,
    target_names=test_data.classes,
    digits=4
))
