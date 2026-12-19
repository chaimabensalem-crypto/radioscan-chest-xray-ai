
from pathlib import Path

import torch
import torch.nn as nn

from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO

from backend.cnn_model import CNN
from backend.efficientnet_model import create_efficientnet


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

DEVICE = torch.device("cpu")

CLASSES = ["NORMAL", "PNEUMONIA"]


# =====================================================
# PREPROCESSING DES IMAGES
# =====================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================================
# STOCKAGE DES MODELES CHARGES
# =====================================================

loaded_models = {}


# =====================================================
# CHARGEMENT DES MODELES PYTORCH
# =====================================================

def load_torch_model(name, model, path):

    if not path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}"
        )

    state_dict = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    loaded_models[name] = model

    return model


# =====================================================
# SELECTION ET CHARGEMENT DU MODELE
# =====================================================

def get_model(name):

    if name in loaded_models:
        return loaded_models[name]

    # CNN BASELINE
    if name == "cnn":

        return load_torch_model(
            name,
            CNN(),
            MODEL_DIR / "cnn_baseline.pth"
        )

    # RESNET50
    elif name == "resnet50":

        model = models.resnet50(weights=None)

        model.fc = nn.Linear(
            model.fc.in_features,
            2
        )

        return load_torch_model(
            name,
            model,
            MODEL_DIR / "resnet50.pth"
        )

    # EFFICIENTNET-B0
    elif name == "efficientnet":

        return load_torch_model(
            name,
            create_efficientnet(),
            MODEL_DIR / "efficientnet_b0.pth"
        )

    # YOLO CLASSIFICATION
    elif name == "yolo":

        # Chemin réel du fichier best.pt
        path = (
            BASE_DIR
            / "results"
            / "yolo"
            / "yolo_cls"
            / "weights"
            / "best.pt"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Modèle YOLO introuvable : {path}"
            )

        model = YOLO(str(path))

        loaded_models[name] = model

        return model

    else:

        raise ValueError(
            f"Modèle inconnu : {name}"
        )


# =====================================================
# PREDICTION
# =====================================================

def predict_image(image: Image.Image, model_name="resnet50"):

    image = image.convert("RGB")

    # -------------------------------------------------
    # PREDICTION YOLO
    # -------------------------------------------------

    if model_name == "yolo":

        model = get_model("yolo")

        result = model.predict(
            source=image,
            imgsz=224,
            device="cpu",
            verbose=False
        )[0]

        probabilities = (
            result.probs.data.cpu().tolist()
        )

        yolo_names = model.names

        scores = {
            str(yolo_names[i]).strip().upper():
            round(float(probabilities[i]) * 100, 2)
            for i in range(len(probabilities))
        }

    # -------------------------------------------------
    # PREDICTION CNN / RESNET50 / EFFICIENTNET
    # -------------------------------------------------

    else:

        model = get_model(model_name)

        image_tensor = transform(image).unsqueeze(0)

        image_tensor = image_tensor.to(DEVICE)

        with torch.no_grad():

            outputs = model(image_tensor)

            probs = torch.softmax(
                outputs,
                dim=1
            )[0]

        scores = {
            CLASSES[i]: round(
                float(probs[i]) * 100,
                2
            )
            for i in range(2)
        }

    # -------------------------------------------------
    # VERIFICATION DES CLASSES
    # -------------------------------------------------

    if set(scores.keys()) != set(CLASSES):

        raise ValueError(
            f"Classes du modèle incorrectes : {list(scores.keys())}"
        )

    # -------------------------------------------------
    # RESULTAT FINAL
    # -------------------------------------------------

    prediction = max(
        scores,
        key=scores.get
    )

    confidence = scores[prediction]

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": scores
    }
