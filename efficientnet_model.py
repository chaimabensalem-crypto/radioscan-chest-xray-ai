
import torch.nn as nn
from torchvision import models


def create_efficientnet():
    # Construire EfficientNet-B0 sans télécharger les poids préentraînés
    model = models.efficientnet_b0(weights=None)

    # Reproduire la dernière couche utilisée pendant l'entraînement
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        2
    )

    return model
