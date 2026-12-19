
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder

# Chemin du dataset préparé
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "prepared"

# Transformations des images
preprocessing = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Chargement du dataset
train_dataset = ImageFolder(
    DATASET_DIR / "train",
    transform=preprocessing
)

val_dataset = ImageFolder(
    DATASET_DIR / "val",
    transform=preprocessing
)

test_dataset = ImageFolder(
    DATASET_DIR / "test",
    transform=preprocessing
)

# Vérification
print("Classes :", train_dataset.classes)
print("Nombre d'images train :", len(train_dataset))
print("Nombre d'images val :", len(val_dataset))
print("Nombre d'images test :", len(test_dataset))

# Tester une image
image, label = train_dataset[0]

print("\nDimensions de l'image :", image.shape)
print("Label :", label)
print("Prétraitement réussi !")
