
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

# Chemins
BASE_DIR = Path(__file__).resolve().parent.parent
ORIGINAL_DIR = BASE_DIR / "dataset" / "chest_xray"
OUTPUT_DIR = BASE_DIR / "dataset" / "prepared"

# Classes
classes = ["NORMAL", "PNEUMONIA"]

# Créer les dossiers de sortie
for split in ["train", "val"]:
    for category in classes:
        (OUTPUT_DIR / split / category).mkdir(parents=True, exist_ok=True)

# Récupérer les images de train et val
for category in classes:
    images = []

    for split in ["train", "val"]:
        folder = ORIGINAL_DIR / split / category
        images.extend(folder.glob("*.jpeg"))

    # Séparation stratifiée 80% / 20%
    train_images, val_images = train_test_split(
        images,
        test_size=0.20,
        random_state=42
    )

    # Copier les images
    for image in train_images:
        shutil.copy2(image, OUTPUT_DIR / "train" / category / image.name)

    for image in val_images:
        shutil.copy2(image, OUTPUT_DIR / "val" / category / image.name)

    print(f"\n{category}")
    print("Train :", len(train_images))
    print("Validation :", len(val_images))

# Copier le test original
for category in classes:
    source = ORIGINAL_DIR / "test" / category
    destination = OUTPUT_DIR / "test" / category
    destination.mkdir(parents=True, exist_ok=True)

    for image in source.glob("*.jpeg"):
        shutil.copy2(image, destination / image.name)

print("\nPréparation terminée !")
