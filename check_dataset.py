
from pathlib import Path

dataset = Path("dataset/chest_xray")

for folder in ["train", "test", "val"]:
    print(f"\n--- {folder.upper()} ---")

    for category in ["NORMAL", "PNEUMONIA"]:
        path = dataset / folder / category

        if path.exists():
            count = len(list(path.glob("*.jpeg")))
            print(f"{category}: {count} images")
        else:
            print(f"{category}: dossier introuvable")

