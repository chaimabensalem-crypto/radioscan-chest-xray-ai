
import sqlite3
import json
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO

from backend.predict import predict_image


# ==================================================
# CONFIGURATION
# ==================================================

app = FastAPI(
    title="RadioScan API",
    description="API de classification des radiographies thoraciques",
    version="1.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================================================
# BASE DE DONNEES SQLITE
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "radioscan.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                model TEXT NOT NULL,
                prediction TEXT,
                confidence REAL,
                details TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


# Création automatique de la base de données
init_db()


# ==================================================
# ENREGISTREMENT DES ANALYSES
# ==================================================

def save_analysis(filename, model, result):

    prediction = (
        result.get("prediction")
        or result.get("class_name")
        or result.get("label")
        or result.get("class")
        or "Inconnu"
    )

    confidence = (
        result.get("confidence")
        if result.get("confidence") is not None
        else result.get("probability")
    )

    try:
        confidence = float(confidence) if confidence is not None else None
    except (ValueError, TypeError):
        confidence = None

    created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    details = json.dumps(result, ensure_ascii=False, default=str)

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO analyses (
                filename,
                model,
                prediction,
                confidence,
                details,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            filename,
            model,
            str(prediction),
            confidence,
            details,
            created_at
        ))

        conn.commit()
        analysis_id = cursor.lastrowid

    return analysis_id


# ==================================================
# ROUTES PRINCIPALES
# ==================================================

@app.get("/")
def home():
    return {
        "message": "Bienvenue sur RadioScan Backend",
        "status": "API opérationnelle"
    }


@app.get("/health")
def health():
    return {
        "status": "OK",
        "backend": "FastAPI",
        "database": "SQLite"
    }


# ==================================================
# MODELES IA
# ==================================================

@app.get("/models")
def get_models():
    return {
        "models": [
            {"id": "cnn", "name": "CNN Baseline"},
            {"id": "yolo", "name": "YOLO Classification"},
            {"id": "resnet50", "name": "ResNet50"},
            {"id": "efficientnet", "name": "EfficientNet-B0"}
        ]
    }


# ==================================================
# PREDICTION + ENREGISTREMENT
# ==================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("resnet50")
):

    allowed_models = [
        "cnn",
        "yolo",
        "resnet50",
        "efficientnet"
    ]

    if model_name not in allowed_models:
        raise HTTPException(
            status_code=400,
            detail="Modèle non reconnu."
        )

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Formats acceptés : JPG, JPEG et PNG."
        )

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image trop volumineuse (maximum 10 Mo)."
        )

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")

        result = predict_image(image, model_name)

        names = {
            "cnn": "CNN Baseline",
            "yolo": "YOLO Classification",
            "resnet50": "ResNet50",
            "efficientnet": "EfficientNet-B0"
        }

        if not isinstance(result, dict):
            raise ValueError(
                "Le résultat du modèle doit être un dictionnaire."
            )

        analysis_id = save_analysis(
            file.filename or "image_sans_nom",
            names[model_name],
            result
        )

        return {
            "success": True,
            "analysis_id": analysis_id,
            "model": names[model_name],
            **result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la prédiction : {str(e)}"
        )


# ==================================================
# CONSULTER L'HISTORIQUE
# ==================================================

@app.get("/history")
def get_history():

    with get_connection() as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT *
            FROM analyses
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

    history = []

    for row in rows:
        item = dict(row)
        item["details"] = json.loads(item["details"])
        history.append(item)

    return {
        "success": True,
        "total": len(history),
        "history": history
    }


# ==================================================
# STATISTIQUES DU TABLEAU DE BORD
# ==================================================

@app.get("/dashboard/stats")
def get_dashboard_stats():

    with get_connection() as conn:

        conn.row_factory = sqlite3.Row

        # Nombre total d'analyses
        total = conn.execute("""
            SELECT COUNT(*) AS total
            FROM analyses
        """).fetchone()["total"]

        # Nombre de prédictions NORMAL
        normal = conn.execute("""
            SELECT COUNT(*) AS total
            FROM analyses
            WHERE UPPER(prediction) LIKE '%NORMAL%'
            AND UPPER(prediction) NOT LIKE '%PNEUMONIA%'
        """).fetchone()["total"]

        # Nombre de prédictions PNEUMONIA
        pneumonia = conn.execute("""
            SELECT COUNT(*) AS total
            FROM analyses
            WHERE UPPER(prediction) LIKE '%PNEUMONIA%'
        """).fetchone()["total"]

        # Modèle le plus utilisé
        most_used = conn.execute("""
            SELECT model, COUNT(*) AS total
            FROM analyses
            GROUP BY model
            ORDER BY total DESC
            LIMIT 1
        """).fetchone()

    return {
        "success": True,
        "total_analyses": total,
        "normal": normal,
        "pneumonia": pneumonia,
        "most_used_model": (
            most_used["model"] if most_used else "Aucun"
        ),
        "models_used": 4
    }


# ==================================================
# SUPPRIMER UNE ANALYSE
# ==================================================

@app.delete("/history/{analysis_id}")
def delete_analysis(analysis_id: int):

    with get_connection() as conn:

        cursor = conn.execute(
            "DELETE FROM analyses WHERE id = ?",
            (analysis_id,)
        )

        conn.commit()

    if cursor.rowcount == 0:
        raise HTTPException(
            status_code=404,
            detail="Analyse introuvable."
        )

    return {
        "success": True,
        "message": "Analyse supprimée avec succès."
    }
