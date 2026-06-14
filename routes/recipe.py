from fastapi import APIRouter
from sqlalchemy.orm import Session
from database.db import SessionLocal
from database.models import RecipeHistory
from datetime import datetime

router = APIRouter()

@router.post("/recipe")
async def recipe(data: dict):
    ingredients = data.get("ingredients", "")

    db: Session = SessionLocal()

    history = RecipeHistory(
        ingredients=ingredients,
        recipe="Gunakan endpoint /scan untuk analisis gambar",
        created_at=str(datetime.now())
    )

    db.add(history)
    db.commit()
    db.close()

    return {
        "message": "Gunakan endpoint /scan dengan upload gambar bahan makanan"
    }