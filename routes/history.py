from fastapi import APIRouter
from sqlalchemy.orm import Session

from database.db import SessionLocal
from database.models import RecipeHistory

router = APIRouter()

@router.get("/history")
def get_history():

    db: Session = SessionLocal()

    data = db.query(
        RecipeHistory
    ).order_by(
        RecipeHistory.id.desc()
    ).all()

    result = []

    for item in data:
        result.append({
            "id": item.id,
            "ingredients": item.ingredients,
            "recipe": item.recipe,
            "created_at": str(item.created_at)
        })

    db.close()

    return result