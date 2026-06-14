from fastapi import APIRouter, UploadFile, File, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime

from database.db import SessionLocal
from database.models import RecipeHistory
from ml.food_classifier import predict_ingredient

router = APIRouter()


@router.post("/scan")
async def scan(file: UploadFile = File(...)):
    """
    Scan gambar bahan makanan menggunakan Supervised Learning.
    
    Menggunakan Random Forest Classifier yang dilatih dengan dataset
    bahan makanan Indonesia (35 kelas, 100+ sampel training).
    
    Returns:
        result: teks hasil analisis (kompatibel dengan Flutter)
        bahan_terdeteksi: nama bahan yang terdeteksi
        confidence: tingkat kepercayaan (%)
        top3_prediksi: 3 prediksi teratas
        resep: detail resep yang direkomendasikan
        model_info: informasi model ML
    """
    # Validasi format file
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Format file tidak valid. Gunakan JPEG/PNG."
        )

    image_bytes = await file.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File kosong.")

    # Prediksi menggunakan supervised learning
    prediction = predict_ingredient(image_bytes)

    # Simpan ke history database
    db: Session = SessionLocal()
    try:
        history = RecipeHistory(
            ingredients=prediction["bahan_terdeteksi"],
            recipe=prediction["result"],
            created_at=str(datetime.now())
        )
        db.add(history)
        db.commit()
    finally:
        db.close()

    return prediction
