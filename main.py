from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

from database.db import engine
from database.models import Base

from routes.scan import router as scan_router
from routes.recipe import router as recipe_router
from routes.history import router as history_router

from ml.food_classifier import load_model, retrain_model
from data.food_dataset import RECIPE_RECOMMENDATIONS

app = FastAPI(
    title="FoodLens API",
    description="API deteksi bahan makanan menggunakan Supervised Learning (Random Forest)",
    version="2.0.0"
)

Base.metadata.create_all(bind=engine)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Router
app.include_router(scan_router)
app.include_router(recipe_router)
app.include_router(history_router)


@app.on_event("startup")
async def startup_event():
    """Load model ML saat server start."""
    print("[Startup] Memuat model supervised learning...")
    load_model()
    print("[Startup] Model siap digunakan!")


@app.get("/")
def home():
    return {
        "status": "FoodLens API Running",
        "version": "2.0.0",
        "model": "Supervised Learning - Random Forest Classifier",
        "endpoint_scan": "POST /scan (multipart/form-data, field: file)",
        "endpoint_model_info": "GET /model/info",
        "endpoint_retrain": "POST /model/retrain"
    }


@app.get("/model/info")
def model_info():
    """Informasi model supervised learning yang digunakan."""
    try:
        model_data = load_model()
        return {
            "model_type": "Supervised Learning",
            "algorithm": "Random Forest Classifier",
            "n_classes": len(model_data["classes"]),
            "classes": model_data["classes"],
            "accuracy_test": f"{model_data['accuracy']*100:.1f}%",
            "cv_accuracy": f"{model_data['cv_mean']*100:.1f}% ± {model_data['cv_std']*100:.1f}%",
            "feature_dim": model_data["feature_dim"],
            "features_used": [
                "Mean RGB (3 fitur)",
                "Std RGB (3 fitur)",
                "Histogram RGB 8-bins (24 fitur)",
                "Mean HSV (3 fitur)"
            ],
            "dataset_size": "100+ sampel",
            "total_ingredients": len([k for k in RECIPE_RECOMMENDATIONS.keys() if k != "tidak_diketahui"])
        }
    except Exception as e:
        return {"error": str(e)}


@app.post("/model/retrain")
def retrain(background_tasks: BackgroundTasks):
    """
    Trigger retrain model (background task).
    Gunakan untuk update model setelah menambah data training.
    """
    background_tasks.add_task(retrain_model)
    return {
        "status": "Retrain dimulai di background",
        "message": "Model akan diperbarui. Cek GET /model/info setelah beberapa menit."
    }
