"""
Supervised Learning Model untuk Klasifikasi Bahan Makanan.

Menggunakan Random Forest Classifier dengan fitur:
- Warna rata-rata (R, G, B)
- Histogram warna (bins 8 per channel)
- Saturation rata-rata (HSV)

Pipeline:
  1. Ekstraksi fitur warna dari gambar
  2. Normalisasi fitur
  3. Prediksi kelas (nama bahan makanan)
  4. Probabilitas kepercayaan
"""

import numpy as np
from PIL import Image
import io
import os
import pickle

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score

# Import dataset
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.food_dataset import get_training_arrays, RECIPE_RECOMMENDATIONS

# Path model tersimpan
MODEL_PATH = os.path.join(os.path.dirname(__file__), "saved_model.pkl")


# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────
def extract_features(image_bytes: bytes) -> np.ndarray:
    """
    Ekstraksi fitur warna dari gambar.
    
    Fitur yang diekstrak:
    - Mean RGB (3 fitur)
    - Std RGB (3 fitur)
    - Histogram RGB bins-8 (24 fitur)
    - Mean HSV (3 fitur)
    Total: 33 fitur
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((64, 64))  # Resize untuk konsistensi

    arr = np.array(img, dtype=np.float32)

    # Mean dan std per channel
    mean_rgb = arr.mean(axis=(0, 1))  # [R, G, B]
    std_rgb  = arr.std(axis=(0, 1))

    # Histogram 8 bins per channel (normalized)
    hist_r = np.histogram(arr[:, :, 0], bins=8, range=(0, 255))[0].astype(np.float32)
    hist_g = np.histogram(arr[:, :, 1], bins=8, range=(0, 255))[0].astype(np.float32)
    hist_b = np.histogram(arr[:, :, 2], bins=8, range=(0, 255))[0].astype(np.float32)
    hist_r = hist_r / hist_r.sum()
    hist_g = hist_g / hist_g.sum()
    hist_b = hist_b / hist_b.sum()

    # Konversi ke HSV untuk saturation
    img_hsv = img.convert("HSV") if hasattr(img, "convert") else img
    try:
        arr_hsv = np.array(img.convert("HSV"), dtype=np.float32)
        mean_hsv = arr_hsv.mean(axis=(0, 1))
    except Exception:
        mean_hsv = np.array([0.0, 0.0, 0.0])

    features = np.concatenate([
        mean_rgb,
        std_rgb,
        hist_r,
        hist_g,
        hist_b,
        mean_hsv
    ])

    return features


def extract_features_from_rgb(r: float, g: float, b: float) -> np.ndarray:
    """
    Buat fitur sederhana dari nilai RGB (untuk training dari dataset).
    Padding fitur agar dimensinya sama dengan extract_features().
    """
    mean_rgb = np.array([r, g, b], dtype=np.float32)
    std_rgb  = np.array([10.0, 10.0, 10.0], dtype=np.float32)  # default std

    # Buat histogram dummy berdasarkan nilai RGB
    def make_hist(val):
        idx = min(int(val / 32), 7)
        h = np.zeros(8, dtype=np.float32)
        h[idx] = 1.0
        return h

    hist_r = make_hist(r)
    hist_g = make_hist(g)
    hist_b = make_hist(b)
    mean_hsv = np.array([0.0, 128.0, (r + g + b) / 3], dtype=np.float32)

    return np.concatenate([mean_rgb, std_rgb, hist_r, hist_g, hist_b, mean_hsv])


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
def build_and_train_model():
    """
    Train model Random Forest dengan dataset bahan makanan.
    Simpan model ke file pickle.
    """
    print("[ML] Memulai training supervised learning model...")

    X_raw, y_labels = get_training_arrays()

    # Buat feature vector dari RGB dataset
    X = np.array([
        extract_features_from_rgb(r, g, b)
        for r, g, b in X_raw
    ])

    # Encode label
    le = LabelEncoder()
    y = le.fit_transform(y_labels)

    print(f"[ML] Dataset: {len(X)} sampel, {len(le.classes_)} kelas")
    print(f"[ML] Kelas: {list(le.classes_)}")

    # Split data - pastikan test set cukup besar untuk semua kelas
    n_classes = len(le.classes_)
    test_size = max(0.25, n_classes / len(X))  # minimal 1 sampel per kelas
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Pipeline: Scaler + Random Forest
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Evaluasi
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[ML] Akurasi Test: {acc:.4f} ({acc*100:.1f}%)")
    print("\n[ML] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Cross-validation (gunakan cv=3 karena dataset kecil, 3 sampel per kelas)
    cv_scores = cross_val_score(pipeline, X, y, cv=3, scoring="accuracy")
    print(f"[ML] Cross-Val Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Simpan model
    model_data = {
        "pipeline": pipeline,
        "label_encoder": le,
        "feature_dim": X.shape[1],
        "accuracy": acc,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "classes": list(le.classes_)
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)

    print(f"[ML] Model disimpan ke: {MODEL_PATH}")
    return model_data


# ─────────────────────────────────────────────
# INFERENSI
# ─────────────────────────────────────────────
_cached_model = None

def load_model():
    """Load model dari file, atau train ulang jika belum ada."""
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _cached_model = pickle.load(f)
        print(f"[ML] Model dimuat dari {MODEL_PATH}")
    else:
        _cached_model = build_and_train_model()

    return _cached_model


def predict_ingredient(image_bytes: bytes) -> dict:
    """
    Prediksi bahan makanan dari gambar.
    
    Returns:
        {
            "bahan": str,
            "confidence": float,
            "top3": list[dict],
            "resep": dict
        }
    """
    model_data = load_model()
    pipeline   = model_data["pipeline"]
    le         = model_data["label_encoder"]

    # Ekstraksi fitur
    features = extract_features(image_bytes).reshape(1, -1)

    # Prediksi
    pred_idx  = pipeline.predict(features)[0]
    pred_proba = pipeline.predict_proba(features)[0]

    # Label hasil prediksi
    pred_label = le.inverse_transform([pred_idx])[0]
    confidence = float(pred_proba[pred_idx])

    # Top 3 prediksi
    top3_idx = np.argsort(pred_proba)[::-1][:3]
    top3 = [
        {
            "bahan": le.inverse_transform([i])[0],
            "probability": round(float(pred_proba[i]), 4)
        }
        for i in top3_idx
    ]

    # Ambil resep
    resep = RECIPE_RECOMMENDATIONS.get(
        pred_label,
        RECIPE_RECOMMENDATIONS["tidak_diketahui"]
    )

    # Format output teks (agar kompatibel dengan tampilan Flutter yang ada)
    result_text = _format_result_text(pred_label, confidence, top3, resep)

    return {
        "bahan_terdeteksi": pred_label,
        "confidence": round(confidence * 100, 1),
        "top3_prediksi": top3,
        "resep": resep,
        "result": result_text,           # field ini untuk kompatibilitas Flutter
        "model_info": {
            "type": "supervised_learning",
            "algorithm": "Random Forest Classifier",
            "accuracy_train": round(model_data["accuracy"] * 100, 1),
            "cv_accuracy": f"{model_data['cv_mean']*100:.1f}% ± {model_data['cv_std']*100:.1f}%"
        }
    }


def _format_result_text(bahan: str, confidence: float, top3: list, resep: dict) -> str:
    """Format hasil prediksi menjadi teks yang mudah dibaca."""
    conf_pct = round(confidence * 100, 1)
    conf_text = "Sangat Yakin" if conf_pct >= 80 else "Yakin" if conf_pct >= 60 else "Kemungkinan"

    lines = [
        f"BAHAN TERDETEKSI:",
        f"- {bahan.replace('_', ' ').title()} ({conf_text}: {conf_pct}%)",
        "",
        f"RESEP:",
        resep["resep"],
        "",
        "BAHAN-BAHAN:",
    ]
    lines += [f"- {b}" for b in resep["bahan"]]
    lines += [
        "",
        "LANGKAH:",
    ]
    lines += [f"{i+1}. {step}" for i, step in enumerate(resep["langkah"])]
    lines += [
        "",
        f"⏱ Waktu: {resep['waktu']}",
        f"👥 Porsi: {resep['porsi']}",
        "",
        "ALTERNATIF DETEKSI:",
    ]
    for item in top3:
        lines.append(f"- {item['bahan'].replace('_',' ').title()} ({item['probability']*100:.1f}%)")

    return "\n".join(lines)


# ─────────────────────────────────────────────
# Retrain ulang (untuk endpoint admin)
# ─────────────────────────────────────────────
def retrain_model():
    """Hapus cache dan train ulang model."""
    global _cached_model
    _cached_model = None
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
    return build_and_train_model()
