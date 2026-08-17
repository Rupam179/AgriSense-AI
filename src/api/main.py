"""
FastAPI backend tying the CV model and the Gemini agent together.

Run:
    uvicorn src.api.main:app --reload
"""

import os
import shutil

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.cv_model.predict import predict_disease
from src.agent.agent import advise_farmer

app = FastAPI(title="AgriSense AI", version="1.0.0")

FRONTEND_URL = os.getenv("FRONTEND_URL", "*")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)


@app.get("/")
def root():
    return {"status": "ok", "message": "AgriSense AI backend is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/diagnose")
async def diagnose(
    file: UploadFile = File(...),
    city: str = Form(...),
    crop: str = Form(...),
    language: str = Form("English"),
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    temp_path = f"data/temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        label, confidence = predict_disease(temp_path)
        advice = advise_farmer(label, confidence, city, crop, language)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return {"disease": label, "confidence": confidence, "advice": advice}
