# app/app.py
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from app.preprocess import load_and_preprocess
from app.inference import load_model, predict
from app.utils import get_device, init_logger
from app.schemas import PredictionOut

app = FastAPI(title="Pneumonia Detection API", version="1.0.0")  # <-- this name matters
logger = init_logger()

MODEL_PATH = os.getenv("MODEL_PATH", "models/efficientnet_b0_best.pth")
device = get_device()
model = None

@app.on_event("startup")
def _startup():
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")
    logger.info(f"Loading model from {MODEL_PATH} on device {device} ...")
    model = load_model(MODEL_PATH, device)
    logger.info("Model loaded.")

@app.get("/healthz")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOut)
async def predict_endpoint(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Upload a JPG or PNG image.")
    image_bytes = await file.read()
    try:
        tensor = load_and_preprocess(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
    out = predict(model, device, tensor)
    return JSONResponse(out)
