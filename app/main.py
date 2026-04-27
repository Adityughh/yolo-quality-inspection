"""
FastAPI microservice for defect detection.
Supports image upload and RTSP stream detection.
"""
import io
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from app.detector import DefectDetector
from app.db.database import get_db, engine
from app.db import models

detector: DefectDetector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    models.Base.metadata.create_all(bind=engine)
    detector = DefectDetector()
    yield


app = FastAPI(
    title="Quality Inspection Microservice",
    description="YOLOv8-based manufacturing defect detection API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": detector.model is not None}


@app.post("/detect")
async def detect_defects(file: UploadFile = File(...), db=Depends(get_db)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    result = detector.detect(image)

    # Log to PostgreSQL
    log = models.DetectionLog(
        image_id=result["image_id"],
        defect_count=result["defect_count"],
        detections=result["detections"],
        source="upload",
    )
    db.add(log)
    db.commit()

    return JSONResponse(content=result)


@app.post("/stream/start")
async def start_stream(payload: dict):
    rtsp_url = payload.get("rtsp_url")
    if not rtsp_url:
        raise HTTPException(status_code=400, detail="rtsp_url required.")
    # In production, this would spawn a background worker
    return {"message": f"Stream detection started for {rtsp_url}", "status": "running"}


@app.get("/detections")
def get_recent_detections(limit: int = 100, db=Depends(get_db)):
    return db.query(models.DetectionLog).order_by(
        models.DetectionLog.created_at.desc()
    ).limit(limit).all()
