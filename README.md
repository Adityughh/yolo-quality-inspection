# 🔍 Object Detection & Quality Inspection Microservice

A production microservice for automated manufacturing defect detection using fine-tuned **YOLOv8**, achieving **mAP@0.5 of 0.91** (+14 pts over baseline). Supports RTSP stream input and exports weekly defect reports to Power BI.

## 📌 Overview

Fine-tuned YOLOv8 on 2,000 labeled manufacturing-defect images. Detections are logged to PostgreSQL; Python batch scripts auto-export weekly reports for Power BI dashboards.

## 📊 Performance

| Metric | Value |
|--------|-------|
| mAP@0.5 | **0.91** |
| Baseline mAP@0.5 | 0.77 |
| Improvement | **+14 pts** |
| Training images | 2,000 |

## 🏗️ Architecture

```
RTSP Camera Stream / Image Upload
           │
           ▼
    FastAPI REST API
           │
           ▼
    YOLOv8 Inference Engine
    (fine-tuned on defect dataset)
           │
           ▼
  Detection Results + Bounding Boxes
           │
      ┌────┴────┐
      ▼         ▼
 PostgreSQL   API Response
 (logged)     (JSON + annotated image)
      │
      ▼
 Weekly Batch Export
      │
      ▼
 Power BI Dashboard
```

## 🛠️ Tech Stack

- **Detection Model:** YOLOv8 (Ultralytics)
- **API:** FastAPI
- **Database:** PostgreSQL
- **Streaming:** RTSP via OpenCV
- **Reporting:** Python batch scripts → Power BI
- **Language:** Python 3.11

## 📁 Project Structure

```
yolo-quality-inspection/
├── app/
│   ├── main.py               # FastAPI app
│   ├── detector.py           # YOLOv8 inference wrapper
│   ├── stream.py             # RTSP stream handler
│   └── db/
│       ├── models.py         # Detection log models
│       └── database.py
├── training/
│   ├── train.py              # Fine-tuning script
│   ├── validate.py           # mAP evaluation
│   └── dataset.yaml          # YOLOv8 dataset config
├── data/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── scripts/
│   └── export_weekly_report.py  # Power BI export
├── models/
│   └── best.pt               # Fine-tuned weights (git-ignored)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## ⚙️ Setup

```bash
git clone https://github.com/Adityughh/yolo-quality-inspection.git
cd yolo-quality-inspection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## 🚂 Training

```bash
# Fine-tune YOLOv8 on your defect dataset
python training/train.py \
  --data training/dataset.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --img-size 640
```

## 🚀 Running the API

```bash
uvicorn app.main:app --reload --port 8001
```

## 🔮 API Endpoints

### Detect from Image Upload

```bash
curl -X POST http://localhost:8001/detect \
  -F "file=@sample_image.jpg"
```

**Response:**
```json
{
  "detections": [
    {
      "class": "scratch",
      "confidence": 0.94,
      "bbox": [120, 85, 340, 210],
      "severity": "high"
    }
  ],
  "defect_count": 1,
  "image_id": "img_abc123",
  "processed_at": "2025-04-26T10:30:00Z"
}
```

### Detect from RTSP Stream

```bash
curl -X POST http://localhost:8001/stream/start \
  -H "Content-Type: application/json" \
  -d '{"rtsp_url": "rtsp://camera-ip/stream"}'
```

### Weekly Report Export

```bash
python scripts/export_weekly_report.py --output reports/week_2025_17.xlsx
```

## 🐳 Docker

```bash
docker-compose up --build
```

## 📄 Defect Classes

The model detects the following defect types:
- `scratch` — Surface scratches
- `dent` — Physical deformation
- `crack` — Material cracks
- `discoloration` — Color anomalies
- `missing_component` — Missing parts

## 📄 License

MIT License
