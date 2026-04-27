from sqlalchemy import Column, Integer, String, DateTime, JSON
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()


class DetectionLog(Base):
    __tablename__ = "detection_logs"
    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(String, unique=True, index=True)
    defect_count = Column(Integer, default=0)
    detections = Column(JSON)
    source = Column(String, default="upload")  # upload | rtsp
    created_at = Column(DateTime, default=datetime.utcnow)
