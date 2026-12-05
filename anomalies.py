from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, Any
from backend.app.database.db import get_db
from backend.app.database.models import Post
from backend.app.models.anomaly_engine import anomaly_engine

router = APIRouter(prefix="/anomalies", tags=["Anomaly & Coordinated Activity Detection"])

@router.get("/detect/{dataset_id}")
def detect_dataset_anomalies(dataset_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    post_dicts = [{
        "post_id": p.post_id,
        "original_text": p.original_text,
        "likes": p.likes,
        "retweets": p.retweets,
        "replies": p.replies,
        "timestamp": p.timestamp.isoformat() if p.timestamp else "2024-10-15T00:00:00"
    } for p in posts]

    return anomaly_engine.detect_anomalies(post_dicts)
