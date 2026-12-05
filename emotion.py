from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.app.database.db import get_db
from backend.app.database.models import Post
from backend.app.schemas.schemas import EmotionPredictRequest, EmotionPredictResponse, EmotionAggregateStats
from backend.app.models.emotion_engine import emotion_engine, EMOTIONS

router = APIRouter(prefix="/emotion", tags=["Emotion Analysis"])

@router.post("/predict", response_model=EmotionPredictResponse)
def predict_emotion(request: EmotionPredictRequest):
    return emotion_engine.predict(request.text)

@router.get("/stats/{dataset_id}", response_model=EmotionAggregateStats)
def get_emotion_stats(dataset_id: int, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    total = len(posts)
    counts = {emo: 0 for emo in EMOTIONS}
    temporal_dict = {}

    for p in posts:
        emo = p.emotion_label or "Neutral"
        if emo in counts:
            counts[emo] += 1

        dt_str = p.timestamp.strftime("%Y-%m-%d") if p.timestamp else "2024-10-15"
        if dt_str not in temporal_dict:
            temporal_dict[dt_str] = {e: 0 for e in EMOTIONS}
            temporal_dict[dt_str]["date"] = dt_str
        if emo in temporal_dict[dt_str]:
            temporal_dict[dt_str][emo] += 1

    pcts = {k: round((v / total) * 100.0, 1) for k, v in counts.items()}
    temporal_list = sorted(list(temporal_dict.values()), key=lambda x: x["date"])

    return {
        "total_posts": total,
        "emotion_counts": counts,
        "emotion_percentages": pcts,
        "temporal_trends": temporal_list
    }
