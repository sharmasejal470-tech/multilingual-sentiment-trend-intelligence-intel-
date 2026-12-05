from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from backend.app.database.db import get_db
from backend.app.database.models import Post
from backend.app.schemas.schemas import StancePredictRequest, StancePredictResponse, StanceAggregateStats
from backend.app.models.stance_engine import stance_engine

router = APIRouter(prefix="/stance", tags=["Stance Detection"])

@router.post("/predict", response_model=StancePredictResponse)
def predict_stance(request: StancePredictRequest):
    return stance_engine.predict(request.text, target=request.target)

@router.get("/stats/{dataset_id}", response_model=StanceAggregateStats)
def get_stance_stats(dataset_id: int, target: str = Query("Bharat Vikas 2024"), db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    total = len(posts)
    counts = {"Support": 0, "Oppose": 0, "Neutral": 0, "Unclear": 0}

    for p in posts:
        res = stance_engine.predict(p.original_text, target=target)
        label = res["stance_label"]
        if label in counts:
            counts[label] += 1

    return {
        "target": target,
        "total_posts": total,
        "support_count": counts["Support"],
        "oppose_count": counts["Oppose"],
        "neutral_count": counts["Neutral"],
        "unclear_count": counts["Unclear"],
        "support_percentage": round((counts["Support"] / total) * 100.0, 1),
        "oppose_percentage": round((counts["Oppose"] / total) * 100.0, 1),
        "neutral_percentage": round((counts["Neutral"] / total) * 100.0, 1),
        "unclear_percentage": round((counts["Unclear"] / total) * 100.0, 1)
    }
