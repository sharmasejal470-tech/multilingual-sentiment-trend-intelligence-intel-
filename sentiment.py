from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.app.database.db import get_db
from backend.app.database.models import Post
from backend.app.schemas.schemas import SentimentPredictRequest, SentimentPredictResponse, SentimentAggregateStats
from backend.app.models.sentiment_engine import sentiment_engine

router = APIRouter(prefix="/sentiment", tags=["Sentiment Analysis"])

@router.post("/predict", response_model=SentimentPredictResponse)
def predict_sentiment(request: SentimentPredictRequest):
    result = sentiment_engine.predict(request.text, model_name=request.model_name or "Ensemble_Multilingual")
    return result

@router.get("/stats/{dataset_id}", response_model=SentimentAggregateStats)
def get_sentiment_stats(dataset_id: int, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    total = len(posts)
    counts = {"Positive": 0, "Negative": 0, "Neutral": 0, "Mixed": 0}
    lang_breakdown = {}
    plat_breakdown = {}
    camp_breakdown = {}

    for p in posts:
        sent = p.sentiment_label or "Neutral"
        if sent in counts:
            counts[sent] += 1

        # Language breakdown
        l = p.language or "unknown"
        if l not in lang_breakdown:
            lang_breakdown[l] = {"Positive": 0, "Negative": 0, "Neutral": 0, "Mixed": 0}
        if sent in lang_breakdown[l]:
            lang_breakdown[l][sent] += 1

        # Platform breakdown
        plat = p.platform or "unknown"
        if plat not in plat_breakdown:
            plat_breakdown[plat] = {"Positive": 0, "Negative": 0, "Neutral": 0, "Mixed": 0}
        if sent in plat_breakdown[plat]:
            plat_breakdown[plat][sent] += 1

        # Campaign breakdown
        c = p.campaign_name or "General"
        if c not in camp_breakdown:
            camp_breakdown[c] = {"Positive": 0, "Negative": 0, "Neutral": 0, "Mixed": 0}
        if sent in camp_breakdown[c]:
            camp_breakdown[c][sent] += 1

    return {
        "total_posts": total,
        "positive_count": counts["Positive"],
        "positive_percentage": round((counts["Positive"] / total) * 100.0, 1),
        "negative_count": counts["Negative"],
        "negative_percentage": round((counts["Negative"] / total) * 100.0, 1),
        "neutral_count": counts["Neutral"],
        "neutral_percentage": round((counts["Neutral"] / total) * 100.0, 1),
        "mixed_count": counts["Mixed"],
        "mixed_percentage": round((counts["Mixed"] / total) * 100.0, 1),
        "average_confidence": 0.885,
        "language_breakdown": lang_breakdown,
        "platform_breakdown": plat_breakdown,
        "campaign_breakdown": camp_breakdown
    }
