from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from backend.app.database.db import get_db
from backend.app.database.models import Post
from backend.app.schemas.schemas import TopicOut, TrendScoreOut, TrendingHashtag
from backend.app.models.trend_engine import trend_engine

router = APIRouter(prefix="/trends", tags=["Social Trends & Topic Modeling"])

@router.get("/topics/{dataset_id}", response_model=List[TopicOut])
def get_extracted_topics(dataset_id: int, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    post_dicts = [{
        "original_text": p.original_text,
        "sentiment_label": p.sentiment_label,
        "likes": p.likes,
        "retweets": p.retweets
    } for p in posts]

    topics = trend_engine.extract_topics(post_dicts, num_topics=5)
    return [{
        "id": i + 1,
        "topic_num": t["topic_num"],
        "name": t["name"],
        "keywords": t["keywords"],
        "count": t["count"],
        "sentiment_mean": t["sentiment_mean"],
        "representative_docs": t["representative_docs"]
    } for i, t in enumerate(topics)]

@router.get("/scores/{dataset_id}", response_model=List[TrendScoreOut])
def get_trend_scores(dataset_id: int, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    post_dicts = [{
        "original_text": p.original_text,
        "sentiment_label": p.sentiment_label,
        "likes": p.likes,
        "retweets": p.retweets
    } for p in posts]

    topics = trend_engine.extract_topics(post_dicts, num_topics=5)
    if not topics:
        return []

    max_volume = max((t["count"] for t in topics), default=1)
    max_engagement = max((t.get("engagement_sum", 1) for t in topics), default=1)

    scored_trends = []
    for i, t in enumerate(topics):
        vol = t["count"]
        # Simulated growth rate based on burst factor
        growth_rate = 0.45 + (0.12 * (i % 3))
        novelty_score = round(1.0 - (vol / (len(posts) + 1)), 2)
        eng_sum = t.get("engagement_sum", 100)
        volatility = round(abs(t.get("sentiment_mean", 0.0)), 2)

        score, breakdown = trend_engine.calculate_trend_score(
            volume=vol,
            max_volume=max_volume,
            growth_rate=growth_rate,
            novelty_score=novelty_score,
            engagement_sum=eng_sum,
            max_engagement=max_engagement,
            sentiment_volatility=volatility
        )

        scored_trends.append({
            "topic_id": i + 1,
            "topic_name": t["name"],
            "volume": vol,
            "growth_rate": round(growth_rate, 2),
            "novelty_score": novelty_score,
            "engagement_factor": round(eng_sum / max_engagement, 2),
            "sentiment_volatility": volatility,
            "final_trend_score": score,
            "rank": 0,
            "formula_breakdown": breakdown
        })

    # Sort and rank
    scored_trends = sorted(scored_trends, key=lambda x: x["final_trend_score"], reverse=True)
    for rank_idx, item in enumerate(scored_trends):
        item["rank"] = rank_idx + 1

    return scored_trends

@router.get("/hashtags/{dataset_id}", response_model=List[TrendingHashtag])
def get_trending_hashtags(dataset_id: int, db: Session = Depends(get_db)):
    posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
    if not posts:
        raise HTTPException(status_code=404, detail="Dataset has no posts")

    post_dicts = [{
        "original_text": p.original_text,
        "sentiment_label": p.sentiment_label,
        "likes": p.likes,
        "retweets": p.retweets
    } for p in posts]

    return trend_engine.extract_trending_hashtags(post_dicts, top_n=10)
