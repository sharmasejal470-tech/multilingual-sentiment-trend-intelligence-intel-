import pytest
from backend.app.models.trend_engine import trend_engine
from backend.app.models.anomaly_engine import anomaly_engine

def test_trend_score_calculation():
    score, breakdown = trend_engine.calculate_trend_score(
        volume=100,
        max_volume=200,
        growth_rate=0.8,
        novelty_score=0.9,
        engagement_sum=5000,
        max_engagement=10000,
        sentiment_volatility=0.6
    )
    assert 0.0 <= score <= 100.0
    assert "volume_component" in breakdown
    assert "growth_component" in breakdown
    assert "novelty_component" in breakdown
    assert "engagement_component" in breakdown
    assert "volatility_component" in breakdown

def test_anomaly_detection():
    sample_posts = [
        {"post_id": f"P{i}", "original_text": "Normal campaign update about local civic meeting.", "likes": 50, "retweets": 5, "replies": 2}
        for i in range(15)
    ]
    # Add an extreme outlier
    sample_posts.append({
        "post_id": "P-OUTLIER",
        "original_text": "Anomalous amplified message with suspicious engagement pattern",
        "likes": 50,
        "retweets": 9500,  # Abnormal ratio
        "replies": 10
    })
    # Add near-duplicate copies
    for j in range(3):
        sample_posts.append({
            "post_id": f"P-COPY-{j}",
            "original_text": "Identical coordinated script distributed across multiple simulated accounts for testing.",
            "likes": 20,
            "retweets": 2,
            "replies": 0
        })

    anom_res = anomaly_engine.detect_anomalies(sample_posts)
    assert "alerts" in anom_res
    assert len(anom_res["alerts"]) > 0
