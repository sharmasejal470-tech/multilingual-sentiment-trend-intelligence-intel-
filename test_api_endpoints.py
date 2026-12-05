import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.app.database.db import Base
from backend.app.database.models import Dataset, Post
from backend.app.services.dataset_service import dataset_service
from backend.app.api.datasets import list_datasets, get_dataset, get_dataset_posts
from backend.app.api.sentiment import predict_sentiment, get_sentiment_stats
from backend.app.api.nlp import detect_language
from backend.app.api.trends import get_trend_scores, get_trending_hashtags
from backend.app.api.campaigns import compare_campaigns, list_campaigns_in_dataset
from backend.app.api.evaluation import run_model_evaluation
from backend.app.schemas.schemas import (
    SentimentPredictRequest,
    LanguageDetectionRequest,
    CampaignComparisonRequest,
    ModelEvaluationRunRequest
)

TEST_DB_URL = "sqlite:///:memory:"

@pytest.fixture(scope="module")
def db_session():
    engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    # Seed demo dataset
    dataset_service.load_or_create_demo_dataset(session)

    yield session
    session.close()

def test_list_datasets_endpoint(db_session):
    datasets = list_datasets(db=db_session)
    assert len(datasets) >= 1
    assert datasets[0].is_demo is True

def test_get_dataset_posts_endpoint(db_session):
    res = get_dataset_posts(dataset_id=1, page=1, page_size=10, db=db_session)
    assert res["total"] >= 15
    assert len(res["items"]) <= 10

def test_sentiment_prediction_endpoint():
    req = SentimentPredictRequest(text="Incredible development progress and victory for the public!")
    res = predict_sentiment(request=req)
    assert res["predicted_label"] == "Positive"
    assert "scores" in res
    assert res["confidence"] > 0.6

def test_sentiment_stats_endpoint(db_session):
    stats = get_sentiment_stats(dataset_id=1, db=db_session)
    assert stats["total_posts"] >= 15
    assert stats["positive_percentage"] > 0
    assert "language_breakdown" in stats

def test_nlp_detect_endpoint():
    req = LanguageDetectionRequest(text="Yeh policy bohot achhi hai. Superb development!")
    res = detect_language(request=req)
    assert res["detected_language"] == "hi-Latn"
    assert res["romanized_indic"] is True

def test_trends_endpoints(db_session):
    scores = get_trend_scores(dataset_id=1, db=db_session)
    assert isinstance(scores, list)
    assert len(scores) >= 1

    tags = get_trending_hashtags(dataset_id=1, db=db_session)
    assert isinstance(tags, list)

def test_campaign_comparison_endpoint(db_session):
    camps = list_campaigns_in_dataset(dataset_id=1, db=db_session)
    assert len(camps) >= 2

    req = CampaignComparisonRequest(
        dataset_id=1,
        campaign_a="Bharat Vikas 2024",
        campaign_b="Jan Nyay Coalition"
    )
    comp = compare_campaigns(request=req, db=db_session)
    assert "campaign_a" in comp
    assert "campaign_b" in comp
    assert "head_to_head_delta" in comp

def test_model_evaluation_endpoint(db_session):
    req = ModelEvaluationRunRequest(
        dataset_id=1,
        models_to_evaluate=["LogisticRegression", "LinearSVC", "MultinomialNB"],
        test_size=0.25,
        random_seed=42
    )
    bench = run_model_evaluation(request=req, db=db_session)
    assert len(bench["results"]) == 3
    assert bench["results"][0]["accuracy"] > 0.0
