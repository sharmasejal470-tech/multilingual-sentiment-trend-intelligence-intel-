import datetime
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

# --- Common / Pagination ---
class PaginatedResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[Any]

# --- Dataset Schemas ---
class DatasetBase(BaseModel):
    name: str
    description: Optional[str] = None
    file_format: str = "csv"

class DatasetCreate(DatasetBase):
    pass

class DatasetOut(DatasetBase):
    id: int
    num_rows: int
    uploaded_at: datetime.datetime
    is_demo: bool

    class Config:
        from_attributes = True

class DatasetValidationReport(BaseModel):
    total_rows: int
    valid_rows: int
    duplicate_rows: int
    missing_fields_count: Dict[str, int]
    language_distribution: Dict[str, int]
    campaign_distribution: Dict[str, int]
    platform_distribution: Dict[str, int]

# --- Post Schemas ---
class PostBase(BaseModel):
    post_id: str
    original_text: str
    platform: str = "Twitter/X"
    timestamp: Optional[datetime.datetime] = None
    language: Optional[str] = "en"
    script: Optional[str] = "Latin"
    campaign_type: str = "political"
    campaign_name: str = "General"
    hashtags: Optional[str] = None
    likes: int = 0
    retweets: int = 0
    replies: int = 0
    shares: int = 0
    sentiment_label: Optional[str] = None
    emotion_label: Optional[str] = None
    stance_label: Optional[str] = None

class PostOut(PostBase):
    id: int
    dataset_id: int
    cleaned_text: Optional[str] = None
    is_duplicate: bool = False
    dedup_cluster_id: Optional[str] = None

    class Config:
        from_attributes = True

# --- NLP / Preprocessing Schemas ---
class LanguageDetectionRequest(BaseModel):
    text: str

class LanguageDetectionResponse(BaseModel):
    detected_language: str
    language_name: str
    script: str
    confidence: float
    is_code_mixed: bool
    romanized_indic: bool
    tokens: List[str]
    cleaned_text: str
    emojis_found: List[str]
    hashtags_found: List[str]

# --- Sentiment Schemas ---
class SentimentPredictRequest(BaseModel):
    text: str
    model_name: Optional[str] = "Ensemble_Multilingual"

class SentimentPredictResponse(BaseModel):
    text: str
    predicted_label: str  # Positive, Negative, Neutral, Mixed
    confidence: float
    scores: Dict[str, float]  # positive, negative, neutral, mixed
    model_used: str
    key_features: List[Dict[str, Any]]
    explanation: str

class SentimentBatchRequest(BaseModel):
    dataset_id: int
    model_name: Optional[str] = "TFIDF_LogisticRegression"

class SentimentAggregateStats(BaseModel):
    total_posts: int
    positive_count: int
    positive_percentage: float
    negative_count: int
    negative_percentage: float
    neutral_count: int
    neutral_percentage: float
    mixed_count: int
    mixed_percentage: float
    average_confidence: float
    language_breakdown: Dict[str, Dict[str, int]]
    platform_breakdown: Dict[str, Dict[str, int]]
    campaign_breakdown: Dict[str, Dict[str, int]]

# --- Emotion Schemas ---
class EmotionPredictRequest(BaseModel):
    text: str

class EmotionPredictResponse(BaseModel):
    text: str
    primary_emotion: str  # Joy, Anger, Sadness, Fear, Disgust, Surprise, Neutral
    secondary_emotion: Optional[str] = None
    confidence: float
    scores: Dict[str, float]

class EmotionAggregateStats(BaseModel):
    total_posts: int
    emotion_counts: Dict[str, int]
    emotion_percentages: Dict[str, float]
    temporal_trends: List[Dict[str, Any]]

# --- Stance Schemas ---
class StancePredictRequest(BaseModel):
    text: str
    target: str

class StancePredictResponse(BaseModel):
    text: str
    target: str
    stance_label: str  # Support, Oppose, Neutral, Unclear
    confidence: float
    rationale: str

class StanceAggregateStats(BaseModel):
    target: str
    total_posts: int
    support_count: int
    oppose_count: int
    neutral_count: int
    unclear_count: int
    support_percentage: float
    oppose_percentage: float
    neutral_percentage: float
    unclear_percentage: float

# --- Social Trend & Topic Schemas ---
class TopicOut(BaseModel):
    id: int
    topic_num: int
    name: str
    keywords: List[str]
    count: int
    sentiment_mean: float
    representative_docs: List[str]

    class Config:
        from_attributes = True

class TrendScoreOut(BaseModel):
    topic_id: int
    topic_name: str
    volume: int
    growth_rate: float
    novelty_score: float
    engagement_factor: float
    sentiment_volatility: float
    final_trend_score: float
    rank: int
    formula_breakdown: Dict[str, Any]

class TrendingHashtag(BaseModel):
    hashtag: str
    frequency: int
    growth_pct: float
    sentiment_bias: str
    engagement_sum: int

# --- Campaign Comparison Schemas ---
class CampaignComparisonRequest(BaseModel):
    dataset_id: int
    campaign_a: str
    campaign_b: str

class CampaignSummary(BaseModel):
    campaign_name: str
    campaign_type: str
    total_posts: int
    share_of_voice_pct: float
    sentiment_distribution: Dict[str, float]
    net_sentiment_score: float  # (Pos - Neg) / Total
    top_emotions: Dict[str, int]
    top_hashtags: List[Dict[str, Any]]
    top_topics: List[str]
    avg_engagement: float
    language_shares: Dict[str, float]
    temporal_sentiment: List[Dict[str, Any]]

class CampaignComparisonResponse(BaseModel):
    campaign_a: CampaignSummary
    campaign_b: CampaignSummary
    head_to_head_delta: Dict[str, Any]
    analytical_takeaway: str

# --- Anomaly Schemas ---
class AnomalyAlertOut(BaseModel):
    id: int
    post_id: str
    post_text: str
    anomaly_type: str
    anomaly_score: float
    cluster_id: Optional[str] = None
    evidence_summary: str
    flagged_for_human_review: bool
    created_at: datetime.datetime

class CoordinatedClusterOut(BaseModel):
    cluster_id: str
    size: int
    lead_text: str
    similarity_score: float
    time_window_seconds: float
    accounts_involved: int
    evidence: str

# --- Model Evaluation Schemas ---
class ModelEvaluationRunRequest(BaseModel):
    dataset_id: int
    models_to_evaluate: List[str] = ["LogisticRegression", "LinearSVC", "MultinomialNB", "IndicMultilingualNeural"]
    split_strategy: str = "stratified_group"
    test_size: float = 0.25
    random_seed: int = 42

class ModelMetricResult(BaseModel):
    model_name: str
    task: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_weighted: float
    inference_latency_ms: float
    per_class_f1: Dict[str, float]
    confusion_matrix: List[List[int]]
    classes: List[str]
    cross_lingual_f1: Dict[str, float]

class ModelEvaluationResponse(BaseModel):
    experiment_id: str
    dataset_id: int
    split_strategy: str
    train_size: int
    test_size: int
    results: List[ModelMetricResult]
    benchmark_ranking: List[str]
    reproducibility_token: str
