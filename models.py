import datetime
from sqlalchemy import Column, Integer, String, Text, Float, Boolean, DateTime, ForeignKey, Index
from sqlalchemy.orm import relationship
from backend.app.database.db import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, index=True, nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    role = Column(String(50), default="researcher")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    datasets = relationship("Dataset", back_populates="owner")

class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False, index=True)
    description = Column(Text, nullable=True)
    file_format = Column(String(20), nullable=False)  # csv, excel, json
    num_rows = Column(Integer, default=0)
    uploaded_at = Column(DateTime, default=datetime.datetime.utcnow)
    is_demo = Column(Boolean, default=False)
    file_path = Column(String(500), nullable=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=True)

    owner = relationship("User", back_populates="datasets")
    posts = relationship("Post", back_populates="dataset", cascade="all, delete-orphan")
    topics = relationship("Topic", back_populates="dataset", cascade="all, delete-orphan")
    anomalies = relationship("AnomalyAlert", back_populates="dataset", cascade="all, delete-orphan")

class Campaign(Base):
    __tablename__ = "campaigns"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), unique=True, nullable=False, index=True)
    campaign_type = Column(String(50), nullable=False, index=True)  # 'political' or 'marketing'
    entity_name = Column(String(200), nullable=True)  # Party, Candidate, Brand, Product
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Post(Base):
    __tablename__ = "posts"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    post_id = Column(String(100), nullable=False, index=True)
    original_text = Column(Text, nullable=False)
    cleaned_text = Column(Text, nullable=True)
    platform = Column(String(50), default="Twitter/X", index=True)  # Twitter, Reddit, YouTube, Facebook, Instagram
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    language = Column(String(50), default="en", index=True)  # en, hi, hi-Latn, ta, te, bn, mr, gu, kn, ml, pa, as, or
    script = Column(String(50), default="Latin")  # Latin, Devanagari, Tamil, Telugu, etc.
    campaign_type = Column(String(50), default="political", index=True)  # political, marketing
    campaign_name = Column(String(200), default="General", index=True)
    hashtags = Column(Text, nullable=True)  # Comma separated or JSON string
    likes = Column(Integer, default=0)
    retweets = Column(Integer, default=0)
    replies = Column(Integer, default=0)
    shares = Column(Integer, default=0)
    sentiment_label = Column(String(50), nullable=True, index=True)  # Positive, Negative, Neutral, Mixed
    emotion_label = Column(String(50), nullable=True, index=True)    # Joy, Anger, Sadness, Fear, Disgust, Surprise, Neutral
    stance_label = Column(String(50), nullable=True, index=True)     # Support, Oppose, Neutral, Unclear
    is_duplicate = Column(Boolean, default=False)
    dedup_cluster_id = Column(String(100), nullable=True)

    dataset = relationship("Dataset", back_populates="posts")
    sentiment_predictions = relationship("SentimentPrediction", back_populates="post", cascade="all, delete-orphan")
    emotion_predictions = relationship("EmotionPrediction", back_populates="post", cascade="all, delete-orphan")
    stance_predictions = relationship("StancePrediction", back_populates="post", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_campaign_lang_sentiment", "campaign_name", "language", "sentiment_label"),
        Index("idx_platform_timestamp", "platform", "timestamp"),
    )

class SentimentPrediction(Base):
    __tablename__ = "sentiment_predictions"

    id = Column(Integer, primary_key=True, index=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False, index=True)
    model_name = Column(String(100), nullable=False)  # 'TFIDF_LogisticRegression', 'LinearSVC', 'PyTorch_IndicClassifier', 'Ensemble'
    positive_score = Column(Float, default=0.0)
    negative_score = Column(Float, default=0.0)
    neutral_score = Column(Float, default=0.0)
    mixed_score = Column(Float, default=0.0)
    predicted_label = Column(String(50), nullable=False)
    confidence = Column(Float, default=0.0)
    explanation = Column(Text, nullable=True)  # Key n-grams or attribution breakdown
    predicted_at = Column(DateTime, default=datetime.datetime.utcnow)

    post = relationship("Post", back_populates="sentiment_predictions")

class EmotionPrediction(Base):
    __tablename__ = "emotion_predictions"

    id = Column(Integer, primary_key=True, index=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False, index=True)
    model_name = Column(String(100), nullable=False)
    joy = Column(Float, default=0.0)
    anger = Column(Float, default=0.0)
    sadness = Column(Float, default=0.0)
    fear = Column(Float, default=0.0)
    disgust = Column(Float, default=0.0)
    surprise = Column(Float, default=0.0)
    neutral = Column(Float, default=0.0)
    primary_emotion = Column(String(50), nullable=False)
    secondary_emotion = Column(String(50), nullable=True)
    confidence = Column(Float, default=0.0)
    predicted_at = Column(DateTime, default=datetime.datetime.utcnow)

    post = relationship("Post", back_populates="emotion_predictions")

class StancePrediction(Base):
    __tablename__ = "stance_predictions"

    id = Column(Integer, primary_key=True, index=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False, index=True)
    target = Column(String(200), nullable=False)  # Candidate, Party, Policy, Brand, Product
    stance_label = Column(String(50), nullable=False)  # Support, Oppose, Neutral, Unclear
    confidence = Column(Float, default=0.0)
    rationale = Column(Text, nullable=True)
    predicted_at = Column(DateTime, default=datetime.datetime.utcnow)

    post = relationship("Post", back_populates="stance_predictions")

class Topic(Base):
    __tablename__ = "topics"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    topic_num = Column(Integer, nullable=False)
    name = Column(String(200), nullable=False)
    keywords = Column(Text, nullable=False)  # JSON or comma-separated
    count = Column(Integer, default=0)
    sentiment_mean = Column(Float, default=0.0)
    representative_docs = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    dataset = relationship("Dataset", back_populates="topics")
    trend_scores = relationship("TrendScore", back_populates="topic", cascade="all, delete-orphan")

class TrendScore(Base):
    __tablename__ = "trend_scores"

    id = Column(Integer, primary_key=True, index=True)
    topic_id = Column(Integer, ForeignKey("topics.id"), nullable=False, index=True)
    calculation_time = Column(DateTime, default=datetime.datetime.utcnow)
    volume = Column(Integer, default=0)
    growth_rate = Column(Float, default=0.0)       # dV/dt or relative spike %
    novelty_score = Column(Float, default=0.0)     # Inverse historical frequency
    engagement_factor = Column(Float, default=0.0) # Likes + retweets normalized
    sentiment_volatility = Column(Float, default=0.0) # Absolute shift in sentiment polarity
    final_trend_score = Column(Float, default=0.0) # Weighted formula outcome
    formula_breakdown = Column(Text, nullable=True) # JSON explainability string

    topic = relationship("Topic", back_populates="trend_scores")

class ModelExperiment(Base):
    __tablename__ = "model_experiments"

    id = Column(Integer, primary_key=True, index=True)
    experiment_name = Column(String(200), nullable=False)
    task = Column(String(50), default="sentiment")  # sentiment, emotion, stance
    model_type = Column(String(100), nullable=False) # LogisticRegression, LinearSVC, NaiveBayes, PyTorchIndic, XLMRoBERTa
    model_name = Column(String(200), nullable=False)
    hyperparameters = Column(Text, nullable=True)   # JSON string
    random_seed = Column(Integer, default=42)
    split_strategy = Column(String(100), default="stratified_group")
    dataset_version = Column(String(100), default="v1.0")
    accuracy = Column(Float, default=0.0)
    precision_macro = Column(Float, default=0.0)
    recall_macro = Column(Float, default=0.0)
    f1_macro = Column(Float, default=0.0)
    f1_weighted = Column(Float, default=0.0)
    inference_latency_ms = Column(Float, default=0.0)
    confusion_matrix_json = Column(Text, nullable=True)
    classification_report_json = Column(Text, nullable=True)
    cross_lingual_metrics_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class AnomalyAlert(Base):
    __tablename__ = "anomaly_alerts"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    post_id = Column(String(100), nullable=False)
    anomaly_type = Column(String(100), nullable=False) # 'coordinated_burst', 'near_duplicate_flood', 'engagement_outlier'
    anomaly_score = Column(Float, default=0.0) # Score from IsolationForest or Cosine similarity
    cluster_id = Column(String(100), nullable=True)
    evidence_summary = Column(Text, nullable=False)
    flagged_for_human_review = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    dataset = relationship("Dataset", back_populates="anomalies")
