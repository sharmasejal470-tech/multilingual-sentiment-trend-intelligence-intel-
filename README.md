# AI-Assisted Multilingual Sentiment Analysis & Social Trend Intelligence

> **Research-Grade Platform for Political Elections and Marketing Campaigns on Social Media**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/Frontend-React%2018%20TypeScript-61dafb.svg)](https://react.dev/)
[![PyTorch](https://img.shields.io/badge/AI%2FML-PyTorch%20%26%20Scikit--Learn-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-21%20Passed-emerald.svg)](https://docs.pytest.org/)

---

## 1. Project Overview

This repository hosts a complete, research-grade intelligence platform that analyzes multilingual social media content related to:
1. **Political Campaigns**: Elections, political parties, leaders, policies, manifesto debates, and public discourse.
2. **Marketing Campaigns**: Brand launches, flagship products, customer feedback, and viral advertisements.

The platform provides mathematically grounded trend discovery, discrete 7-emotion detection, target-grounded stance evaluation, Isolation Forest anomaly alerts, and a reproducible empirical model evaluation benchmark.

---

## 2. Core Architecture & Modules

```mermaid
graph TD
    Client["React 18 + TypeScript + Tailwind Frontend"] <-->|REST API / JSON| FastAPIServer["FastAPI Application Server"]
    FastAPIServer <--> DataLayer["SQLAlchemy ORM + SQLite/PostgreSQL Database"]
    
    FastAPIServer --> M1["Module 1: Dataset Management (CSV/Excel/JSON Ingestion & Validation)"]
    FastAPIServer --> M2["Module 2: Multilingual NLP Engine (13 Languages, Script & Hinglish Detection)"]
    FastAPIServer --> M3["Module 3: 4-Way Sentiment Analysis (Pos / Neg / Neu / Mixed)"]
    FastAPIServer --> M4["Module 4: 7-Class Emotion Classification (Joy, Anger, Sadness, etc.)"]
    FastAPIServer --> M5["Module 5: Target-Grounded Stance Detection (Support / Oppose / Neutral / Unclear)"]
    FastAPIServer --> M6["Module 6: Intelligent Social Trend Detection (c-TF-IDF & 5-Factor Score)"]
    FastAPIServer --> M7["Module 7: Head-to-Head Campaign Intelligence (Net Sentiment Delta)"]
    FastAPIServer --> M8["Module 8: Coordinated Activity & Anomaly Detection (Isolation Forest)"]
    FastAPIServer --> M9["Module 9: Interactive Research Analytics Dashboard (11 Dedicated Tabs)"]
    FastAPIServer --> M10["Module 10: Empirical Model Evaluation & Reproducibility Benchmark"]
```

---

## 3. Key Capabilities

### 🌐 13-Language Multilingual NLP Engine
- **Languages**: English, Hindi, Hinglish (code-mixed), Punjabi, Tamil, Telugu, Bengali, Malayalam, Kannada, Marathi, Gujarati, Assamese, and Odia.
- **Unicode NFKC Normalization**: Preserves Indic zero-width virama conjuncts (`ZWJ`/`ZWNJ`).
- **Code-Mixing Identification**: Disambiguates Romanized Hindi (*Hinglish*) using dual-lexicon marker density.
- **Emoji Polarity**: Maps emojis to sentiment valences and affective states.
- **Hashtag Segmentation**: PascalCase & CamelCase decomposition (e.g. `#VikasBharat2024` $\to$ `Vikas Bharat 2024`).

### 🎯 Decoupled Sentiment, Emotion, and Stance
- **Sentiment (4 classes)**: Positive, Negative, Neutral, and Mixed (explicitly captures multi-valence ambivalence).
- **Emotion (7 classes)**: Joy, Anger, Sadness, Fear, Disgust, Surprise, and Neutral.
- **Stance Grounding**: Evaluates whether comments support or oppose a specific target candidate or brand, avoiding transitive political assumptions.

### 📈 Scientific 5-Factor Trend Scoring
Topics are extracted using Latent Semantic SVD representations combined with class-based TF-IDF (`c-TF-IDF`), and ranked using an explainable formula:
$$\text{TrendScore} = 100 \times \left( 0.30\hat{V} + 0.25\hat{G} + 0.15\hat{N} + 0.20\hat{E} + 0.10\hat{S} \right)$$
where $\hat{V}$ is log-normalized volume, $\hat{G}$ is growth velocity, $\hat{N}$ is topic novelty, $\hat{E}$ is viral engagement factor, and $\hat{S}$ is sentiment volatility.

### 🛡️ Ethical Anomaly & Coordinated Burst Detection
- Isolation Forest statistical outlier detection ($3\sigma$ engagement divergence).
- Pairwise TF-IDF cosine similarity clustering ($\ge 0.82$) to detect synchronized copypasta broadcasts.
- **Zero presumptive bot labeling**: Flags behaviors for human review without defamatory labeling.

### 🧪 Empirical Model Benchmark
Live head-to-head evaluation across:
- **Logistic Regression** (TF-IDF sublinear)
- **Linear Support Vector Machine** (LinearSVC calibrated)
- **Multinomial Naive Bayes**
- **PyTorch Indic Multilingual Neural Classifier**
- Computes Accuracy, Macro-F1, Weighted-F1, Confusion Matrix heatmap, inference latency (ms/post), cross-lingual generalization, and reproducibility tokens.

---

## 4. Installation & Local Setup

### Prerequisites
- **Python**: 3.10+ (tested on Python 3.11.4)
- **Node.js**: 18+ (tested on Node v20.18.0, npm 10.9.0)

### Step 1: Clone or Navigate to Directory
```bash
cd "c:\Users\sahil\Downloads\Ai-assisted Sentiment Analysis of Campaigns & Social Trends"
```

### Step 2: Set Up Backend
```bash
# Optional: create a virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate # Linux/macOS

# Install backend dependencies
pip install -r backend/requirements.txt
```

### Step 3: Run Backend Tests
```bash
python -m pytest backend/tests -v
```
*Expected: 21 passed tests.*

### Step 4: Start Backend API Server
```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Base URL: `http://127.0.0.1:8000`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

### Step 5: Start Frontend Development Server
In a separate terminal:
```bash
cd frontend
npm run dev
```
- Open your browser at: `http://localhost:5173`

---

## 5. Automated Verification Results

All 21 comprehensive unit and integration tests passed cleanly:
```
backend/tests/test_api_endpoints.py::test_list_datasets_endpoint PASSED
backend/tests/test_api_endpoints.py::test_get_dataset_posts_endpoint PASSED
backend/tests/test_api_endpoints.py::test_sentiment_prediction_endpoint PASSED
backend/tests/test_api_endpoints.py::test_sentiment_stats_endpoint PASSED
backend/tests/test_api_endpoints.py::test_nlp_detect_endpoint PASSED
backend/tests/test_api_endpoints.py::test_trends_endpoints PASSED
backend/tests/test_api_endpoints.py::test_campaign_comparison_endpoint PASSED
backend/tests/test_api_endpoints.py::test_model_evaluation_endpoint PASSED
backend/tests/test_preprocessor.py::test_unicode_normalization PASSED
backend/tests/test_preprocessor.py::test_hashtag_segmentation PASSED
backend/tests/test_preprocessor.py::test_clean_social_text PASSED
backend/tests/test_preprocessor.py::test_script_detection PASSED
backend/tests/test_preprocessor.py::test_hinglish_code_mixed_detection PASSED
backend/tests/test_preprocessor.py::test_multilingual_tokenizer PASSED
backend/tests/test_sentiment_emotion_stance.py::test_sentiment_positive_prediction PASSED
backend/tests/test_sentiment_emotion_stance.py::test_sentiment_negative_prediction PASSED
backend/tests/test_sentiment_emotion_stance.py::test_sentiment_mixed_prediction PASSED
backend/tests/test_sentiment_emotion_stance.py::test_emotion_detection PASSED
backend/tests/test_sentiment_emotion_stance.py::test_stance_detection PASSED
backend/tests/test_trends_and_anomalies.py::test_trend_score_calculation PASSED
backend/tests/test_trends_and_anomalies.py::test_anomaly_detection PASSED

======================= 21 passed in 17.49s =======================
```

---

## 6. Directory Structure

```
├── backend/
│   ├── app/
│   │   ├── api/                  # Unified REST API route controllers
│   │   ├── database/             # SQLAlchemy ORM models & session engine
│   │   ├── models/               # PyTorch neural & Scikit-learn ML engines
│   │   ├── nlp/                  # Multilingual preprocessor, detector, tokenizer
│   │   ├── schemas/              # Pydantic schemas
│   │   ├── services/             # Dataset ingestion, comparison, reports
│   │   ├── config.py             # Settings & database configuration
│   │   └── main.py               # FastAPI entry point
│   ├── tests/                    # 21 automated pytest test suites
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── common/           # StatCard, Badge, DataTable
│   │   │   ├── layout/           # Sidebar, Header
│   │   │   └── tabs/             # 11 Dedicated Research View Tabs
│   │   ├── services/             # API client service
│   │   ├── types/                # TypeScript interface declarations
│   │   ├── App.tsx               # Main application shell
│   │   └── main.tsx              # React DOM bootstrap
│   ├── package.json
│   ├── vite.config.ts
│   └── tailwind.config.js
├── docs/
│   ├── RESEARCH_METHODOLOGY.md   # Academic monograph
│   ├── MATHEMATICAL_FORMULATION.md# Formula derivations
│   └── API_SPECIFICATION.md      # OpenAPI schema documentation
└── README.md
```

---

## 7. Known Limitations & Research Roadmap
- **Live Social Media APIs**: Social media platform APIs (e.g., Twitter/X API v2, Reddit API, YouTube Data API v3) require developer tokens and enterprise rate limits. The platform provides full CSV/Excel/JSON upload and an annotated benchmark demo dataset out of the box.
- **Large Multilingual Transformer Fine-Tuning**: Pre-trained IndicBERT and XLM-RoBERTa can be loaded directly through the provided model abstraction layer on systems equipped with CUDA GPUs; the built-in PyTorch Indic Neural Classifier and Scikit-learn ensembles run at high speed on CPU.
- **Graph Network Topology**: Full social network propagation graphs require user follower/retweet edges, which are supported in the database schema and can be rendered via graph visualizers when edge datasets are provided.
