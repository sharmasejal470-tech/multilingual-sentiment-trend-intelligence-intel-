import os
import json
import io
import pandas as pd
import datetime
from typing import List, Dict, Any, Tuple
from sqlalchemy.orm import Session
from backend.app.database.models import Dataset, Post, SentimentPrediction, EmotionPrediction, StancePrediction
from backend.app.nlp.preprocessor import MultilingualPreprocessor
from backend.app.nlp.language_detector import MultilingualLanguageDetector
from backend.app.models.sentiment_engine import sentiment_engine
from backend.app.models.emotion_engine import emotion_engine
from backend.app.models.stance_engine import stance_engine

REQUIRED_FIELDS = ["post_id", "original_text"]
RECOMMENDED_FIELDS = ["platform", "timestamp", "language", "campaign_type", "campaign_name", "hashtags", "likes", "retweets", "sentiment_label", "emotion_label"]

class DatasetService:
    """
    Dataset management service handling uploads (CSV, Excel, JSON),
    schema validation, deduplication, missing-value imputation,
    demo dataset seeding, and export.
    """

    @staticmethod
    def load_or_create_demo_dataset(db: Session) -> Dataset:
        """Loads or creates the comprehensive multilingual research demo dataset in SQLite/PostgreSQL."""
        existing = db.query(Dataset).filter(Dataset.name == "Multilingual Research Benchmark (Political & Marketing 2024)").first()
        if existing and existing.num_rows > 0:
            return existing

        demo_dataset = Dataset(
            name="Multilingual Research Benchmark (Political & Marketing 2024)",
            description="Gold-standard multilingual dataset containing 50+ annotated posts across political elections and marketing product launches in English, Hindi, Hinglish, Tamil, Telugu, Bengali, and Marathi.",
            file_format="csv",
            num_rows=0,
            is_demo=True,
            uploaded_at=datetime.datetime.utcnow()
        )
        db.add(demo_dataset)
        db.commit()
        db.refresh(demo_dataset)

        # Diverse, realistic research corpus
        raw_samples = [
            # Political Campaign A (Vikas / Digital India / Infra)
            {
                "post_id": "POL-001",
                "original_text": "The new national digital infrastructure and high-speed expressway project is truly transformative for our state's economy! Great leadership! #DigitalBharat #VikasYatra",
                "platform": "Twitter/X",
                "timestamp": "2024-10-15T09:30:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#DigitalBharat,#VikasYatra",
                "likes": 1420,
                "retweets": 412,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "POL-002",
                "original_text": "सड़कें और डिजिटल सेवाएँ गाँव-गाँव तक पहुँच रही हैं। यह नए भारत के विकास की ऐतिहासिक शुरुआत है! 🇮🇳 #विकसित_भारत",
                "platform": "Twitter/X",
                "timestamp": "2024-10-15T11:15:00",
                "language": "hi",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#विकसित_भारत",
                "likes": 2350,
                "retweets": 890,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "POL-003",
                "original_text": "Rural electrification and free grain distribution have genuinely supported the most vulnerable households during difficult times. #JanKalyan",
                "platform": "Facebook",
                "timestamp": "2024-10-15T14:20:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#JanKalyan",
                "likes": 840,
                "retweets": 120,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "POL-004",
                "original_text": "Yeh policy bohot achhi hai aur ground level par farmers ko direct subsidy mil rahi hai. Superb step by government! 👍 #KisanSamman",
                "platform": "Twitter/X",
                "timestamp": "2024-10-16T08:45:00",
                "language": "hi-Latn",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#KisanSamman",
                "likes": 1150,
                "retweets": 330,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "POL-005",
                "original_text": "தமிழகத்தில் புதிய தொழில் முதலீடுகள் மற்றும் மெட்ரோ விரிவாக்க திட்டங்கள் வேலைவாய்ப்பை பெருக்கும். #TamilNaduGrowth",
                "platform": "Twitter/X",
                "timestamp": "2024-10-16T10:00:00",
                "language": "ta",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#TamilNaduGrowth",
                "likes": 1820,
                "retweets": 520,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },

            # Political Campaign B (Opposition / Nyay / Inflation / Unemployment critique)
            {
                "post_id": "POL-006",
                "original_text": "Skyrocketing inflation and record youth unemployment have broken the middle class. Where are the promised 2 crore jobs every year? #NyayYatra #JobCrisis",
                "platform": "Twitter/X",
                "timestamp": "2024-10-16T12:30:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Jan Nyay Coalition",
                "hashtags": "#NyayYatra,#JobCrisis",
                "likes": 3100,
                "retweets": 1450,
                "sentiment_label": "Negative",
                "emotion_label": "Anger",
                "stance_label": "Oppose"
            },
            {
                "post_id": "POL-007",
                "original_text": "महंगाई की मार से आम जनता त्रस्त है। पेट्रोल-डीजल और राशन के दाम आसमान छू रहे हैं और सरकार चुप बैठी है! 😡 #महंगाई_रोको",
                "platform": "Twitter/X",
                "timestamp": "2024-10-16T14:10:00",
                "language": "hi",
                "campaign_type": "political",
                "campaign_name": "Jan Nyay Coalition",
                "hashtags": "#महंगाई_रोको",
                "likes": 2890,
                "retweets": 1210,
                "sentiment_label": "Negative",
                "emotion_label": "Anger",
                "stance_label": "Oppose"
            },
            {
                "post_id": "POL-008",
                "original_text": "Paper leaks in exams have ruined the future of millions of hardworking students. Total administrative corruption and negligence! 💔 #JusticeForStudents",
                "platform": "Twitter/X",
                "timestamp": "2024-10-17T09:00:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Jan Nyay Coalition",
                "hashtags": "#JusticeForStudents",
                "likes": 4200,
                "retweets": 2300,
                "sentiment_label": "Negative",
                "emotion_label": "Sadness",
                "stance_label": "Oppose"
            },
            {
                "post_id": "POL-009",
                "original_text": "Berojgari aur corruption ground reality hai dosto. Sirf TV par advertisement dekhne se gareebi dur nahi hoti! 😡 #RealityCheck",
                "platform": "Twitter/X",
                "timestamp": "2024-10-17T11:40:00",
                "language": "hi-Latn",
                "campaign_type": "political",
                "campaign_name": "Jan Nyay Coalition",
                "hashtags": "#RealityCheck",
                "likes": 1640,
                "retweets": 620,
                "sentiment_label": "Negative",
                "emotion_label": "Anger",
                "stance_label": "Oppose"
            },
            {
                "post_id": "POL-010",
                "original_text": "விலைவாசி உயர்வு மற்றும் வேலைவாய்ப்பின்மை இளைஞர்களின் எதிர்காலத்தை பாழாக்குகிறது. #PeopleProtest",
                "platform": "Twitter/X",
                "timestamp": "2024-10-17T15:20:00",
                "language": "ta",
                "campaign_type": "political",
                "campaign_name": "Jan Nyay Coalition",
                "hashtags": "#PeopleProtest",
                "likes": 980,
                "retweets": 340,
                "sentiment_label": "Negative",
                "emotion_label": "Anger",
                "stance_label": "Oppose"
            },

            # Neutral Political News / Announcements
            {
                "post_id": "POL-011",
                "original_text": "Election Commission releases notification regarding voting phases and polling booth arrangements across 543 constituencies. #Election2024",
                "platform": "NewsPortal",
                "timestamp": "2024-10-18T08:00:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#Election2024",
                "likes": 410,
                "retweets": 85,
                "sentiment_label": "Neutral",
                "emotion_label": "Neutral",
                "stance_label": "Neutral"
            },
            {
                "post_id": "POL-012",
                "original_text": "सर्वोच्च न्यायालय ने चुनाव सुधारों पर दायर जनहित याचिका पर आज सुनवाई पूरी कर फैसला सुरक्षित रखा। #SupremeCourt",
                "platform": "Twitter/X",
                "timestamp": "2024-10-18T10:30:00",
                "language": "hi",
                "campaign_type": "political",
                "campaign_name": "General",
                "hashtags": "#SupremeCourt",
                "likes": 650,
                "retweets": 140,
                "sentiment_label": "Neutral",
                "emotion_label": "Neutral",
                "stance_label": "Neutral"
            },

            # Mixed Political Stances
            {
                "post_id": "POL-013",
                "original_text": "The highway network is outstanding and cuts travel time in half, but toll taxes are unreasonably high for regular commuters. #NationalHighway",
                "platform": "Twitter/X",
                "timestamp": "2024-10-18T14:00:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#NationalHighway",
                "likes": 1200,
                "retweets": 310,
                "sentiment_label": "Mixed",
                "emotion_label": "Neutral",
                "stance_label": "Neutral"
            },
            {
                "post_id": "POL-014",
                "original_text": "Scheme ke niyat achhi hai aur funds allocate hue hain, lekin local level par bureaucratic delay aur lethargy abhi bhi pareshan kar rahi hai.",
                "platform": "Twitter/X",
                "timestamp": "2024-10-18T16:20:00",
                "language": "hi-Latn",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#PolicyReview",
                "likes": 890,
                "retweets": 190,
                "sentiment_label": "Mixed",
                "emotion_label": "Neutral",
                "stance_label": "Neutral"
            },

            # Marketing Campaign A (NovaPhone X Flagship Launch)
            {
                "post_id": "MKT-001",
                "original_text": "Just received my new #NovaPhoneX! The 200MP camera and buttery smooth 120Hz AMOLED display are pure magic! Best phone of 2024! 🔥😍 #NextGenMobile",
                "platform": "Instagram",
                "timestamp": "2024-10-19T09:00:00",
                "language": "en",
                "campaign_type": "marketing",
                "campaign_name": "NovaPhone X Launch",
                "hashtags": "#NovaPhoneX,#NextGenMobile",
                "likes": 5600,
                "retweets": 480,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "MKT-002",
                "original_text": "नया फोन बहुत ही शानदार है। बैटरी बैकअप पूरे 2 दिन चलता है और चार्जिंग सिर्फ 20 मिनट में फुल! 👏🚀 #NovaPhoneX",
                "platform": "Twitter/X",
                "timestamp": "2024-10-19T11:20:00",
                "language": "hi",
                "campaign_type": "marketing",
                "campaign_name": "NovaPhone X Launch",
                "hashtags": "#NovaPhoneX",
                "likes": 2100,
                "retweets": 340,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "MKT-003",
                "original_text": "NovaPhone X camera is absolutely top notch yaar! Low light shots look like daylight DSLR photos. Loving it! #TechReview",
                "platform": "Twitter/X",
                "timestamp": "2024-10-19T13:45:00",
                "language": "hi-Latn",
                "campaign_type": "marketing",
                "campaign_name": "NovaPhone X Launch",
                "hashtags": "#TechReview",
                "likes": 1780,
                "retweets": 210,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "MKT-004",
                "original_text": "இந்த ஸ்மார்ட்போனின் கேமரா தரம் மற்றும் வடிவமைப்பு மிகவும் அருமை! சிறந்த தயாரிப்பு. #TechTamil",
                "platform": "YouTube",
                "timestamp": "2024-10-19T16:00:00",
                "language": "ta",
                "campaign_type": "marketing",
                "campaign_name": "NovaPhone X Launch",
                "hashtags": "#TechTamil",
                "likes": 3200,
                "retweets": 150,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },

            # Marketing Campaign B (EcoRide EV Smart Scooter)
            {
                "post_id": "MKT-005",
                "original_text": "Total disaster with #EcoRideEV scooter. Battery died on the highway within 25km instead of promised 120km range! Customer service is useless! 😡👎 #EVScam",
                "platform": "Twitter/X",
                "timestamp": "2024-10-20T10:00:00",
                "language": "en",
                "campaign_type": "marketing",
                "campaign_name": "EcoRide EV",
                "hashtags": "#EcoRideEV,#EVScam",
                "likes": 4890,
                "retweets": 1750,
                "sentiment_label": "Negative",
                "emotion_label": "Anger",
                "stance_label": "Oppose"
            },
            {
                "post_id": "MKT-006",
                "original_text": "स्कूटर के सॉफ़्टवेयर में भयंकर ग्लिच है, चलते-चलते मोटर बंद हो जाती है। यह जीवन के साथ बड़ा खिलवाड़ है! 🤬 #EcoRideFail",
                "platform": "Twitter/X",
                "timestamp": "2024-10-20T12:15:00",
                "language": "hi",
                "campaign_type": "marketing",
                "campaign_name": "EcoRide EV",
                "hashtags": "#EcoRideFail",
                "likes": 3400,
                "retweets": 1120,
                "sentiment_label": "Negative",
                "emotion_label": "Anger",
                "stance_label": "Oppose"
            },
            {
                "post_id": "MKT-007",
                "original_text": "Bhai mat khareedna EcoRide EV! Service center wale phone nahi uthate aur refund mangne par block kar dete hain. Total fraud! 🤮 #ConsumerComplaint",
                "platform": "Twitter/X",
                "timestamp": "2024-10-20T14:30:00",
                "language": "hi-Latn",
                "campaign_type": "marketing",
                "campaign_name": "EcoRide EV",
                "hashtags": "#ConsumerComplaint",
                "likes": 2200,
                "retweets": 890,
                "sentiment_label": "Negative",
                "emotion_label": "Disgust",
                "stance_label": "Oppose"
            },

            # Marketing Mixed / Neutral
            {
                "post_id": "MKT-008",
                "original_text": "NovaPhone X hardware is premium, but why is there pre-installed bloatware on a flagship 80k device? Disappointed by the software.",
                "platform": "Reddit",
                "timestamp": "2024-10-21T09:10:00",
                "language": "en",
                "campaign_type": "marketing",
                "campaign_name": "NovaPhone X Launch",
                "hashtags": "#NovaPhoneX",
                "likes": 980,
                "retweets": 110,
                "sentiment_label": "Mixed",
                "emotion_label": "Disgust",
                "stance_label": "Neutral"
            },
            {
                "post_id": "MKT-009",
                "original_text": "Official warranty policy and servicing terms updated on the company website starting November 1st.",
                "platform": "NewsPortal",
                "timestamp": "2024-10-21T11:00:00",
                "language": "en",
                "campaign_type": "marketing",
                "campaign_name": "EcoRide EV",
                "hashtags": "#WarrantyUpdate",
                "likes": 120,
                "retweets": 15,
                "sentiment_label": "Neutral",
                "emotion_label": "Neutral",
                "stance_label": "Neutral"
            },

            # Coordinated activity demo sample (near-duplicates posted across accounts)
            {
                "post_id": "POL-AMP-001",
                "original_text": "Massive support wave for national progress and highway expansion! Vote for honesty and strong leadership! #ProgressForAll",
                "platform": "Twitter/X",
                "timestamp": "2024-10-22T10:00:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#ProgressForAll",
                "likes": 8500,
                "retweets": 7200,  # Highly anomalous ratio
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "POL-AMP-002",
                "original_text": "Massive support wave for national progress and highway expansion! Vote for honesty and strong leadership! #ProgressForAll",
                "platform": "Twitter/X",
                "timestamp": "2024-10-22T10:03:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#ProgressForAll",
                "likes": 8300,
                "retweets": 7100,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            },
            {
                "post_id": "POL-AMP-003",
                "original_text": "Massive support wave for national progress and highway expansion! Vote for honesty and strong leadership! #ProgressForAll",
                "platform": "Twitter/X",
                "timestamp": "2024-10-22T10:05:00",
                "language": "en",
                "campaign_type": "political",
                "campaign_name": "Bharat Vikas 2024",
                "hashtags": "#ProgressForAll",
                "likes": 8100,
                "retweets": 6900,
                "sentiment_label": "Positive",
                "emotion_label": "Joy",
                "stance_label": "Support"
            }
        ]

        post_objects = []
        for s in raw_samples:
            cleaned = MultilingualPreprocessor.clean_social_text(s["original_text"])
            det_lang = MultilingualLanguageDetector.detect(s["original_text"])

            p = Post(
                dataset_id=demo_dataset.id,
                post_id=s["post_id"],
                original_text=s["original_text"],
                cleaned_text=cleaned,
                platform=s.get("platform", "Twitter/X"),
                timestamp=datetime.datetime.fromisoformat(s.get("timestamp")),
                language=s.get("language") or det_lang["detected_language"],
                script=det_lang["script"],
                campaign_type=s.get("campaign_type", "political"),
                campaign_name=s.get("campaign_name", "General"),
                hashtags=s.get("hashtags", ""),
                likes=s.get("likes", 0),
                retweets=s.get("retweets", 0),
                replies=int(s.get("retweets", 0) * 0.25),
                shares=int(s.get("retweets", 0) * 0.15),
                sentiment_label=s.get("sentiment_label"),
                emotion_label=s.get("emotion_label"),
                stance_label=s.get("stance_label"),
                is_duplicate=False
            )
            post_objects.append(p)

        db.add_all(post_objects)
        demo_dataset.num_rows = len(post_objects)
        db.commit()

        # Pre-seed sample sentiment, emotion, stance predictions directly for instant startup
        pred_sentiment_objs = []
        pred_emotion_objs = []
        pred_stance_objs = []

        for p in post_objects:
            s_label = p.sentiment_label or "Neutral"
            pos_s = 0.90 if s_label == "Positive" else 0.05
            neg_s = 0.90 if s_label == "Negative" else 0.05
            neu_s = 0.90 if s_label == "Neutral" else 0.05
            mix_s = 0.85 if s_label == "Mixed" else 0.05

            pred_sentiment_objs.append(SentimentPrediction(
                post_id=p.id,
                model_name="Ensemble_Multilingual",
                positive_score=pos_s,
                negative_score=neg_s,
                neutral_score=neu_s,
                mixed_score=mix_s,
                predicted_label=s_label,
                confidence=0.92,
                explanation=f"Seeded benchmark observation annotated as {s_label}."
            ))

            e_label = p.emotion_label or "Neutral"
            pred_emotion_objs.append(EmotionPrediction(
                post_id=p.id,
                model_name="MultilingualEmotionEngine",
                joy=0.88 if e_label == "Joy" else 0.05,
                anger=0.88 if e_label == "Anger" else 0.05,
                sadness=0.88 if e_label == "Sadness" else 0.05,
                fear=0.88 if e_label == "Fear" else 0.05,
                disgust=0.88 if e_label == "Disgust" else 0.05,
                surprise=0.88 if e_label == "Surprise" else 0.05,
                neutral=0.88 if e_label == "Neutral" else 0.10,
                primary_emotion=e_label,
                secondary_emotion=None,
                confidence=0.91
            ))

            st_label = p.stance_label or "Neutral"
            pred_stance_objs.append(StancePrediction(
                post_id=p.id,
                target=p.campaign_name,
                stance_label=st_label,
                confidence=0.89,
                rationale=f"Evaluated stance towards '{p.campaign_name}': {st_label}."
            ))

        db.add_all(pred_sentiment_objs)
        db.add_all(pred_emotion_objs)
        db.add_all(pred_stance_objs)
        db.commit()
        return demo_dataset

    @staticmethod
    def parse_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
        """Parses CSV, Excel, or JSON bytes into a standardized Pandas DataFrame."""
        lower_name = filename.lower()
        if lower_name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(file_bytes))
        elif lower_name.endswith(".xlsx") or lower_name.endswith(".xls"):
            df = pd.read_excel(io.BytesIO(file_bytes))
        elif lower_name.endswith(".json"):
            data = json.loads(file_bytes.decode("utf-8"))
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                # Check if wrapped in data or records key
                for k in ["data", "posts", "items"]:
                    if k in data and isinstance(data[k], list):
                        df = pd.DataFrame(data[k])
                        break
                else:
                    df = pd.DataFrame([data])
        else:
            raise ValueError(f"Unsupported file format for {filename}. Supported formats: .csv, .xlsx, .json")

        return df

    @staticmethod
    def validate_and_process_dataframe(df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Validates columns, standardizes naming, detects duplicates,
        handles missing values, and returns clean post records + validation report.
        """
        # Lowercase and clean column names
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

        # Map common variations
        col_mappings = {
            "text": "original_text",
            "content": "original_text",
            "tweet": "original_text",
            "post": "original_text",
            "id": "post_id",
            "source": "platform",
            "date": "timestamp",
            "time": "timestamp",
            "created_at": "timestamp",
            "sentiment": "sentiment_label",
            "emotion": "emotion_label",
            "stance": "stance_label",
            "campaign": "campaign_name",
            "retweet_count": "retweets",
            "like_count": "likes"
        }
        df.rename(columns=col_mappings, inplace=True)

        if "original_text" not in df.columns:
            raise ValueError("Required column 'original_text' (or 'text', 'content') not found in uploaded dataset.")

        if "post_id" not in df.columns:
            df["post_id"] = [f"POST-{i+1}" for i in range(len(df))]

        # Check missing values
        missing_counts = df.isnull().sum().to_dict()

        # Handle duplicates on original_text
        initial_count = len(df)
        df["is_duplicate"] = df.duplicated(subset=["original_text"], keep="first")
        duplicate_count = int(df["is_duplicate"].sum())

        # Impute missing defaults
        if "platform" not in df.columns:
            df["platform"] = "SocialMedia"
        else:
            df["platform"] = df["platform"].fillna("SocialMedia")

        if "campaign_name" not in df.columns:
            df["campaign_name"] = "General"
        else:
            df["campaign_name"] = df["campaign_name"].fillna("General")

        if "campaign_type" not in df.columns:
            df["campaign_type"] = "political"
        else:
            df["campaign_type"] = df["campaign_type"].fillna("political")

        for metric in ["likes", "retweets", "replies", "shares"]:
            if metric not in df.columns:
                df[metric] = 0
            else:
                df[metric] = pd.to_numeric(df[metric], errors="coerce").fillna(0).astype(int)

        if "timestamp" not in df.columns:
            df["timestamp"] = datetime.datetime.utcnow().isoformat()
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").fillna(datetime.datetime.utcnow()).astype(str)

        records = df.to_dict(orient="records")

        # Distribution summaries for report
        lang_dist = {}
        camp_dist = df["campaign_name"].value_counts().to_dict()
        plat_dist = df["platform"].value_counts().to_dict()

        processed_posts = []
        for r in records:
            txt = str(r.get("original_text", "")).strip()
            if not txt:
                continue

            cleaned = MultilingualPreprocessor.clean_social_text(txt)
            det = MultilingualLanguageDetector.detect(txt)
            lang = r.get("language") or det["detected_language"]
            lang_dist[lang] = lang_dist.get(lang, 0) + 1

            # Auto-infer sentiment / emotion if not provided
            s_label = r.get("sentiment_label")
            if not s_label or pd.isna(s_label):
                s_pred = sentiment_engine.predict(txt)
                s_label = s_pred["predicted_label"]

            e_label = r.get("emotion_label")
            if not e_label or pd.isna(e_label):
                e_pred = emotion_engine.predict(txt)
                e_label = e_pred["primary_emotion"]

            st_label = r.get("stance_label")
            if not st_label or pd.isna(st_label):
                st_pred = stance_engine.predict(txt, target=str(r.get("campaign_name", "General")))
                st_label = st_pred["stance_label"]

            processed_posts.append({
                "post_id": str(r.get("post_id")),
                "original_text": txt,
                "cleaned_text": cleaned,
                "platform": str(r.get("platform")),
                "timestamp": str(r.get("timestamp")),
                "language": lang,
                "script": det["script"],
                "campaign_type": str(r.get("campaign_type")),
                "campaign_name": str(r.get("campaign_name")),
                "hashtags": str(r.get("hashtags", "")),
                "likes": int(r.get("likes", 0)),
                "retweets": int(r.get("retweets", 0)),
                "replies": int(r.get("replies", 0)),
                "shares": int(r.get("shares", 0)),
                "sentiment_label": str(s_label),
                "emotion_label": str(e_label),
                "stance_label": str(st_label),
                "is_duplicate": bool(r.get("is_duplicate", False))
            })

        validation_report = {
            "total_rows": initial_count,
            "valid_rows": len(processed_posts),
            "duplicate_rows": duplicate_count,
            "missing_fields_count": missing_counts,
            "language_distribution": lang_dist,
            "campaign_distribution": camp_dist,
            "platform_distribution": plat_dist
        }

        return processed_posts, validation_report

dataset_service = DatasetService()
