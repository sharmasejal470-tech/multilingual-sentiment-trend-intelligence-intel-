from typing import Dict, List, Any
from sqlalchemy.orm import Session
from backend.app.database.models import Post
from backend.app.nlp.preprocessor import MultilingualPreprocessor
from collections import Counter

class CampaignIntelligenceService:
    """
    Head-to-Head Comparative Intelligence Service analyzing multi-dimensional
    sentiment distributions, emotion radars, topic profiles, and virality factors.
    """

    @staticmethod
    def compare_campaigns(db: Session, dataset_id: int, campaign_a: str, campaign_b: str) -> Dict[str, Any]:
        all_posts = db.query(Post).filter(Post.dataset_id == dataset_id).all()
        total_posts_dataset = len(all_posts)

        posts_a = [p for p in all_posts if p.campaign_name == campaign_a]
        posts_b = [p for p in all_posts if p.campaign_name == campaign_b]

        summary_a = CampaignIntelligenceService._summarize_campaign(posts_a, total_posts_dataset)
        summary_b = CampaignIntelligenceService._summarize_campaign(posts_b, total_posts_dataset)

        # Comparative Delta metrics
        net_sent_diff = round(summary_a["net_sentiment_score"] - summary_b["net_sentiment_score"], 2)
        sov_diff = round(summary_a["share_of_voice_pct"] - summary_b["share_of_voice_pct"], 2)
        eng_diff = round(summary_a["avg_engagement"] - summary_b["avg_engagement"], 2)

        # Generate Research Insight Takeaway
        if net_sent_diff > 15:
            takeaway = (
                f"Campaign '{campaign_a}' commands a decisively superior Net Sentiment Score (+{net_sent_diff} pts) "
                f"compared to '{campaign_b}', primarily driven by high public joy and affirmative policy discussion."
            )
        elif net_sent_diff < -15:
            takeaway = (
                f"Campaign '{campaign_b}' leads Net Sentiment by {abs(net_sent_diff)} pts. "
                f"'{campaign_a}' experiences higher grievance volume with anger and frustration dominating discourse."
            )
        else:
            takeaway = (
                f"Both campaigns show highly competitive and polarized engagement with a narrow Net Sentiment gap of {abs(net_sent_diff)} pts. "
                f"Audience sentiment shifts largely align with language demographics and platform mediums."
            )

        return {
            "campaign_a": summary_a,
            "campaign_b": summary_b,
            "head_to_head_delta": {
                "net_sentiment_delta": net_sent_diff,
                "share_of_voice_delta": sov_diff,
                "engagement_delta": eng_diff,
                "higher_sentiment_leader": campaign_a if net_sent_diff > 0 else campaign_b,
                "higher_volume_leader": campaign_a if sov_diff > 0 else campaign_b
            },
            "analytical_takeaway": takeaway
        }

    @staticmethod
    def _summarize_campaign(posts: List[Post], total_in_dataset: int) -> Dict[str, Any]:
        if not posts:
            return {
                "campaign_name": "None",
                "campaign_type": "None",
                "total_posts": 0,
                "share_of_voice_pct": 0.0,
                "sentiment_distribution": {"Positive": 0, "Negative": 0, "Neutral": 0, "Mixed": 0},
                "net_sentiment_score": 0.0,
                "top_emotions": {},
                "top_hashtags": [],
                "top_topics": [],
                "avg_engagement": 0.0,
                "language_shares": {},
                "temporal_sentiment": []
            }

        c_name = posts[0].campaign_name
        c_type = posts[0].campaign_type
        count = len(posts)
        sov = round((count / max(1, total_in_dataset)) * 100.0, 1)

        # Sentiment counts
        sent_counts = {"Positive": 0, "Negative": 0, "Neutral": 0, "Mixed": 0}
        for p in posts:
            label = p.sentiment_label or "Neutral"
            if label in sent_counts:
                sent_counts[label] += 1

        sent_dist = {k: round((v / count) * 100.0, 1) for k, v in sent_counts.items()}
        # Net Sentiment Score = (Positive % - Negative %)
        net_score = round(sent_dist["Positive"] - sent_dist["Negative"], 1)

        # Emotions
        emo_counts = Counter(p.emotion_label for p in posts if p.emotion_label)

        # Hashtags
        tag_counts = Counter()
        for p in posts:
            tags = MultilingualPreprocessor.extract_hashtags(p.original_text)
            for t in tags:
                tag_counts[t] += 1
        top_tags = [{"hashtag": t, "count": cnt} for t, cnt in tag_counts.most_common(5)]

        # Languages
        lang_counts = Counter(p.language for p in posts if p.language)
        lang_shares = {k: round((v / count) * 100.0, 1) for k, v in lang_counts.items()}

        # Avg Engagement
        total_eng = sum(p.likes + (2 * p.retweets) for p in posts)
        avg_eng = round(total_eng / count, 1)

        # Temporal trajectory (grouped by date)
        temporal_dict = {}
        for p in posts:
            dt_str = p.timestamp.strftime("%Y-%m-%d") if p.timestamp else "2024-10-15"
            if dt_str not in temporal_dict:
                temporal_dict[dt_str] = {"date": dt_str, "Positive": 0, "Negative": 0, "Neutral": 0, "volume": 0}
            temporal_dict[dt_str]["volume"] += 1
            if p.sentiment_label in ["Positive", "Negative", "Neutral"]:
                temporal_dict[dt_str][p.sentiment_label] += 1

        temporal_list = sorted(list(temporal_dict.values()), key=lambda x: x["date"])

        return {
            "campaign_name": c_name,
            "campaign_type": c_type,
            "total_posts": count,
            "share_of_voice_pct": sov,
            "sentiment_distribution": sent_dist,
            "net_sentiment_score": net_score,
            "top_emotions": dict(emo_counts.most_common(5)),
            "top_hashtags": top_tags,
            "top_topics": [t["hashtag"] for t in top_tags[:3]],
            "avg_engagement": avg_eng,
            "language_shares": lang_shares,
            "temporal_sentiment": temporal_list
        }

campaign_service = CampaignIntelligenceService()
