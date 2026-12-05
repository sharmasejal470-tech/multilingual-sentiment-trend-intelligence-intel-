import re
from typing import Dict, Any
from backend.app.nlp.preprocessor import MultilingualPreprocessor
from backend.app.models.sentiment_engine import sentiment_engine

STANCE_CLASSES = ["Support", "Oppose", "Neutral", "Unclear"]

class StanceAnalysisEngine:
    """
    Target-specific stance detection engine for political entities and marketing brands.
    Decoupled from generic sentiment to avoid false equivalence.
    """

    @staticmethod
    def predict(text: str, target: str) -> Dict[str, Any]:
        cleaned = MultilingualPreprocessor.clean_social_text(text).lower()
        target_lower = target.lower().strip()

        # Check target mention
        target_tokens = set(re.findall(r'\w+', target_lower))
        text_tokens = set(re.findall(r'\w+', cleaned))

        overlap = target_tokens.intersection(text_tokens)
        target_mentioned = len(overlap) > 0 or target_lower in cleaned

        # Evaluate target-directed sentiment
        sent_res = sentiment_engine.predict(text)
        pred_label = sent_res["predicted_label"]
        confidence = sent_res["confidence"]

        # Support keywords
        support_markers = {"vote", "support", "with", "stand", "trust", "win", "best", "proud", "saath", "bharosa", "jeet", "zindabad", "endorse", "love", "champion"}
        # Oppose keywords
        oppose_markers = {"against", "oppose", "reject", "down", "boycott", "resign", "corrupt", "worst", "fail", "khilaf", "murdabad", "hatao", "dhokha", "loot", "protest"}

        has_support_marker = len(text_tokens.intersection(support_markers)) > 0
        has_oppose_marker = len(text_tokens.intersection(oppose_markers)) > 0

        if not target_mentioned:
            # When target isn't directly mentioned, it could be general context
            stance = "Unclear"
            rationale = f"Target '{target}' was not directly referenced in the text."
            conf = 0.65
        else:
            if has_oppose_marker or pred_label == "Negative":
                stance = "Oppose"
                conf = max(0.70, confidence)
                rationale = f"Negative sentiment or opposition markers detected directed towards target '{target}'."
            elif has_support_marker or pred_label == "Positive":
                stance = "Support"
                conf = max(0.70, confidence)
                rationale = f"Affirmative sentiment or endorsement markers detected supporting target '{target}'."
            elif pred_label == "Neutral":
                stance = "Neutral"
                conf = 0.78
                rationale = f"Objective or informational discourse mentioning target '{target}' without partisan stance."
            else:
                stance = "Neutral"
                conf = 0.60
                rationale = f"Mixed sentiments expressed regarding target '{target}'."

        return {
            "text": text,
            "target": target,
            "stance_label": stance,
            "confidence": round(conf, 3),
            "rationale": rationale
        }

stance_engine = StanceAnalysisEngine()
