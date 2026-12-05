import numpy as np
from typing import Dict, Any, Tuple, Optional
from backend.app.nlp.preprocessor import MultilingualPreprocessor, EMOJI_LEXICON
from backend.app.nlp.tokenizer import MultilingualTokenizer

EMOTIONS = ["Joy", "Anger", "Sadness", "Fear", "Disgust", "Surprise", "Neutral"]

# Multilingual Emotion Lexicon
EMOTION_LEXICON = {
    "Joy": {
        "happy", "joy", "celebrate", "win", "victory", "love", "awesome", "great", "delight", "proud", "congrats",
        "खुश", "खुशी", "जीत", "आनंद", "बधाई", "उत्साह", "गर्व", "प्यार", "शानदार", "सफलता",
        "khushi", "jeet", "badhiya", "pyar", "utsah", "garv", "shandar", "maza", "zabardast",
        "மகிழ்ச்சி", "வெற்றி", "ஆனந்தம்", "సంతోషం", "విజయం", "ఆనందం"
    },
    "Anger": {
        "angry", "rage", "furious", "hate", "mad", "corrupt", "cheat", "scam", "shame", "betrayal", "jail",
        "गुस्सा", "क्रोध", "नफ़रत", "शर्मनाक", "धोखा", "घोटाला", "चोर", "लूट", "बर्बाद",
        "gussa", "nafrat", "sharmnak", "dhokha", "ghotala", "chor", "loot", "bakwas", "jhuth",
        "கோபம்", "வெறுப்பு", "துரோகம்", "కోపం", "ద్వేషం", "మోసం"
    },
    "Sadness": {
        "sad", "crying", "unfortunate", "grief", "loss", "pain", "tragic", "depressed", "heartbroken", "poverty",
        "दुख", "उदासी", "शोक", "हानि", "दर्द", "त्रासदी", "गरीबी", "लाचार", "बेबसी",
        "dukh", "udaas", "dard", "afsos", "rone", "laachaar", "bebasi",
        "துக்கம்", "வருத்தம்", "கவலை", "బాధ", "విచారం", "దుఃఖం"
    },
    "Fear": {
        "fear", "afraid", "scared", "terror", "threat", "risk", "danger", "panic", "worry", "anxiety",
        "डर", "भय", "खतरा", "आतंक", "चिंता", "घबराहट", "धमकी",
        "dar", "khatra", "chinta", "aatank", "dhamki", "ghabrahat",
        "பயம்", "அச்சம்", "ஆபத்து", "భయం", "ప్రమాదం", "ఆందోళన"
    },
    "Disgust": {
        "disgust", "disgusting", "gross", "nasty", "vile", "sick", "shameful", "dirty", "trash", "vomit",
        "घृणा", "घिनौना", "घटिया", "बदबूदार", "शर्म", "नीच",
        "ghinauna", "ghatiya", "neech", "ganda", "sharmnak",
        "அருவருப்பு", "வெறுக்கத்தக்க", "అసహ్యం", "రోత"
    },
    "Surprise": {
        "shock", "surprise", "unbelievable", "unexpected", "astonished", "wow", "unreal", "miracle",
        "आश्चर्य", "हैरान", "अविश्वसनीय", "चौंकाने", "अद्भुत",
        "hairan", "chaunk", "chamatkar", "gazab", "kamaal",
        "ஆச்சரியம்", "அதிர்ச்சி", "ఆశ్చర్యం", "వింత"
    }
}

class EmotionAnalysisEngine:
    """
    Multilingual emotion classification engine detecting 7 distinct emotions:
    Joy, Anger, Sadness, Fear, Disgust, Surprise, and Neutral.
    """

    def predict(self, text: str) -> Dict[str, Any]:
        cleaned = MultilingualPreprocessor.clean_social_text(text).lower()
        tokens = set(MultilingualTokenizer.tokenize(cleaned))

        scores = {emo: 0.05 for emo in EMOTIONS}
        scores["Neutral"] = 0.20

        # Lexicon scoring
        matched_tokens = []
        for emo, keywords in EMOTION_LEXICON.items():
            matches = tokens.intersection(keywords)
            if matches:
                scores[emo] += len(matches) * 0.40
                matched_tokens.extend(list(matches))

        # Emoji emotion mapping
        for ch in text:
            if ch in EMOJI_LEXICON:
                emo_target = EMOJI_LEXICON[ch].get("emotion")
                if emo_target in scores:
                    scores[emo_target] += 0.55

        # Softmax normalization
        exp_scores = {k: np.exp(v) for k, v in scores.items()}
        sum_exp = sum(exp_scores.values())
        norm_scores = {k: round(float(v / sum_exp), 4) for k, v in exp_scores.items()}

        sorted_emotions = sorted(norm_scores.items(), key=lambda x: x[1], reverse=True)
        primary = sorted_emotions[0][0]
        confidence = sorted_emotions[0][1]

        secondary = None
        if sorted_emotions[1][1] >= 0.18 and sorted_emotions[1][0] != "Neutral":
            secondary = sorted_emotions[1][0]

        return {
            "text": text,
            "primary_emotion": primary,
            "secondary_emotion": secondary,
            "confidence": round(confidence, 3),
            "scores": norm_scores
        }

emotion_engine = EmotionAnalysisEngine()
