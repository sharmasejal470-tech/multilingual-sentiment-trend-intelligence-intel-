import re
import unicodedata
from typing import List, Tuple, Dict, Any

# Unicode ranges for Indic scripts
INDIC_SCRIPT_RANGES = {
    "Devanagari": (0x0900, 0x097F),
    "Bengali": (0x0980, 0x09FF),
    "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF),
    "Odia": (0x0B00, 0x0B7F),
    "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF),
    "Malayalam": (0x0D00, 0x0D7F),
}

# Emoji sentiment & emotion dictionary for social media
EMOJI_LEXICON = {
    "❤️": {"sentiment": "Positive", "emotion": "Joy", "desc": "red heart"},
    "😍": {"sentiment": "Positive", "emotion": "Joy", "desc": "heart eyes"},
    "😊": {"sentiment": "Positive", "emotion": "Joy", "desc": "smiling face"},
    "👍": {"sentiment": "Positive", "emotion": "Joy", "desc": "thumbs up"},
    "🔥": {"sentiment": "Positive", "emotion": "Surprise", "desc": "fire"},
    "🎉": {"sentiment": "Positive", "emotion": "Joy", "desc": "party popper"},
    "🚀": {"sentiment": "Positive", "emotion": "Surprise", "desc": "rocket"},
    "👏": {"sentiment": "Positive", "emotion": "Joy", "desc": "clapping hands"},
    "🙏": {"sentiment": "Positive", "emotion": "Neutral", "desc": "folded hands"},
    "🇮🇳": {"sentiment": "Positive", "emotion": "Joy", "desc": "India flag"},
    "😡": {"sentiment": "Negative", "emotion": "Anger", "desc": "pouting face"},
    "🤬": {"sentiment": "Negative", "emotion": "Anger", "desc": "cursing face"},
    "👎": {"sentiment": "Negative", "emotion": "Disgust", "desc": "thumbs down"},
    "😭": {"sentiment": "Negative", "emotion": "Sadness", "desc": "loudly crying"},
    "😢": {"sentiment": "Negative", "emotion": "Sadness", "desc": "crying face"},
    "🤮": {"sentiment": "Negative", "emotion": "Disgust", "desc": "vomiting"},
    "💩": {"sentiment": "Negative", "emotion": "Disgust", "desc": "poop"},
    "😱": {"sentiment": "Negative", "emotion": "Fear", "desc": "screaming fear"},
    "😨": {"sentiment": "Negative", "emotion": "Fear", "desc": "fearful face"},
    "🤔": {"sentiment": "Neutral", "emotion": "Surprise", "desc": "thinking face"},
    "😐": {"sentiment": "Neutral", "emotion": "Neutral", "desc": "neutral face"},
    "🤡": {"sentiment": "Negative", "emotion": "Disgust", "desc": "clown face"},
    "💔": {"sentiment": "Negative", "emotion": "Sadness", "desc": "broken heart"},
    "😲": {"sentiment": "Neutral", "emotion": "Surprise", "desc": "astonished face"},
}

class MultilingualPreprocessor:
    """
    Research-grade multilingual text preprocessor with Indic script support,
    Unicode normalization, code-mixing detection, emoji processing, and hashtag segmentation.
    """

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """
        Normalizes Unicode to NFKC form while preserving Indic virama/halant semantics.
        Removes stray non-printable characters.
        """
        if not text:
            return ""
        # Canonical decomposition followed by canonical composition
        normalized = unicodedata.normalize("NFKC", text)
        # Preserve ZWJ (U+200D) and ZWNJ (U+200C) essential for Indic conjuncts, strip other invisible controls
        cleaned_chars = []
        for ch in normalized:
            code = ord(ch)
            if code in (0x200C, 0x200D) or unicodedata.category(ch) != "Cc":
                cleaned_chars.append(ch)
        return "".join(cleaned_chars)

    @staticmethod
    def extract_and_process_emojis(text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Extracts emojis, maps their sentiment/emotion, and provides descriptive tokens.
        """
        emojis_found = []
        for ch in text:
            if ch in EMOJI_LEXICON:
                emojis_found.append({
                    "emoji": ch,
                    "sentiment": EMOJI_LEXICON[ch]["sentiment"],
                    "emotion": EMOJI_LEXICON[ch]["emotion"],
                    "desc": EMOJI_LEXICON[ch]["desc"]
                })
        return text, emojis_found

    @staticmethod
    def segment_hashtag(hashtag: str) -> str:
        """
        Segments camelCase, PascalCase, or number-separated hashtags.
        E.g., '#VikasBharat2024' -> 'Vikas Bharat 2024'
        """
        tag = hashtag.lstrip("#")
        # Split on uppercase letters or digits
        segmented = re.sub(r'([A-Z][a-z]+)', r' \1', tag)
        segmented = re.sub(r'([0-9]+)', r' \1', segmented)
        segmented = re.sub(r'\s+', ' ', segmented)
        return segmented.strip()

    @staticmethod
    def extract_hashtags(text: str) -> List[str]:
        """Extracts unique hashtag tokens from raw text."""
        return re.findall(r'#\w+', text)

    @staticmethod
    def clean_social_text(text: str, keep_emojis: bool = True) -> str:
        """
        Cleans URLs, user mentions, duplicate spaces, and normalizes social markup.
        """
        if not text:
            return ""
        # 1. Unicode normalization
        t = MultilingualPreprocessor.normalize_unicode(text)
        # 2. Remove URLs
        t = re.sub(r'https?://\S+|www\.\S+', '', t)
        # 3. Clean user mentions (replace @user with placeholder or clean)
        t = re.sub(r'@\w+', '', t)
        # 4. Remove HTML entities
        t = re.sub(r'&[a-z]+;', '', t)
        # 5. Segment hashtags in text while preserving keywords
        hashtags = re.findall(r'#\w+', t)
        for ht in hashtags:
            seg = MultilingualPreprocessor.segment_hashtag(ht)
            t = t.replace(ht, f" {seg} ")
        # 6. Normalize punctuation repetitions (e.g. '!!!!' -> '!')
        t = re.sub(r'([!?.]){2,}', r'\1', t)
        # 7. Collapse whitespace
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    @staticmethod
    def detect_script(text: str) -> str:
        """
        Determines predominant script of the text.
        Returns: 'Devanagari', 'Tamil', 'Telugu', 'Bengali', 'Gujarati', 'Gurmukhi', 'Kannada', 'Malayalam', 'Odia', 'Latin', or 'Mixed'
        """
        script_counts = {script: 0 for script in INDIC_SCRIPT_RANGES}
        latin_count = 0
        total_letters = 0

        for ch in text:
            code = ord(ch)
            if 'A' <= ch <= 'Z' or 'a' <= ch <= 'z':
                latin_count += 1
                total_letters += 1
                continue
            for script, (start, end) in INDIC_SCRIPT_RANGES.items():
                if start <= code <= end:
                    script_counts[script] += 1
                    total_letters += 1
                    break

        if total_letters == 0:
            return "Latin"

        # Check dominant script
        max_indic_script, max_count = max(script_counts.items(), key=lambda x: x[1])
        if max_count > 0 and max_count >= 0.3 * total_letters:
            return max_indic_script
        if latin_count >= 0.5 * total_letters:
            return "Latin"

        return "Mixed"
