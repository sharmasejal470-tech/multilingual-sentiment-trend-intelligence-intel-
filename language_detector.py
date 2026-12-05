import re
from typing import Dict, Tuple, Any
from backend.app.nlp.preprocessor import MultilingualPreprocessor

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "hi-Latn": "Hinglish (Code-Mixed)",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "ml": "Malayalam",
    "kn": "Kannada",
    "mr": "Marathi",
    "gu": "Gujarati",
    "as": "Assamese",
    "or": "Odia"
}

# Hinglish / Romanized Indic frequent functional and political/marketing marker words
HINGLISH_LEXICON = {
    "aap", "hum", "tum", "mera", "meri", "apna", "apne", "ye", "yeh", "wo", "woh",
    "hai", "hain", "tha", "the", "thi", "hoga", "hogi", "nahi", "nahin", "mat",
    "kya", "kyun", "kaise", "kisko", "kaha", "kahan", "kab", "bohot", "bahut",
    "achha", "accha", "achhi", "bura", "badhiya", "shandar", "zindabad", "murdabad",
    "desh", "sarkar", "neta", "janta", "chunav", "vote", "vikas", "mudda", "bjp",
    "congress", "aapkisarkar", "yojana", "yuva", "kisan", "parivar", "bhai", "dost",
    "karega", "karenge", "karna", "dekho", "dekhte", "bolo", "bolte", "chahiye",
    "milna", "milega", "paisa", "loot", "chor", "dhokha", "khushi", "pyar", "deshbhakt",
    "sabka", "saath", "bharat", "hindustan", "namaste", "pranam", "shukriya", "dhanyawad",
    "waale", "waali", "wale", "wali", "ek", "do", "teen", "sirf", "bhi", "toh", "to"
}

# English stop & functional words
ENGLISH_LEXICON = {
    "the", "and", "is", "in", "it", "you", "that", "he", "was", "for", "on", "are",
    "as", "with", "his", "they", "i", "at", "be", "this", "have", "from", "or",
    "one", "had", "by", "word", "but", "not", "what", "all", "were", "we", "when",
    "your", "can", "said", "there", "use", "an", "each", "which", "she", "do", "how",
    "their", "if", "will", "up", "other", "about", "out", "many", "then", "them",
    "campaign", "election", "candidate", "voters", "policy", "economy", "product"
}

class MultilingualLanguageDetector:
    """
    Robust multilingual language and script detector for 13 Indic and global languages,
    specializing in code-mixed Hinglish and native Indic scripts.
    """

    @classmethod
    def detect(cls, text: str) -> Dict[str, Any]:
        cleaned = MultilingualPreprocessor.clean_social_text(text)
        script = MultilingualPreprocessor.detect_script(cleaned)

        detected_lang = "en"
        confidence = 0.85
        is_code_mixed = False
        romanized_indic = False

        # 1. Indic Native Scripts
        if script == "Tamil":
            detected_lang = "ta"
            confidence = 0.98
        elif script == "Telugu":
            detected_lang = "te"
            confidence = 0.98
        elif script == "Bengali":
            # Check for Assamese specific characters 'ৰ' (U+09F0) or 'ৱ' (U+09F1)
            if 'ৰ' in cleaned or 'ৱ' in cleaned:
                detected_lang = "as"
            else:
                detected_lang = "bn"
            confidence = 0.96
        elif script == "Gurmukhi":
            detected_lang = "pa"
            confidence = 0.98
        elif script == "Gujarati":
            detected_lang = "gu"
            confidence = 0.98
        elif script == "Kannada":
            detected_lang = "kn"
            confidence = 0.98
        elif script == "Malayalam":
            detected_lang = "ml"
            confidence = 0.98
        elif script == "Odia":
            detected_lang = "or"
            confidence = 0.98
        elif script == "Devanagari":
            # Distinguish Marathi and Hindi
            # Marathi character ळ (U+0933) or Marathi common terms
            marathi_markers = {'आहे', 'नाही', 'झाले', 'केले', 'करावे', 'म्हणून', 'कसा', 'निवडणूक', 'जनता', 'सरकार'}
            words = set(cleaned.split())
            if 'ळ' in cleaned or len(words.intersection(marathi_markers)) >= 1:
                detected_lang = "mr"
            else:
                detected_lang = "hi"
            confidence = 0.95

        # 2. Latin Script (English vs Hinglish / Romanized Indic)
        else:
            tokens = [t.lower() for t in re.findall(r'[a-zA-Z]+', cleaned)]
            total_tokens = len(tokens)

            if total_tokens > 0:
                hinglish_matches = [t for t in tokens if t in HINGLISH_LEXICON]
                english_matches = [t for t in tokens if t in ENGLISH_LEXICON]

                h_count = len(hinglish_matches)
                e_count = len(english_matches)

                if h_count >= 2 or (total_tokens <= 5 and h_count >= 1):
                    detected_lang = "hi-Latn"
                    romanized_indic = True
                    is_code_mixed = (e_count > 0)
                    confidence = min(0.95, 0.70 + 0.05 * h_count)
                elif h_count > 0 and e_count > 0:
                    detected_lang = "hi-Latn"
                    romanized_indic = True
                    is_code_mixed = True
                    confidence = 0.85
                else:
                    detected_lang = "en"
                    confidence = 0.92
            else:
                detected_lang = "en"
                confidence = 0.70

        _, emojis = MultilingualPreprocessor.extract_and_process_emojis(text)
        hashtags = MultilingualPreprocessor.extract_hashtags(text)
        tokens = cleaned.split()

        return {
            "detected_language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, "Unknown"),
            "script": script,
            "confidence": round(confidence, 3),
            "is_code_mixed": is_code_mixed,
            "romanized_indic": romanized_indic,
            "tokens": tokens[:20],
            "cleaned_text": cleaned,
            "emojis_found": [e["emoji"] for e in emojis],
            "hashtags_found": hashtags
        }
