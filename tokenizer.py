import re
from typing import List

# Indic and English stopwords
MULTILINGUAL_STOPWORDS = {
    # English
    "the", "a", "an", "in", "on", "at", "for", "to", "of", "and", "or", "is", "are", "was",
    "were", "it", "this", "that", "with", "by", "from", "be", "have", "has", "had", "do", "does",
    # Hindi Devanagari
    "है", "हैं", "का", "के", "की", "में", "से", "को", "पर", "यह", "वह", "और", "भी", "ने", "तो",
    "था", "थी", "थे", "हो", "गया", "गई", "कहा", "किया", "कर", "दिया", "लिए", "तक", "इस", "उस",
    # Hinglish
    "hai", "hain", "ka", "ke", "ki", "ko", "se", "mein", "me", "yeh", "woh", "aur", "bhi", "ne",
    "toh", "tha", "thi", "the", "ho", "gaya", "gayi", "karega", "diya", "liye", "tak", "is", "us"
}

class MultilingualTokenizer:
    """
    Tokenizer supporting multilingual Indic script words, code-mixed tokens,
    and subword n-gram generation for feature representation.
    """

    @staticmethod
    def tokenize(text: str, remove_stopwords: bool = False) -> List[str]:
        if not text:
            return []
        # Pattern captures:
        # 1. Unicode Indic script word sequences (combining marks, viramas, matras)
        # 2. Latin word sequences
        # 3. Numeric tokens
        pattern = re.compile(r'[\u0900-\u0D7F]+|[a-zA-Z0-9_]+')
        tokens = pattern.findall(text)
        if remove_stopwords:
            tokens = [t for t in tokens if t.lower() not in MULTILINGUAL_STOPWORDS]
        return tokens

    @staticmethod
    def char_ngrams(text: str, n: int = 3) -> List[str]:
        """Generates character n-grams, especially effective for morphologically rich Indic languages and misspellings."""
        cleaned = re.sub(r'\s+', ' ', text).strip()
        if len(cleaned) < n:
            return [cleaned] if cleaned else []
        return [cleaned[i:i+n] for i in range(len(cleaned) - n + 1)]

    @staticmethod
    def word_ngrams(tokens: List[str], n: int = 2) -> List[str]:
        """Generates word n-grams (e.g. bigrams or trigrams)."""
        if len(tokens) < n:
            return []
        return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
