import pytest
from backend.app.nlp.preprocessor import MultilingualPreprocessor
from backend.app.nlp.language_detector import MultilingualLanguageDetector
from backend.app.nlp.tokenizer import MultilingualTokenizer

def test_unicode_normalization():
    raw = "सड़क\u200Cपर विकास"
    normalized = MultilingualPreprocessor.normalize_unicode(raw)
    assert "विकास" in normalized

def test_hashtag_segmentation():
    tag = "#VikasBharat2024"
    segmented = MultilingualPreprocessor.segment_hashtag(tag)
    assert segmented == "Vikas Bharat 2024"

def test_clean_social_text():
    raw = "Check this policy link https://example.com/pol @User123! Great initiative #DigitalIndia"
    cleaned = MultilingualPreprocessor.clean_social_text(raw)
    assert "https://" not in cleaned
    assert "@User123" not in cleaned
    assert "Digital India" in cleaned

def test_script_detection():
    assert MultilingualPreprocessor.detect_script("This is in English") == "Latin"
    assert MultilingualPreprocessor.detect_script("यह हिंदी में लिखा गया वाक्य है") == "Devanagari"
    assert MultilingualPreprocessor.detect_script("இது தமிழில் எழுதப்பட்ட பதிவு") == "Tamil"
    assert MultilingualPreprocessor.detect_script("ఇది తెలుగులో ఉంది") == "Telugu"

def test_hinglish_code_mixed_detection():
    text = "Yeh scheme bohot achhi hai aur ground level par vikas ho raha hai."
    res = MultilingualLanguageDetector.detect(text)
    assert res["detected_language"] == "hi-Latn"
    assert res["romanized_indic"] is True

def test_multilingual_tokenizer():
    tokens = MultilingualTokenizer.tokenize("Digital India डिजिटल भारत 2024!")
    assert "Digital" in tokens
    assert "डिजिटल" in tokens
    assert "भारत" in tokens
    assert "2024" in tokens
