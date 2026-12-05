from fastapi import APIRouter
from backend.app.schemas.schemas import LanguageDetectionRequest, LanguageDetectionResponse
from backend.app.nlp.language_detector import MultilingualLanguageDetector
from backend.app.nlp.preprocessor import MultilingualPreprocessor

router = APIRouter(prefix="/nlp", tags=["NLP Engine"])

@router.post("/detect-language", response_model=LanguageDetectionResponse)
def detect_language(request: LanguageDetectionRequest):
    result = MultilingualLanguageDetector.detect(request.text)
    return result

@router.post("/clean-text")
def clean_text(request: LanguageDetectionRequest):
    cleaned = MultilingualPreprocessor.clean_social_text(request.text)
    script = MultilingualPreprocessor.detect_script(request.text)
    hashtags = MultilingualPreprocessor.extract_hashtags(request.text)
    _, emojis = MultilingualPreprocessor.extract_and_process_emojis(request.text)
    return {
        "original_text": request.text,
        "cleaned_text": cleaned,
        "detected_script": script,
        "hashtags": hashtags,
        "emojis": emojis
    }
