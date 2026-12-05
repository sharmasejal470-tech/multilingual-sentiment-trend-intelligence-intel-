import pytest
from backend.app.models.sentiment_engine import sentiment_engine
from backend.app.models.emotion_engine import emotion_engine
from backend.app.models.stance_engine import stance_engine

def test_sentiment_positive_prediction():
    text = "Great leadership and historic economic development for our state!"
    res = sentiment_engine.predict(text)
    assert res["predicted_label"] == "Positive"
    assert res["confidence"] > 0.5
    assert "scores" in res

def test_sentiment_negative_prediction():
    text = "Huge corruption scam exposed. The administration completely failed the public! 😡"
    res = sentiment_engine.predict(text)
    assert res["predicted_label"] == "Negative"
    assert res["confidence"] > 0.5

def test_sentiment_mixed_prediction():
    text = "The new smartphone camera is fantastic, but the battery backup is completely terrible and dies quickly."
    res = sentiment_engine.predict(text)
    assert res["predicted_label"] == "Mixed"

def test_emotion_detection():
    joy_text = "Celebrations everywhere! We won the election with a historic majority 🎉"
    joy_res = emotion_engine.predict(joy_text)
    assert joy_res["primary_emotion"] == "Joy"

    anger_text = "I am furious at the corruption and cheating by the officials! 😡"
    anger_res = emotion_engine.predict(anger_text)
    assert anger_res["primary_emotion"] == "Anger"

def test_stance_detection():
    # Stance with explicit target mention
    support_text = "I full heartedly support Bharat Vikas 2024 and vote for their honesty!"
    s_res = stance_engine.predict(support_text, target="Bharat Vikas 2024")
    assert s_res["stance_label"] == "Support"

    oppose_text = "We completely oppose Bharat Vikas 2024 and boycott their empty rally."
    o_res = stance_engine.predict(oppose_text, target="Bharat Vikas 2024")
    assert o_res["stance_label"] == "Oppose"

    # When target is not mentioned, stance remains Unclear
    unclear_text = "Weather is hot today and traffic is terrible on main road."
    u_res = stance_engine.predict(unclear_text, target="Bharat Vikas 2024")
    assert u_res["stance_label"] == "Unclear"
