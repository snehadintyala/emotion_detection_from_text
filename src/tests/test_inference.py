import os, sys
sys.path.append("src")
from app.utils.predictor import EmotionPredictor

def test_basic_prediction():
    p = EmotionPredictor()
    out = p.predict("I am so happy and relieved!", top_k=5)
    assert isinstance(out, list)
    assert len(out) >= 1
    assert {"label","score","selected"}.issubset(set(out[0].keys()))
