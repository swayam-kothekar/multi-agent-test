# predictor.py
import numpy as np
from sklearn.linear_model import LinearRegression
import json

# Very small example predictor - placeholder
def simple_feature_builder(summaries):
    """
    Convert summaries (list of dicts) into numeric features.
    Example features: avg_sentiment, count_negative, count_positive, recency_score
    """
    sentiments = [s.get("sentiment", 0.0) for s in summaries]
    avg_sentiment = float(np.mean(sentiments)) if sentiments else 0.0
    count_pos = sum(1 for s in sentiments if s > 0.2)
    count_neg = sum(1 for s in sentiments if s < -0.2)
    recency = max([s.get("days_ago", 30) for s in summaries]) if summaries else 30
    recency_score = max(0, (30 - recency) / 30)
    return {
        "avg_sentiment": avg_sentiment,
        "count_pos": count_pos,
        "count_neg": count_neg,
        "recency_score": recency_score
    }

def trivial_predictor(features):
    """
    Use a heuristic to give a directional prediction and numeric score.
    This is placeholder; you can replace with a trained ML model later.
    """
    score = (
        features["avg_sentiment"] * 0.6 +
        (features["count_pos"] - features["count_neg"]) * 0.1 +
        features["recency_score"] * 0.3
    )
    # normalize into -1..1 (clamp)
    score = max(-1.0, min(1.0, score))
    direction = "UP" if score > 0.05 else ("DOWN" if score < -0.05 else "FLAT")
    return {"direction": direction, "score": float(score)}
