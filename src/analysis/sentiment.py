from __future__ import annotations

import pandas as pd
from transformers import pipeline

from src.config import ModelConfig


class ReviewSentimentAnalyzer:
    def __init__(self, model_name: str | None = None) -> None:
        cfg = ModelConfig()
        self.model_name = model_name or cfg.sentiment_model_name
        self.pipe = pipeline("sentiment-analysis", model=self.model_name)

    def score_reviews(self, reviews: list[str], batch_size: int = 16) -> pd.DataFrame:
        preds = self.pipe(reviews, truncation=True, batch_size=batch_size)
        df = pd.DataFrame(preds)
        # Map labels to a signed scale [-1, 1].
        df["sentiment_score"] = df.apply(
            lambda x: x["score"] if x["label"].upper().startswith("POS") else -x["score"], axis=1
        )
        return df

    @staticmethod
    def aggregate_sentiment(sentiment_scores: pd.Series) -> float:
        """Convert from [-1, 1] to [0, 1] for trust score usage."""
        if sentiment_scores.empty:
            return 0.0
        mean_signed = float(sentiment_scores.mean())
        return (mean_signed + 1) / 2
