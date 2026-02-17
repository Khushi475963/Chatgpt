from __future__ import annotations

import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

from src.config import ModelConfig


class TopicModeler:
    def __init__(self, embedding_model_name: str | None = None) -> None:
        cfg = ModelConfig()
        self.embedding_model_name = embedding_model_name or cfg.topic_embedding_model
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        self.model = BERTopic(embedding_model=self.embedding_model, verbose=False)

    def fit_transform(self, docs: list[str]) -> tuple[list[int], list[float]]:
        topics, probs = self.model.fit_transform(docs)
        return topics, probs

    def topic_summary(self) -> pd.DataFrame:
        return self.model.get_topic_info()

    def topic_coherence_proxy(self) -> float:
        """Simple quality proxy: proportion of non-outlier docs."""
        info = self.model.get_topic_info()
        if info.empty:
            return 0.0
        outlier_row = info[info["Topic"] == -1]
        outlier_count = int(outlier_row["Count"].iloc[0]) if not outlier_row.empty else 0
        total = int(info["Count"].sum())
        return 0.0 if total == 0 else 1 - (outlier_count / total)
