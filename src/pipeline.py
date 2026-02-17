from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.analysis.image_similarity import ImageSimilarityAnalyzer
from src.analysis.sentiment import ReviewSentimentAnalyzer
from src.analysis.topic_modeling import TopicModeler
from src.config import Paths
from src.scoring.trust_score import compute_trust_score


def run_pipeline(paths: Paths | None = None) -> pd.DataFrame:
    paths = paths or Paths()
    reviews_path = paths.raw_data / "hotel_reviews_raw.csv"
    manifest_path = paths.raw_data / "image_manifest.json"

    reviews_df = pd.read_csv(reviews_path)
    manifest = json.loads(Path(manifest_path).read_text())

    sentiment = ReviewSentimentAnalyzer()
    sent_df = sentiment.score_reviews(reviews_df["review_text"].fillna("").tolist())
    reviews_df = pd.concat([reviews_df.reset_index(drop=True), sent_df], axis=1)

    topic_model = TopicModeler()
    topics, probs = topic_model.fit_transform(reviews_df["review_text"].fillna("").tolist())
    reviews_df["topic"] = topics
    reviews_df["topic_prob"] = probs

    image_sim = ImageSimilarityAnalyzer()

    outputs = []
    for hotel_name, group in reviews_df.groupby("hotel_name"):
        mean_sentiment = sentiment.aggregate_sentiment(group["sentiment_score"])
        rating = float(group["rating"].dropna().mean()) if not group["rating"].dropna().empty else 0.0
        review_count = int(group.shape[0])

        source_page = group["source_page"].iloc[0]
        related_manifest = [x for x in manifest if x.get("source_page") == source_page]
        official = related_manifest[0]["official_image_paths"] if related_manifest else []
        user = related_manifest[0]["user_image_paths"] if related_manifest else []
        similarity_index = image_sim.hotel_similarity_index(official, user)

        trust_score = compute_trust_score(
            sentiment_index=mean_sentiment,
            image_similarity_index=similarity_index,
            review_count=review_count,
            rating=rating,
        )

        outputs.append(
            {
                "hotel_name": hotel_name,
                "location": group["location"].iloc[0],
                "rating": rating,
                "review_volume": review_count,
                "sentiment_index": round(mean_sentiment, 4),
                "image_similarity_index": round(similarity_index, 4),
                "trust_score": trust_score,
            }
        )

    out_df = pd.DataFrame(outputs).sort_values("trust_score", ascending=False)
    out_df.to_csv(paths.processed_data / "hotel_trust_scores.csv", index=False)
    topic_model.topic_summary().to_csv(paths.reports / "topic_summary.csv", index=False)
    return out_df


if __name__ == "__main__":
    result = run_pipeline()
    print(result.head())
