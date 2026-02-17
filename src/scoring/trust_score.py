from __future__ import annotations

import math


def normalize_review_volume(review_count: int, k: int = 100) -> float:
    """Saturating function in [0,1]; k is scale where curve starts flattening."""
    if review_count <= 0:
        return 0.0
    return min(1.0, math.log1p(review_count) / math.log1p(k))


def normalize_rating(rating: float, min_rating: float = 1.0, max_rating: float = 5.0) -> float:
    if rating is None:
        return 0.0
    clipped = max(min_rating, min(max_rating, rating))
    return (clipped - min_rating) / (max_rating - min_rating)


def compute_trust_score(
    sentiment_index: float,
    image_similarity_index: float,
    review_count: int,
    rating: float,
    weights: dict[str, float] | None = None,
) -> float:
    """
    Trust Score Formula (0-100):
        score = 100 * (
            w_s * sentiment_index
          + w_i * image_similarity_index
          + w_v * review_volume_index
          + w_r * rating_index
        )
    where each index is normalized to [0,1].
    """
    w = weights or {"sentiment": 0.35, "image": 0.30, "volume": 0.15, "rating": 0.20}

    review_volume_index = normalize_review_volume(review_count)
    rating_index = normalize_rating(rating)

    score = 100 * (
        w["sentiment"] * sentiment_index
        + w["image"] * image_similarity_index
        + w["volume"] * review_volume_index
        + w["rating"] * rating_index
    )
    return round(score, 2)
