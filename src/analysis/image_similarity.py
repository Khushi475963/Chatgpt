from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.config import ModelConfig


class ImageSimilarityAnalyzer:
    def __init__(self, model_name: str | None = None) -> None:
        cfg = ModelConfig()
        self.model_name = model_name or cfg.clip_model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)

    def _embed_images(self, image_paths: Iterable[str]) -> np.ndarray:
        embeddings = []
        for p in image_paths:
            image = Image.open(p).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                feats = self.model.get_image_features(**inputs)
                feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            embeddings.append(feats.cpu().numpy()[0])
        return np.array(embeddings)

    @staticmethod
    def _cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b.T

    @staticmethod
    def normalize_similarity(sim_value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
        """Normalize similarity to [0, 1] range for trust score integration."""
        if max_val == min_val:
            return 0.0
        return float(np.clip((sim_value - min_val) / (max_val - min_val), 0.0, 1.0))

    def hotel_similarity_index(self, official_images: list[str], user_images: list[str]) -> float:
        if not official_images or not user_images:
            return 0.0

        off = self._embed_images(official_images)
        usr = self._embed_images(user_images)
        sim_matrix = self._cosine_similarity_matrix(off, usr)

        # Robust index: average of each official image's best matching user image.
        per_official_best = sim_matrix.max(axis=1)
        raw_index = float(per_official_best.mean())
        return self.normalize_similarity(raw_index, min_val=0.0, max_val=1.0)


if __name__ == "__main__":
    analyzer = ImageSimilarityAnalyzer()
    official = [str(p) for p in Path("data/raw/images/official").glob("*.jpg")]
    user = [str(p) for p in Path("data/raw/images/user").glob("*.jpg")]
    print("Similarity:", analyzer.hotel_similarity_index(official, user))
