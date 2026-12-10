"""Semantic creator search with PyTorch sentence embeddings.

Bios are encoded once with a pretrained sentence-transformer
(all-MiniLM-L6-v2, a PyTorch model) into L2-normalised vectors held in a
torch tensor. A query is encoded the same way and the index is searched
with a single matrix multiply (cosine similarity) followed by torch.topk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class EmbeddingSimilarityEngine:
    creators: list[dict[str, str]]
    model_name: str = DEFAULT_MODEL
    model: SentenceTransformer | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.creators:
            raise ValueError("creators dataset must not be empty")
        if self.model is None:
            self.model = SentenceTransformer(self.model_name, device="cpu")
        bios = [c["bio"] for c in self.creators]
        self.index = self._encode(bios)  # shape: (n_creators, dim)

    def _encode(self, texts: list[str]) -> torch.Tensor:
        return self.model.encode(
            texts, convert_to_tensor=True, normalize_embeddings=True
        )

    @torch.no_grad()
    def search_similar_creators(
        self, query_bio: str, top_k: int = 10
    ) -> list[dict[str, str | float]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        query = self._encode([query_bio])  # (1, dim)
        scores = (query @ self.index.T).squeeze(0)  # cosine similarity
        k = min(top_k, scores.shape[0])
        values, indices = torch.topk(scores, k)
        return [
            {
                "id": self.creators[i]["id"],
                "name": self.creators[i]["name"],
                "bio": self.creators[i]["bio"],
                "score": float(v),
            }
            for v, i in zip(values.tolist(), indices.tolist())
        ]
