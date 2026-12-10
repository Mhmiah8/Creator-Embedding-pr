import unittest

import torch

from creator_similarity import SAMPLE_CREATOR_BIOS
from embedding_engine import EmbeddingSimilarityEngine
from eval_set import EVAL_SET


class _GenreStubModel:
    """Tiny stand-in for SentenceTransformer so tests run offline.

    It embeds a text as a one-hot vector of which genre word it contains,
    which is enough to check ranking, top-k and normalisation logic.
    """

    words = ["fps", "rpg", "moba", "speedrun", "sandbox"]

    def encode(self, texts, convert_to_tensor=True, normalize_embeddings=True):
        rows = []
        for t in texts:
            v = torch.tensor([1.0 if w in t.lower() else 0.0 for w in self.words] + [0.01])
            rows.append(v / v.norm())
        return torch.stack(rows)


class EmbeddingEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = EmbeddingSimilarityEngine(SAMPLE_CREATOR_BIOS, model=_GenreStubModel())

    def test_index_shape(self) -> None:
        self.assertEqual(len(SAMPLE_CREATOR_BIOS), self.engine.index.shape[0])

    def test_top_k_ranked_and_relevant(self) -> None:
        results = self.engine.search_similar_creators("an FPS creator", top_k=10)
        self.assertEqual(10, len(results))
        self.assertGreaterEqual(results[0]["score"], results[-1]["score"])
        self.assertTrue(all("FPS" in r["bio"] for r in results))

    def test_rejects_bad_top_k(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.search_similar_creators("x", top_k=0)


class EvalSetTests(unittest.TestCase):
    def test_every_query_has_ten_relevant(self) -> None:
        self.assertEqual(20, len(EVAL_SET))
        for item in EVAL_SET:
            self.assertEqual(10, len(item["relevant_ids"]))


if __name__ == "__main__":
    unittest.main()
