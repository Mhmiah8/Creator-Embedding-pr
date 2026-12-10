"""Compare TF-IDF and PyTorch embedding search on the labelled eval set.

Run: python evaluate.py
Prints precision@10 for each engine and writes results.json.
"""

from __future__ import annotations

import json
import platform
import time

from creator_similarity import (
    SAMPLE_CREATOR_BIOS,
    CreatorSimilarityEngine,
    evaluate_precision_at_10,
)
from eval_set import EVAL_SET


def main() -> None:
    results = {}

    t0 = time.perf_counter()
    tfidf = CreatorSimilarityEngine(SAMPLE_CREATOR_BIOS)
    results["tfidf"] = {"precision_at_10": evaluate_precision_at_10(tfidf, EVAL_SET)}
    results["tfidf"]["seconds"] = time.perf_counter() - t0

    from embedding_engine import DEFAULT_MODEL, EmbeddingSimilarityEngine

    t0 = time.perf_counter()
    emb = EmbeddingSimilarityEngine(SAMPLE_CREATOR_BIOS)
    results["embeddings"] = {
        "model": DEFAULT_MODEL,
        "precision_at_10": evaluate_precision_at_10(emb, EVAL_SET),
    }
    results["embeddings"]["seconds"] = time.perf_counter() - t0

    results["queries"] = len(EVAL_SET)
    results["creators"] = len(SAMPLE_CREATOR_BIOS)
    results["python"] = platform.python_version()

    print(f"Eval set: {len(EVAL_SET)} queries, {len(SAMPLE_CREATOR_BIOS)} creators, 10 relevant each")
    print(f"TF-IDF      precision@10: {results['tfidf']['precision_at_10']:.3f}")
    print(f"Embeddings  precision@10: {results['embeddings']['precision_at_10']:.3f}  ({DEFAULT_MODEL})")
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
