# Creator Content Similarity Search Engine

[![CI](https://github.com/Mhmiah8/Creator-Embedding-pr/actions/workflows/ci.yml/badge.svg)](https://github.com/Mhmiah8/Creator-Embedding-pr/actions/workflows/ci.yml)

A Python creator discovery engine with two search backends:

- **TF-IDF** vectors + cosine similarity (scikit-learn), the keyword baseline
- **Semantic embeddings** from a PyTorch sentence-transformer (`all-MiniLM-L6-v2`), searched as a vector index with a single matrix multiply and `torch.topk`

## Features

- Sample dataset of **100 creator bios** across gaming, streaming, and content creation
- Search function to find similar creators from a query bio
- Precision@10 evaluation metric
- Labelled evaluation set (`eval_set.py`): 20 plain-English queries (10 by genre, 10 by style) that avoid the bios' exact wording, each with 10 relevant creators
- `evaluate.py` compares both engines; CI runs it on every push and posts the scores in the job summary

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage Example

```python
from creator_similarity import (
    SAMPLE_CREATOR_BIOS,
    CreatorSimilarityEngine,
    evaluate_precision_at_10,
)

engine = CreatorSimilarityEngine(SAMPLE_CREATOR_BIOS)

query = "Competitive FPS streamer with ranked grind sessions and Twitch livestreams"
results = engine.search_similar_creators(query, top_k=5)

for creator in results:
    print(f"{creator['name']} -> score={creator['score']:.3f}")

# Precision@10 evaluation
example_eval_set = [
    {
        "query_bio": "Cozy simulation creator with weekly challenge episodes",
        "relevant_ids": {"creator_056", "creator_060", "creator_086"},
    }
]
print("Precision@10:", evaluate_precision_at_10(engine, example_eval_set))
```

## Evaluation

```bash
python evaluate.py
```

Measured in CI (GitHub Actions, Python 3.12, CPU), 20 labelled queries over 100 creators:

| Engine | Precision@10 |
|---|---|
| TF-IDF + cosine similarity (keyword baseline) | 0.19 |
| PyTorch sentence embeddings (`all-MiniLM-L6-v2`) + vector search | **0.55** |

The queries are deliberately reworded ("plays shooters like Valorant" rather than "FPS"), so keyword matching struggles and semantic embeddings nearly triple precision. The dataset is synthetic, so these numbers compare the two engines rather than predict real-world accuracy.

## Run Tests

```bash
python -m unittest -q
```
