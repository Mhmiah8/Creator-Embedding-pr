"""Labelled evaluation set for the creator search engines.

Each query is written in everyday language and avoids copying the exact
words from the bios, so a search engine has to match meaning rather than
keywords. Relevance is defined by the dataset's own labels: a creator is
relevant when its genre (or style) matches what the query asks for. Every
query therefore has exactly 10 relevant creators, so a perfect engine
scores 1.0 on precision@10.
"""

from __future__ import annotations

from creator_similarity import SAMPLE_CREATOR_BIOS, EvaluationItem

# (query, label field, label value)
_QUERIES: list[tuple[str, str, str]] = [
    # Genre queries
    ("Plays shooters like Valorant and Counter-Strike, aiming and headshots", "genre", "FPS"),
    ("Levels up characters in long fantasy role-playing adventures", "genre", "RPG"),
    ("League of Legends and Dota player who talks lane strategy", "genre", "MOBA"),
    ("Drops into Fortnite and Warzone matches to be the last one standing", "genre", "battle royale"),
    ("Tries to finish games as fast as possible and chases world records", "genre", "speedrun"),
    ("Plays The Sims and farming life sims", "genre", "simulation"),
    ("Builds huge worlds in Minecraft with open-ended creativity", "genre", "sandbox"),
    ("Real-time and turn-based tactics, Civilization and Age of Empires", "genre", "strategy"),
    ("Street Fighter and Tekken combos, frame data and tournaments", "genre", "fighting"),
    ("FIFA, NBA 2K and Rocket League matches", "genre", "sports"),
    # Style queries
    ("Loud, hyped and full of energy on camera", "style", "high-energy"),
    ("Teaches viewers and explains how things work", "style", "educational"),
    ("Funny personality who makes the audience laugh", "style", "comedic"),
    ("Breaks down stats and data to understand the game deeply", "style", "analytical"),
    ("Focuses on the plot, lore and narrative of games", "style", "story-driven"),
    ("Sets themselves difficult self-imposed runs and dares", "style", "challenge-based"),
    ("Builds a close community and talks with chat constantly", "style", "community-focused"),
    ("Wants to win, climbs leaderboards and plays to be the best", "style", "competitive"),
    ("Relaxed, wholesome and calming vibe", "style", "cozy"),
    ("Talks about PC hardware, settings and setups", "style", "tech-focused"),
]


def build_eval_set(creators: list[dict[str, str]] | None = None) -> list[EvaluationItem]:
    creators = creators or SAMPLE_CREATOR_BIOS
    items: list[EvaluationItem] = []
    for query, field, value in _QUERIES:
        relevant = {c["id"] for c in creators if c[field] == value}
        items.append({"query_bio": query, "relevant_ids": relevant})
    return items


EVAL_SET = build_eval_set()
