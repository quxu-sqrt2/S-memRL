from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from random import Random
import math
import re

from .schema import MemoryItem, ScoredMemory

SimilarityFn = Callable[[str, MemoryItem], float]


def select_memories(
    query: str,
    role: str,
    candidates: list[MemoryItem],
    *,
    top_k: int,
    alpha: float,
    social_lambda: float,
    q_floor: float | None = None,
    epsilon: float = 0.0,
    similarity_fn: SimilarityFn | None = None,
    rng: Random | None = None,
) -> list[ScoredMemory]:
    """Rank visible memories with the S-MemRL social weighted alignment score."""
    if top_k <= 0:
        return []
    _validate_probability("alpha", alpha)
    _validate_probability("social_lambda", social_lambda)
    _validate_probability("epsilon", epsilon)

    scorer = similarity_fn or _default_similarity
    visible = [item for item in candidates if item.is_visible_to(role)]
    scored = [
        _score_memory(
            query=query,
            item=item,
            alpha=alpha,
            social_lambda=social_lambda,
            q_floor=q_floor,
            similarity_fn=scorer,
        )
        for item in visible
    ]
    scored.sort(key=lambda scored_item: scored_item.score, reverse=True)

    if not scored:
        return []
    if epsilon > 0:
        random_source = rng or Random()
        if random_source.random() < epsilon:
            shuffled = list(scored)
            random_source.shuffle(shuffled)
            return shuffled[:top_k]

    return scored[:top_k]


def token_cosine_similarity(left: str, right: str) -> float:
    left_counts = Counter(_tokenize(left))
    right_counts = Counter(_tokenize(right))
    if not left_counts or not right_counts:
        return 0.0

    intersection = set(left_counts) & set(right_counts)
    dot = sum(left_counts[token] * right_counts[token] for token in intersection)
    left_norm = math.sqrt(sum(value * value for value in left_counts.values()))
    right_norm = math.sqrt(sum(value * value for value in right_counts.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _score_memory(
    *,
    query: str,
    item: MemoryItem,
    alpha: float,
    social_lambda: float,
    q_floor: float | None,
    similarity_fn: SimilarityFn,
) -> ScoredMemory:
    similarity = _clip_similarity(float(similarity_fn(query, item)))
    q_private = item.q_private
    q_social = item.q_social
    if q_floor is not None:
        q_private = max(float(q_floor), q_private)
        q_social = max(float(q_floor), q_social)
    utility = (1.0 - social_lambda) * q_private + social_lambda * q_social
    score = (1.0 - alpha) * similarity + alpha * utility
    return ScoredMemory(item=item, similarity=similarity, utility=utility, score=score)


def _default_similarity(query: str, item: MemoryItem) -> float:
    return token_cosine_similarity(query, f"{item.intent}\n{item.experience}")


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def _clip_similarity(value: float) -> float:
    if value < 0:
        return 0.0
    if value > 1:
        return 1.0
    return value


def _validate_probability(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")

