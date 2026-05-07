from __future__ import annotations

from dataclasses import dataclass, field

from s_memrl.credit import CriticParseResult

from .schema import MemoryItem, RetrievalRecord
from .store import SQLiteMemoryStore


@dataclass(frozen=True)
class MemoryUpdateResult:
    updated: list[MemoryItem] = field(default_factory=list)
    promoted: list[MemoryItem] = field(default_factory=list)
    demoted: list[MemoryItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def apply_credit_updates(
    *,
    store: SQLiteMemoryStore,
    retrieval_records: list[RetrievalRecord],
    critic_result: CriticParseResult,
    private_rewards: dict[str, float] | None = None,
    lr_private: float = 0.3,
    lr_social: float = 0.3,
    promote_social_threshold: float = 0.75,
    promote_min_visits: int = 3,
    demote_social_threshold: float = -0.4,
) -> MemoryUpdateResult:
    """Apply per-agent private/social rewards to memories used in a rollout."""
    private_rewards = private_rewards or {}
    updated: list[MemoryItem] = []
    warnings: list[str] = list(critic_result.warnings)
    seen_pairs: set[tuple[str, str]] = set()

    for record in retrieval_records:
        social_credit = critic_result.agents.get(record.agent_id)
        if social_credit is None:
            r_social = 0.0
            warnings.append(f"Missing social credit for retrieval agent: {record.agent_id}")
        else:
            r_social = social_credit.r_social
        r_private = private_rewards.get(record.agent_id)

        for memory_id in record.selected_memory_ids:
            pair = (record.agent_id, memory_id)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            try:
                updated.append(
                    store.update_q(
                        memory_id,
                        r_private=r_private,
                        r_social=r_social,
                        lr_private=lr_private,
                        lr_social=lr_social,
                    )
                )
            except KeyError:
                warnings.append(f"Retrieved memory not found during update: {memory_id}")

    promoted = store.promote_shared(
        social_threshold=promote_social_threshold,
        min_visits=promote_min_visits,
    )
    demoted = store.demote_low_social(social_threshold=demote_social_threshold)
    return MemoryUpdateResult(
        updated=updated,
        promoted=promoted,
        demoted=demoted,
        warnings=warnings,
    )

