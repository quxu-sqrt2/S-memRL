from __future__ import annotations

from .schema import ScoredMemory


def format_memory_block(
    memories: list[ScoredMemory],
    *,
    experience_char_limit: int = 800,
) -> str:
    if not memories:
        return "Relevant prior collaboration memories:\n\nNone."

    parts = ["Relevant prior collaboration memories:"]
    for scored in memories:
        item = scored.item
        experience = item.experience.strip()
        if len(experience) > experience_char_limit:
            experience = experience[: max(0, experience_char_limit - 3)].rstrip() + "..."
        parts.append(
            "\n".join(
                [
                    f"[Memory {item.memory_id}]",
                    f"Scope: {item.tier}",
                    f"Role: {item.role}",
                    f"Private utility: {item.q_private:.3f}",
                    f"Social utility: {item.q_social:.3f}",
                    f"Retrieval score: {scored.score:.3f}",
                    "Experience:",
                    experience,
                ]
            )
        )
    return "\n\n".join(parts)

