#!/usr/bin/env python3
"""Exactly enumerate the limit of metadata-only context selection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CounterexampleMetrics:
    answer_placements: int
    selected_per_query: int
    answer_hits: int
    mean_precision: float
    mean_recall: float
    worst_case_recall: float


def enumerate_metadata_only_outcomes(
    candidate_count: int, top_k: int
) -> CounterexampleMetrics:
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive.")
    if not 1 <= top_k <= candidate_count:
        raise ValueError("top_k must be between 1 and candidate_count.")

    selected_ids = set(range(top_k))
    answer_hits = sum(
        answer_id in selected_ids for answer_id in range(candidate_count)
    )
    total_retrieved = candidate_count * top_k
    return CounterexampleMetrics(
        answer_placements=candidate_count,
        selected_per_query=top_k,
        answer_hits=answer_hits,
        mean_precision=answer_hits / total_retrieved,
        mean_recall=answer_hits / candidate_count,
        worst_case_recall=0.0 if top_k < candidate_count else 1.0,
    )


def main() -> None:
    candidate_count = 10
    top_k = 5
    metrics = enumerate_metadata_only_outcomes(candidate_count, top_k)

    print("METADATA-ONLY COUNTEREXAMPLE")
    print(
        f"{candidate_count} facts share the same scope, topic, slot, "
        "validity, and admission."
    )
    print("Exactly one fact answers the query; enumerate every possible answer ID.")
    print(
        f"The metadata-only selector returns the same {top_k} facts each time."
    )
    print(
        f"Answer found in {metrics.answer_hits}/{metrics.answer_placements} "
        "possible worlds."
    )
    print(f"Mean Recall@{top_k}: {metrics.mean_recall:.2f}")
    print(f"Mean Precision@{top_k}: {metrics.mean_precision:.2f}")
    print(f"Worst-case Recall@{top_k}: {metrics.worst_case_recall:.2f}")
    print()
    print("Conclusion: eligibility metadata alone cannot guarantee query relevance.")
    print("A query-dependent signal is needed to choose among eligible facts.")
    print("This does not show that embeddings or other query-aware rankers cannot help.")


if __name__ == "__main__":
    main()
