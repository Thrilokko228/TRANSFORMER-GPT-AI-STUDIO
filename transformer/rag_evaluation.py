"""Small, transparent retrieval evaluation metrics for the RAG teaching lab."""
from transformer.engine import retrieve_rag_context


def evaluate_retrieval(documents: str, query: str, relevant_sources: list[int],
                       chunk_size: int = 40, top_k: int = 5) -> dict:
    if not isinstance(relevant_sources, list) or not relevant_sources:
        raise ValueError("Provide at least one relevant source number.")
    if any(not isinstance(item, int) or isinstance(item, bool) or item < 1 for item in relevant_sources):
        raise ValueError("Relevant source numbers must be positive integers.")
    expected = sorted(set(relevant_sources))
    if not 1 <= top_k <= 5:
        raise ValueError("top_k must be between 1 and 5.")
    retrieval = retrieve_rag_context(documents, query, chunk_size, top_k)
    ranked_sources = [int(item["source"]) for item in retrieval["results"]]
    relevant_set = set(expected)
    relevant_ranks = [rank for rank, source in enumerate(ranked_sources, start=1) if source in relevant_set]
    retrieved_relevant = set(ranked_sources) & relevant_set
    precision = len(relevant_ranks) / top_k
    recall = len(retrieved_relevant) / len(relevant_set)
    reciprocal_rank = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
    return {
        "query": query,
        "expected_relevant_sources": expected,
        "ranked_source_ids": ranked_sources,
        "retrieved": retrieval["results"],
        "metrics": {
            "precision_at_k": round(precision, 6),
            "recall_at_k": round(recall, 6),
            "mean_reciprocal_rank": round(reciprocal_rank, 6),
            "hit_rate_at_k": 1 if relevant_ranks else 0,
        },
        "k": top_k,
        "note": "Single-query source-level evaluation against labels you provide. Metrics are only as reliable as those relevance labels; use a diverse test set for meaningful evaluation.",
    }
