from typing import List, Dict, Any, Union
from vector_database import retrieve_documents
from cross_encoder import rerank_documents

# Ground-truth evaluation dataset derived from your indexed PDF (DSA Midterm Re-Exam: C++14 Code Pack)
test_dataset = [
    {
        "question": "How to solve contains duplicate in C++?",
        "relevant_chunk_ids": ["chunk_0", "chunk_1"]
    },
    {
        "question": "How to check if two strings are valid anagrams?",
        "relevant_chunk_ids": ["chunk_2"]
    },
    {
        "question": "How to find the kth largest element in an unsorted array?",
        "relevant_chunk_ids": ["chunk_2", "chunk_3"]
    },
    {
        "question": "How to sort characters by decreasing frequency?",
        "relevant_chunk_ids": ["chunk_3", "chunk_4"]
    },
    {
        "question": "How to implement binary search in a sorted array?",
        "relevant_chunk_ids": ["chunk_10", "chunk_11"]
    }
]


def calculate_hit_rate(retrieved_ids: List[str], relevant_ids: Union[List[str], set]) -> float:
    """Returns 1.0 if any relevant chunk ID appears in retrieved_ids, else 0.0."""
    relevant_set = set(relevant_ids)
    return 1.0 if any(chunk_id in relevant_set for chunk_id in retrieved_ids) else 0.0


def calculate_mrr(retrieved_ids: List[str], relevant_ids: Union[List[str], set]) -> float:
    """Returns Reciprocal Rank (1/rank) for the first relevant chunk found, else 0.0."""
    relevant_set = set(relevant_ids)
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(dataset: List[Dict[str, Any]], k: int = 5, use_reranker: bool = False):
    """
    Evaluates retrieval performance across questions using Hit Rate@K and MRR@K.

    Args:
        dataset: List of dicts, each with 'question' and 'relevant_chunk_ids'.
        k: Number of top documents to evaluate.
        use_reranker: Whether to evaluate reranked results (True) or raw retrieval (False).
    """
    if not dataset:
        print("Test dataset is empty.")
        return {"hit_rate": 0.0, "mrr": 0.0}

    total_questions = len(dataset)
    total_hit_rate = 0.0
    total_reciprocal_rank = 0.0

    mode = "RERANKED (CrossEncoder)" if use_reranker else "STANDARD RETRIEVAL"
    print(f"\n{'=' * 20} EVALUATION: {mode} (Top-{k}) {'=' * 20}\n")

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        raw_relevant = item.get("relevant_chunk_ids", item.get("relevant_id", []))
        relevant_ids = set([raw_relevant] if isinstance(raw_relevant, str) else raw_relevant)

        # Retrieve documents
        if use_reranker:
            results = rerank_documents(question, top_k=k, fetch_k=max(k, 10))
        else:
            results = retrieve_documents(question, top_k=k)

        retrieved_ids = [doc["id"] for doc in results]

        # Calculate metrics for current question
        hit = calculate_hit_rate(retrieved_ids, relevant_ids)
        rr = calculate_mrr(retrieved_ids, relevant_ids)

        total_hit_rate += hit
        total_reciprocal_rank += rr

        first_rank_display = f"Rank {int(round(1.0 / rr))}" if rr > 0 else "Not in top-k"

        print(f"[{idx}/{total_questions}] Question: {question}")
        print(f"  Target chunk IDs   : {sorted(list(relevant_ids))}")
        print(f"  Retrieved chunk IDs: {retrieved_ids}")
        print(f"  Hit@{k}             : {int(hit)}")
        print(f"  Reciprocal Rank    : {rr:.4f} ({first_rank_display})\n")

    # Overall metrics
    avg_hit_rate = total_hit_rate / total_questions
    avg_mrr = total_reciprocal_rank / total_questions

    print(f"{'=' * 25} OVERALL RESULTS {'=' * 25}")
    print(f"Total questions evaluated : {total_questions}")
    print(f"Hit Rate@{k}               : {avg_hit_rate:.4f} ({avg_hit_rate * 100:.2f}%)")
    print(f"Mean Reciprocal Rank (MRR): {avg_mrr:.4f}")
    print(f"{'=' * 67}\n")

    return {
        "hit_rate": avg_hit_rate,
        "mrr": avg_mrr
    }


if __name__ == "__main__":
    print("\n" + "=" * 68)
    print("      EVALUATING RETRIEVAL: STANDARD VECTOR VS CROSS-ENCODER")
    print("=" * 68)

    print("\n--- Phase 1: Standard Cosine Vector Retrieval (Top-5) ---")
    standard_res = evaluate_retrieval(test_dataset, k=5, use_reranker=False)

    print("\n--- Phase 2: Cross-Encoder Reranked Retrieval (Top-5) ---")
    reranked_res = evaluate_retrieval(test_dataset, k=5, use_reranker=True)

    print("\n" + "=" * 25 + " COMPARISON SUMMARY " + "=" * 25)
    print(f"Hit Rate@5: Standard = {standard_res['hit_rate'] * 100:.1f}% | Reranked = {reranked_res['hit_rate'] * 100:.1f}%")
    print(f"MRR@5     : Standard = {standard_res['mrr']:.4f}  | Reranked = {reranked_res['mrr']:.4f}")
    print("=" * 68 + "\n")
