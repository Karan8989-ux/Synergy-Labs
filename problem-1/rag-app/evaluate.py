from __future__ import annotations

import json
import math
import re
import statistics
import time
from pathlib import Path

from anthropic import Anthropic

from app.config import get_settings
from app.generation import GenerationService
from app.ingestion import IngestionService
from app.retrieval import RetrievalService


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def exact_match(prediction: str, expected: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(expected) else 0.0


def f1_token_overlap(prediction: str, expected: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    exp_tokens = normalize_text(expected).split()

    if not pred_tokens and not exp_tokens:
        return 1.0
    if not pred_tokens or not exp_tokens:
        return 0.0

    common = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1

    overlap = 0
    for t in exp_tokens:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(exp_tokens)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(relevant: set[str], retrieved: list[str]) -> float:
    if not relevant:
        return 0.0
    return len(relevant.intersection(retrieved)) / len(relevant)


def reciprocal_rank(relevant: set[str], retrieved: list[str]) -> float:
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    def dcg(ids: list[str]) -> float:
        score = 0.0
        for i, chunk_id in enumerate(ids[:k], start=1):
            rel = 1.0 if chunk_id in relevant else 0.0
            score += rel / math.log2(i + 1)
        return score

    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0

    ideal_list = ["__rel__"] * ideal_hits
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, len(ideal_list) + 1))
    return dcg(retrieved) / idcg if idcg > 0 else 0.0


def context_precision(relevant: set[str], retrieved: list[str]) -> float:
    if not retrieved:
        return 0.0
    return len(relevant.intersection(retrieved)) / len(retrieved)


def llm_judge(
    client: Anthropic | None,
    model: str,
    question: str,
    answer: str,
    expected_answer: str,
    context_text: str,
) -> dict | None:
    if client is None:
        return None

    prompt = (
        "You are an evaluator for RAG answers. Score the answer on two criteria from 1-5:\n"
        "1) faithfulness: Is the answer supported by the provided context?\n"
        "2) relevance: Does the answer address the question and expected answer?\n"
        "Return strict JSON only with keys: faithfulness, relevance, rationale.\n\n"
        f"Question: {question}\n"
        f"Expected answer: {expected_answer}\n"
        f"Model answer: {answer}\n"
        f"Retrieved context:\n{context_text}\n"
    )

    response = client.messages.create(
        model=model,
        max_tokens=300,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    content = "\n".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ).strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {
            "faithfulness": None,
            "relevance": None,
            "rationale": f"Judge output was non-JSON: {content}",
        }


def fallback_answer_from_chunks(question: str, retrieved: list) -> tuple[str, list[str], dict]:
    if not retrieved:
        return "I don't have enough information to answer this", [], {"input_tokens": 0, "output_tokens": 0}

    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))

    best_score = -1
    best_sentence = ""
    best_chunk_id = retrieved[0].chunk_id

    for chunk in retrieved:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text.strip()) if s.strip()]
        if not sentences:
            continue
        for sentence in sentences:
            s_tokens = set(re.findall(r"[a-z0-9]+", sentence.lower()))
            overlap = len(q_tokens.intersection(s_tokens))
            score = overlap + chunk.similarity
            if score > best_score:
                best_score = score
                best_sentence = sentence
                best_chunk_id = chunk.chunk_id

    if not best_sentence:
        return "I don't have enough information to answer this", [], {"input_tokens": 0, "output_tokens": 0}

    answer = f"{best_sentence} [Source: {best_chunk_id}]"
    return answer, [best_chunk_id], {"input_tokens": 0, "output_tokens": 0}


def estimate_pinecone_cost(vectors: int, avg_dims: int = 384, query_volume: int = 100_000) -> dict:
    # Pricing assumptions from Pinecone pricing page (fetched on 2026-06-30):
    # storage: $0.33 / GB-month, write: $4.0 / million units, read: $16.0 / million units, $50 monthly minimum.
    bytes_per_vector = avg_dims * 4
    metadata_multiplier = 1.3
    total_bytes = vectors * bytes_per_vector * metadata_multiplier
    gb = total_bytes / (1024 ** 3)

    storage_cost = gb * 0.33
    write_cost = (vectors / 1_000_000) * 4.0
    read_cost = (query_volume / 1_000_000) * 16.0
    variable_total = storage_cost + write_cost + read_cost
    billed_total = max(50.0, variable_total)

    return {
        "vectors": vectors,
        "assumed_query_volume_per_month": query_volume,
        "estimated_storage_gb": round(gb, 4),
        "storage_cost_usd": round(storage_cost, 2),
        "write_cost_usd": round(write_cost, 2),
        "read_cost_usd": round(read_cost, 2),
        "monthly_total_usd": round(billed_total, 2),
        "pricing_assumptions": {
            "storage_per_gb_month": 0.33,
            "write_per_million": 4.0,
            "read_per_million": 16.0,
            "monthly_minimum": 50.0,
        },
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = int(math.ceil((p / 100.0) * len(sorted_vals))) - 1
    idx = max(0, min(idx, len(sorted_vals) - 1))
    return sorted_vals[idx]


def print_console_summary(results: dict) -> None:
    print("\n=== Retrieval Metrics ===")
    print(f"Recall@k:        {results['retrieval_metrics']['recall_at_k']:.4f}")
    print(f"MRR:             {results['retrieval_metrics']['mrr']:.4f}")
    print(f"nDCG@k:          {results['retrieval_metrics']['ndcg_at_k']:.4f}")
    print(f"ContextPrecision:{results['retrieval_metrics']['context_precision']:.4f}")

    print("\n=== Answer Metrics ===")
    print(f"Exact Match:     {results['answer_metrics']['exact_match']:.4f}")
    print(f"F1 Overlap:      {results['answer_metrics']['f1']:.4f}")
    print(f"Judge Faithful:  {results['answer_metrics']['avg_faithfulness']}")
    print(f"Judge Relevance: {results['answer_metrics']['avg_relevance']}")

    print("\n=== Latency ===")
    print(f"p50 retrieval ms: {results['latency_ms']['p50_retrieval_ms']:.2f}")
    print(f"p95 retrieval ms: {results['latency_ms']['p95_retrieval_ms']:.2f}")

    print("\n=== Monthly Cost Estimate ===")
    print("Vectors | ChromaDB | Pinecone (USD/mo)")
    for row in results["cost_estimates"]:
        print(f"{row['vectors']:>7} |   $0.00   | ${row['monthly_total_usd']:.2f}")


def main() -> None:
    settings = get_settings()
    ingestion = IngestionService(settings)

    try:
        ingestion.client.delete_collection(settings.chroma_collection_name)
    except Exception:
        pass
    ingestion.collection = ingestion.client.get_or_create_collection(
        name=settings.chroma_collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    retrieval = RetrievalService(ingestion, settings)
    generation = GenerationService(settings)

    corpus_dir = Path("sample_corpus")
    files = sorted(
        [p for p in corpus_dir.iterdir() if p.suffix.lower() in {".md", ".html", ".htm", ".pdf", ".markdown"}]
    )
    ingestion_result = ingestion.ingest_files(files)

    test_data = json.loads(Path("test_questions.json").read_text(encoding="utf-8"))
    k = settings.default_top_k

    retrieval_scores = {"recall": [], "mrr": [], "ndcg": [], "context_precision": []}
    em_scores: list[float] = []
    f1_scores: list[float] = []
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    retrieval_latencies: list[float] = []

    judge_client = Anthropic(api_key=settings.anthropic_api_key) if settings.anthropic_api_key else None

    per_question_results = []

    for item in test_data:
        question = item["question"]
        expected_answer = item["expected_answer"]
        relevant_ids = set(item["relevant_chunk_ids"])

        start = time.perf_counter()
        retrieved = retrieval.retrieve(question=question, k=k)
        retrieval_ms = (time.perf_counter() - start) * 1000.0
        retrieval_latencies.append(retrieval_ms)

        retrieved_ids = [r.chunk_id for r in retrieved]
        retrieval_scores["recall"].append(recall_at_k(relevant_ids, retrieved_ids))
        retrieval_scores["mrr"].append(reciprocal_rank(relevant_ids, retrieved_ids))
        retrieval_scores["ndcg"].append(ndcg_at_k(relevant_ids, retrieved_ids, k=k))
        retrieval_scores["context_precision"].append(context_precision(relevant_ids, retrieved_ids))

        if generation.client is None:
            answer, citations, token_usage = fallback_answer_from_chunks(question, retrieved)
        else:
            generation_result = generation.generate_answer(question, retrieved)
            answer, citations, token_usage = (
                generation_result.answer,
                generation_result.citations,
                generation_result.token_usage,
            )

        em = exact_match(answer, expected_answer)
        f1 = f1_token_overlap(answer, expected_answer)
        em_scores.append(em)
        f1_scores.append(f1)

        joined_context = "\n\n".join(f"[{r.chunk_id}] {r.text}" for r in retrieved)
        judge = llm_judge(
            client=judge_client,
            model=settings.anthropic_model,
            question=question,
            answer=answer,
            expected_answer=expected_answer,
            context_text=joined_context,
        )

        if judge and isinstance(judge.get("faithfulness"), (int, float)):
            faithfulness_scores.append(float(judge["faithfulness"]))
        if judge and isinstance(judge.get("relevance"), (int, float)):
            relevance_scores.append(float(judge["relevance"]))

        per_question_results.append(
            {
                "question": question,
                "expected_answer": expected_answer,
                "predicted_answer": answer,
                "relevant_chunk_ids": list(relevant_ids),
                "retrieved_chunk_ids": retrieved_ids,
                "retrieval_latency_ms": retrieval_ms,
                "recall_at_k": retrieval_scores["recall"][-1],
                "reciprocal_rank": retrieval_scores["mrr"][-1],
                "ndcg_at_k": retrieval_scores["ndcg"][-1],
                "context_precision": retrieval_scores["context_precision"][-1],
                "exact_match": em,
                "f1": f1,
                "judge": judge,
                "citations": citations,
                "token_usage": token_usage,
            }
        )

    cost_rows = [
        {"vector_store": "ChromaDB", "vectors": 100_000, "monthly_total_usd": 0.0},
        {"vector_store": "ChromaDB", "vectors": 1_000_000, "monthly_total_usd": 0.0},
        {"vector_store": "ChromaDB", "vectors": 10_000_000, "monthly_total_usd": 0.0},
    ]
    pinecone_rows = [
        estimate_pinecone_cost(100_000),
        estimate_pinecone_cost(1_000_000),
        estimate_pinecone_cost(10_000_000),
    ]

    combined_cost_rows = []
    for chroma_row, pine_row in zip(cost_rows, pinecone_rows):
        combined_cost_rows.append(
            {
                "vectors": chroma_row["vectors"],
                "chromadb_monthly_usd": chroma_row["monthly_total_usd"],
                "monthly_total_usd": pine_row["monthly_total_usd"],
                "pinecone_breakdown": pine_row,
            }
        )

    results = {
        "claude_generation_enabled": generation.client is not None,
        "claude_judge_enabled": judge_client is not None,
        "ingestion_result": ingestion_result,
        "retrieval_metrics": {
            "k": k,
            "recall_at_k": statistics.mean(retrieval_scores["recall"]) if retrieval_scores["recall"] else 0.0,
            "mrr": statistics.mean(retrieval_scores["mrr"]) if retrieval_scores["mrr"] else 0.0,
            "ndcg_at_k": statistics.mean(retrieval_scores["ndcg"]) if retrieval_scores["ndcg"] else 0.0,
            "context_precision": statistics.mean(retrieval_scores["context_precision"])
            if retrieval_scores["context_precision"]
            else 0.0,
        },
        "answer_metrics": {
            "exact_match": statistics.mean(em_scores) if em_scores else 0.0,
            "f1": statistics.mean(f1_scores) if f1_scores else 0.0,
            "avg_faithfulness": statistics.mean(faithfulness_scores) if faithfulness_scores else None,
            "avg_relevance": statistics.mean(relevance_scores) if relevance_scores else None,
        },
        "latency_ms": {
            "p50_retrieval_ms": percentile(retrieval_latencies, 50),
            "p95_retrieval_ms": percentile(retrieval_latencies, 95),
            "sample_count": len(retrieval_latencies),
        },
        "cost_estimates": combined_cost_rows,
        "tradeoffs": [
            "ChromaDB embedded setup has no managed hosting fee, making it cost-efficient at low scale.",
            "ChromaDB does not provide managed backups or multi-region failover out of the box.",
            "Single-node embedded deployment is simple but does not horizontally scale like managed vector databases.",
        ],
        "per_question_results": per_question_results,
    }

    Path("evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_console_summary(results)
    print("\nSaved detailed results to evaluation_results.json")


if __name__ == "__main__":
    main()
