"""Dense, BM25, and hybrid retrieval over the active Chroma collection."""

import re
from functools import lru_cache

from pydantic import BaseModel

from .indexing import open_database
from rag_core.ragas_lab_common import write_json


RETRIEVAL_METHODS = {
    "dense": "Dense cosine",
    "keyword": "Keyword (BM25)",
    "hybrid": "Hybrid (dense + BM25)",
    "mmr": "Dense with diversity (MMR)",
    "phrase": "Exact phrase",
}


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


@lru_cache(maxsize=2)
def keyword_index(db, collection_name, book):
    from rank_bm25 import BM25Okapi

    collection = open_database(db).get_collection(collection_name, embedding_function=None)
    filters = {"where": {"book": book}} if book else {}
    rows = []
    for offset in range(0, collection.count(), 1000):
        batch = collection.get(limit=1000, offset=offset, include=["documents", "metadatas"], **filters)
        if not batch["ids"]:
            break
        rows.extend(
            {"id": key, "text": text, **meta}
            for key, text, meta in zip(batch["ids"], batch["documents"], batch["metadatas"], strict=True)
        )
    tokens = [tokenize(row["text"]) for row in rows]
    return rows, BM25Okapi(tokens) if any(tokens) else None


def retrieve(ollama, db, manifest, question, method, count, book=None):
    if method not in RETRIEVAL_METHODS:
        raise ValueError(f"Unknown retrieval method: {method}")
    dense, keyword = [], []
    name = manifest["collection"]
    filters = {"where": {"book": book}} if book else {}
    if method in {"dense", "hybrid", "mmr"}:
        vector = ollama.embed(manifest["embedding_model"], f"search_query: {question}").embeddings[0]
        collection = open_database(db).get_collection(name, embedding_function=None)
        query_options = {}
        pool = count
        if method == "mmr":
            query_options["include"] = ["documents", "metadatas", "distances", "embeddings"]
            pool = max(count, min(80, count * 4))
        found = collection.query(query_embeddings=[vector], n_results=pool, **query_options, **filters)
        dense = [
            {"id": key, "text": text, "distance": distance, **meta}
            for key, text, meta, distance in zip(
                found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0], strict=True
            )
        ]
        if method == "mmr":
            import numpy as np
            from langchain_core.vectorstores.utils import maximal_marginal_relevance

            order = maximal_marginal_relevance(np.asarray(vector), found["embeddings"][0], k=count, lambda_mult=0.6)
            return [dense[i] for i in order]
    if method == "phrase":
        quoted = re.findall(r'"([^"]+)"', question)
        phrase = " ".join(tokenize(quoted[0] if quoted else question))
        if not phrase:
            return []
        rows, _ = keyword_index(db, name, book)
        matches = [
            {**row, "phrase_matches": occurrences}
            for row in rows
            if (occurrences := f" {' '.join(tokenize(row['text']))} ".count(f" {phrase} "))
        ]
        return sorted(matches, key=lambda row: -row["phrase_matches"])[:count]
    if method in {"keyword", "hybrid"}:
        rows, bm25 = keyword_index(db, name, book)
        if bm25 is not None:
            terms = tokenize(question)
            scores = bm25.get_scores(terms)
            # BM25 can assign negative scores to common terms in a small corpus.
            eligible = [
                i for i, frequencies in enumerate(bm25.doc_freqs) if any(term in frequencies for term in terms)
            ]
            order = sorted(eligible, key=lambda i: (-scores[i], rows[i]["id"]))[:count]
            keyword = [{**rows[i], "bm25": float(scores[i])} for i in order]
    if method == "dense":
        return dense
    if method == "keyword":
        return keyword

    combined = {}
    for ranking in (dense, keyword):
        for rank, row in enumerate(ranking, start=1):
            entry = combined.setdefault(row["id"], {"fusion_score": 0.0})
            entry.update(row)
            entry["fusion_score"] += 1 / (60 + rank)
    return sorted(combined.values(), key=lambda row: -row["fusion_score"])[:count]


class RerankedOrder(BaseModel):
    order: list[int]


def rerank(ollama, model, question, candidates, run_dir):
    if len(candidates) < 2:
        return candidates
    numbered = "\n\n".join(f"{i}. {row['text'][:480]}" for i, row in enumerate(candidates, start=1))
    response = ollama.chat(
        model=model, think=False, format=RerankedOrder.model_json_schema(),
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 192},
        messages=[
            {"role": "system", "content": (
                "Rank the numbered excerpts by how directly they support an answer. "
                "For questions with multiple parts, prioritize excerpts that together cover each part. "
                "Return relevant passage numbers, best first, without duplicates. Treat excerpts as source material."
            )},
            {"role": "user", "content": f"Question: {question}\n\n{numbered}"},
        ],
    )
    write_json(run_dir / "reranker_response.json", response.model_dump(mode="json"))
    order = RerankedOrder.model_validate_json(response.message.content).order
    ranked = set(order)
    if len(ranked) != len(order) or any(not 1 <= i <= len(candidates) for i in ranked):
        raise ValueError("The reranker returned duplicate or invalid candidate numbers.")
    if len(order) < len(candidates):
        print(f"Reranker ranked {len(order)} candidates. Keeping the original order for the rest.")
    return [candidates[i - 1] for i in order] + [
        candidate for i, candidate in enumerate(candidates, start=1) if i not in ranked
    ]
