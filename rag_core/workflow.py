"""Orchestrate logged runs while sharing the same candidates across comparisons."""

import json
from argparse import Namespace
from pathlib import Path
from time import perf_counter
import traceback

from rag_core.ragas_lab_common import LAB_DIR, PDF_DIR, check_models, write_json

from .generation import generate
from .indexing import index_pdfs, ollama_client, read_index
from .retrieval import rerank, retrieve


def context_passages(ranking, depth):
    selected = []
    remaining = 9500
    for number, row in enumerate(ranking[:depth], start=1):
        cost = len(row["text"]) + len(row["file"]) + 40
        if cost > remaining:
            break
        selected.append({**row, "number": number})
        remaining -= cost
    return selected


def ask(args, run_dir):
    db = args.db.resolve()
    manifest = read_index(db)
    if not manifest:
        raise RuntimeError("Build the PDF index first.")
    chunking = args.chunking or manifest.get("chunking", "recursive")
    if (manifest["chunk_size"], manifest["overlap"], manifest.get("chunking", "recursive")) != (
        args.chunk_size, args.overlap, chunking
    ):
        print(f"Reindexing PDFs with {chunking} chunking, size {args.chunk_size}, overlap {args.overlap}.")
        settings = Namespace(**vars(args))
        old_dir = Path(manifest.get("pdf_dir", LAB_DIR)).resolve()
        settings.pdf_dir = PDF_DIR if old_dir == LAB_DIR else old_dir
        settings.chunking = chunking
        settings.embedding_model = manifest["embedding_model"]
        index_pdfs(settings, run_dir)
        manifest = json.loads((run_dir / "index.json").read_text(encoding="utf-8"))
    write_json(run_dir / "index.json", manifest)
    model = manifest["embedding_model"]
    digests = check_models(model, args.model)
    if digests[model] != manifest["model_digest"]:
        raise RuntimeError("The embedding model changed. Reindex the PDFs before searching.")
    write_json(run_dir / "models.json", digests)
    ollama = ollama_client(args.timeout)
    count = args.k if args.reranking == "off" else max(args.k, args.candidates)
    if args.reranking != "off" and count > 16:
        raise ValueError("Use up to 16 candidates for local reranking.")
    start = perf_counter()
    candidates = retrieve(ollama, db, manifest, args.question, args.retrieval, count, args.book)
    retrieval_seconds = perf_counter() - start
    write_json(run_dir / "candidates.json", {"question": args.question, "passages": candidates})
    variants = ("off", "on") if args.reranking == "compare" else (args.reranking,)
    results = {}
    for mode in variants:
        # Preserve the established CLI artifact paths for single answers.
        folder = run_dir / f"reranking_{mode}" if len(variants) > 1 else run_dir
        folder.mkdir(exist_ok=True)
        result = {"reranking_seconds": 0.0}
        try:
            start = perf_counter()
            ranking = rerank(ollama, args.model, args.question, candidates, folder) if mode == "on" else candidates
            result["reranking_seconds"] = perf_counter() - start if mode == "on" else 0.0
            result["ranking"] = [row["id"] for row in ranking]
            passages = context_passages(ranking, args.k)
            write_json(folder / "retrieval.json", {"question": args.question, "passages": passages})
            result["passages"] = passages
            start = perf_counter()
            result.update(generate(ollama, args.model, args.question, passages, folder))
            result["generation_seconds"] = perf_counter() - start
            print(f"Reranking {mode}: {result['answer']}")
            for citation in result["citations"]:
                print(f"[{citation['number']}] {citation['file']} · PDF page {citation['page']}")
        except Exception as error:
            traceback.print_exc()
            result["error"] = str(error)
        results[mode] = result
    write_json(run_dir / "comparison.json", {
        "question": args.question, "method": args.retrieval, "collection": manifest["collection"],
        "chunking": manifest.get("chunking", "recursive"),
        "chunk_size": manifest["chunk_size"], "overlap": manifest["overlap"],
        "candidate_count": len(candidates), "retrieval_seconds": retrieval_seconds, "results": results,
    })
    return int(any("error" in result for result in results.values()))
