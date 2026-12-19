"""Persistent Chroma collections for each corpus and chunk configuration."""

import json
from hashlib import sha256
from pathlib import Path

from rag_core.ragas_lab_common import OLLAMA_URL, check_models, file_digest, load_pages, write_json
from .chunking import split_pages

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 120


def open_database(path):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def ollama_client(timeout):
    from ollama import Client

    return Client(host=OLLAMA_URL, timeout=timeout, trust_env=False)


def index_pdfs(args, run_dir, progress=None):
    files = sorted(args.pdf_dir.resolve().glob("*.pdf"))
    if not files:
        raise ValueError(f"No PDFs in {args.pdf_dir}")
    model_digest = check_models(args.embedding_model)[args.embedding_model]
    sources = [
        {"id": f"book-{number:02d}", "file": path.name, "sha256": file_digest(path)}
        for number, path in enumerate(files, start=1)
    ]
    settings = {"sources": sources, "embedding_model": args.embedding_model,
                "model_digest": model_digest, "chunk_size": args.chunk_size, "overlap": args.overlap, "format": 1}
    chunking = getattr(args, "chunking", "recursive")
    # Existing recursive collections already use this exact algorithm.
    if chunking != "recursive":
        settings["chunking"] = chunking
    name = "pdf-" + sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:24]
    db_path = args.db.resolve()
    database = open_database(db_path)
    collection = database.get_or_create_collection(
        name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
    )
    ollama = ollama_client(args.timeout)
    counts = {}
    for path, source in zip(files, sources, strict=True):
        pages = load_pages(path)
        chunks = split_pages(pages, chunking, args.chunk_size, args.overlap)
        counts[source["id"]] = len(chunks)
        for start in range(0, len(chunks), 32):
            batch = [
                (f"{source['id']}-{position}", chunk)
                for position, chunk in enumerate(chunks[start:start + 32], start=start)
            ]
            existing = set(collection.get(ids=[key for key, _ in batch], include=[])["ids"])
            pending = [(key, chunk) for key, chunk in batch if key not in existing]
            if pending:
                texts = [chunk.page_content for _, chunk in pending]
                vectors = ollama.embed(args.embedding_model, [f"search_document: {text}" for text in texts]).embeddings
                collection.upsert(
                    ids=[key for key, _ in pending], documents=texts, embeddings=vectors,
                    metadatas=[
                        {"book": source["id"], "file": path.name, "page": chunk.metadata["page"]}
                        for _, chunk in pending
                    ],
                )
            done = min(start + 32, len(chunks))
            if done % 256 == 0 or done == len(chunks):
                message = f"{source['id']} {done:,}/{len(chunks):,} passages · {path.name}"
                print(message, flush=True)
                if progress is not None:
                    progress(message)
    if collection.count() != sum(counts.values()):
        raise RuntimeError("Chroma passage count differs from the indexed PDF totals.")
    report = {**settings, "chunking": chunking, "pdf_dir": str(args.pdf_dir.resolve()), "collection": name,
              "passages_by_book": counts, "total": collection.count()}
    write_json(run_dir / "index.json", report)
    pending_manifest = db_path / f"{run_dir.name}.tmp"
    write_json(pending_manifest, report)
    pending_manifest.replace(db_path / "index.json")
    print(f"Ready: {report['total']:,} passages from {len(files)} PDFs in {db_path}.")
    return 0

def read_index(db_path):
    path = db_path / "index.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
