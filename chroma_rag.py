"""Index PDFs in Chroma and ask questions from the command line."""

from pathlib import Path

from rag_core.chunking import CHUNKING_METHODS
from rag_core.indexing import CHUNK_OVERLAP, CHUNK_SIZE, index_pdfs, open_database
from rag_core.retrieval import RETRIEVAL_METHODS
from rag_core.workflow import ask
from rag_core.ragas_lab_common import LAB_DIR, PDF_DIR, positive_int, run_logged, script_parser


def main():
    parser = script_parser(__doc__)
    parser.add_argument("--db", type=Path, default=LAB_DIR / "chroma_db")
    parser.add_argument("--chunk-size", type=positive_int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--chunking", choices=CHUNKING_METHODS)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Index every PDF in a directory.")
    index.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    query = commands.add_parser("ask", help="Search the index and answer with citations.")
    query.add_argument("question")
    query.add_argument("--k", type=positive_int, default=6)
    query.add_argument("--retrieval", choices=RETRIEVAL_METHODS, default="dense")
    query.add_argument("--reranking", choices=("off", "on", "compare"), default="off")
    query.add_argument("--candidates", type=positive_int, default=12)
    query.add_argument("--book", help="Restrict retrieval to a book ID, such as book-04.")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("--overlap must be between zero and --chunk-size (exclusive).")
    workflow = index_pdfs if args.command == "index" else ask
    if args.command == "index" and args.chunking is None:
        args.chunking = "recursive"
    return run_logged(f"chroma_{args.command}", args, workflow)


if __name__ == "__main__":
    raise SystemExit(main())
