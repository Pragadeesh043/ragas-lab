"""Streamlit controls for the local PDF retrieval lab."""

import json
from argparse import Namespace
from threading import Lock

import streamlit as st

from rag_core.chunking import CHUNKING_METHODS
from rag_core.evaluation_ui import evaluation_page
from rag_core.indexing import CHUNK_OVERLAP, CHUNK_SIZE, index_pdfs, read_index
from rag_core.retrieval import RETRIEVAL_METHODS
from rag_core.workflow import ask
from rag_core.ragas_lab_common import LAB_DIR, PDF_DIR, run_logged


DB = LAB_DIR / "chroma_db"
MODES = {"Without reranking": "off", "With reranking": "on", "Compare both": "compare"}


@st.cache_resource
def operation_lock():
    return Lock()


def logged_operation(name, args, workflow):
    # The existing logger captures process-wide stdout and stderr.
    lock = operation_lock()
    if not lock.acquire(blocking=False):
        raise RuntimeError("Another indexing or question run is in progress. Try again when it finishes.")
    run_dir = None

    def capture(settings, folder):
        nonlocal run_dir
        run_dir = folder
        return workflow(settings, folder)

    try:
        return run_logged(name, args, capture), run_dir
    finally:
        lock.release()


def show_answer(label, result, initial_ranks):
    st.subheader(label)
    if "error" in result:
        st.error(result["error"])
    if "answer" in result:
        st.text(result["answer"])
        if result.get("status") == "invalid_model_citations":
            st.warning("Ollama could not select valid evidence IDs after a retry.")
        for citation in result["citations"]:
            st.caption(f"{citation['file']} · PDF page {citation['page']}")
            with st.expander("View cited passage"):
                st.text(citation["quote"])
        st.caption(
            f"Reranking {result['reranking_seconds']:.2f}s · "
            f"Generation {result['generation_seconds']:.2f}s"
        )
    passages = result.get("passages", [])
    if passages:
        with st.expander("Inspect the context sent to the model"):
            for row in passages:
                st.caption(f"Context #{row['number']} · Candidate #{initial_ranks[row['id']]} · {row['file']} · PDF page {row['page']}")
                st.text(row["text"])


def show_run(record):
    report, folder = record
    st.divider()
    st.subheader("Results")
    st.text(report["question"])
    st.caption(
        f"{RETRIEVAL_METHODS[report['method']]} · {report['chunking']} "
        f"{report['chunk_size']}-character chunks · "
        f"{report['candidate_count']} candidates · {report['retrieval_seconds']:.2f}s retrieval"
    )
    candidates = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))["passages"]
    ranks = {row["id"]: i for i, row in enumerate(candidates, start=1)}
    with st.expander("Inspect the shared candidates"):
        st.dataframe([
            {"Rank": i, "File": row["file"], "PDF page": row["page"], "Passage": row["text"]}
            for i, row in enumerate(candidates, start=1)
        ], hide_index=True)
    columns = st.columns(len(report["results"]))
    for column, (mode, result) in zip(columns, report["results"].items(), strict=True):
        with column:
            show_answer("With reranking" if mode == "on" else "Without reranking", result, ranks)
    st.code(str(folder), language=None)
    st.download_button("Download comparison JSON", (folder / "comparison.json").read_bytes(), "comparison.json")


def main():
    st.set_page_config(page_title="PDF Retrieval Lab", layout="wide")
    st.title("PDF Retrieval Lab")

    manifest = read_index(DB)
    page = st.sidebar.radio("Lab", ["RAG search", "Ragas evaluation"])
    if page == "Ragas evaluation":
        evaluation_page(DB, manifest, logged_operation)
        return
    if message := st.session_state.pop("index_message", None):
        st.success(message)
    with st.sidebar:
        st.header("Index settings")
        with st.form("index"):
            chunking = st.selectbox(
                "Chunking method", list(CHUNKING_METHODS), format_func=CHUNKING_METHODS.__getitem__,
                index=list(CHUNKING_METHODS).index(manifest.get("chunking", "recursive") if manifest else "recursive"),
            )
            size = st.number_input("Chunk size (characters)", min_value=1, value=manifest["chunk_size"] if manifest else CHUNK_SIZE, step=50)
            overlap = st.number_input("Overlap (characters)", min_value=0, value=manifest["overlap"] if manifest else CHUNK_OVERLAP)
            build = st.form_submit_button("Apply and reindex", type="primary")
        if build:
            if overlap >= size:
                st.error("Overlap must be smaller than the chunk size.")
            else:
                progress = st.empty()
                try:
                    args = Namespace(
                        db=DB, pdf_dir=PDF_DIR, output_dir=LAB_DIR / "runs", chunk_size=size, overlap=overlap,
                        chunking=chunking,
                        embedding_model=manifest["embedding_model"] if manifest else "nomic-embed-text:latest", timeout=120,
                    )
                    with st.spinner("Updating the Chroma index…"):
                        code, folder = logged_operation(
                            "chroma_index", args, lambda settings, run: index_pdfs(settings, run, progress.caption)
                        )
                    if code == 0:
                        st.session_state["index_message"] = f"Index ready. Run log: {folder / 'run.log'}"
                        st.rerun()
                    st.error(f"Indexing failed. See {folder / 'run.log'}.")
                except Exception as error:
                    st.error(str(error))

    if not manifest:
        st.info("Use Apply and reindex to build the PDF index.")
        return
    stats = st.columns(3)
    stats[0].metric("PDFs", len(manifest["sources"]))
    stats[1].metric("Indexed passages", f"{manifest['total']:,}")
    stats[2].metric("Active chunk size", f"{manifest['chunk_size']} characters")

    with st.form("question"):
        question = st.text_input("Question")
        method_column, ranking_column, book_column = st.columns(3)
        method = method_column.selectbox("Retrieval method", list(RETRIEVAL_METHODS), format_func=RETRIEVAL_METHODS.__getitem__)
        mode = ranking_column.selectbox("Reranking", MODES.keys(), index=2)
        books = {"All PDFs": None, **{source["file"]: source["id"] for source in manifest["sources"]}}
        book = book_column.selectbox("Search in", books.keys())
        depth_column, pool_column, model_column = st.columns(3)
        depth = depth_column.number_input("Passages sent to model", min_value=1, max_value=10, value=4)
        pool = pool_column.number_input("Reranking candidate pool", min_value=2, max_value=16, value=12)
        model = model_column.text_input("Ollama answer and reranker model", value="qwen3.5:4b")
        submitted = st.form_submit_button("Run question", type="primary")
    if submitted:
        if not question.strip() or not model.strip():
            st.error("Enter a question and model name.")
        else:
            args = Namespace(
                db=DB, output_dir=LAB_DIR / "runs", chunk_size=manifest["chunk_size"], overlap=manifest["overlap"],
                question=question.strip(), model=model.strip(), timeout=120, book=books[book],
                retrieval=method, reranking=MODES[mode], k=depth, candidates=pool,
                chunking=manifest.get("chunking", "recursive"),
            )
            try:
                with st.spinner("Retrieving passages and generating answers…"):
                    code, folder = logged_operation("chroma_ask", args, ask)
                comparison = folder / "comparison.json"
                if comparison.is_file():
                    st.session_state["last_run"] = (json.loads(comparison.read_text(encoding="utf-8")), folder)
                if code:
                    st.error(f"The run reported an error. See {folder / 'run.log'}.")
            except Exception as error:
                st.error(str(error))

    if record := st.session_state.get("last_run"):
        show_run(record)


if __name__ == "__main__":
    main()
