"""Upload reference answers and inspect Ragas scores in Streamlit."""

import json
from argparse import Namespace

import streamlit as st

from .evaluation import METRICS, parse_ground_truth, run_evaluation, summarize
from .ragas_lab_common import LAB_DIR
from .retrieval import RETRIEVAL_METHODS


def evaluation_page(db, manifest, logged_operation):
    st.header("Ragas evaluation")
    output = st.container()
    st.caption("Upload reference answers, then score one or more local Ollama models against the same questions.")
    st.download_button(
        "Download CSV template",
        'question,ground_truth\n"Which school does Harry attend?","Hogwarts School of Witchcraft and Wizardry."\n',
        "ground_truth_template.csv", mime="text/csv",
    )
    upload = st.file_uploader("Ground-truth file", type=["csv", "json", "jsonl"])
    mode = st.radio("Answer source", ["RAG with active index", "Model only"], horizontal=True)
    use_rag = mode == "RAG with active index"
    if use_rag and not manifest:
        st.info("Build an index on the RAG search page, or choose Model only.")
    elif use_rag:
        st.caption(f"Active index · {manifest['chunk_size']} characters · {manifest.get('chunking', 'recursive')} chunking")
    models_text = st.text_input("Ollama models to evaluate (comma-separated)", "qwen3.5:4b")
    judge = st.text_input("Ollama judge model", "qwen3.5:4b")
    embedding = st.text_input("Scoring embedding model", "nomic-embed-text:latest")
    if use_rag:
        method = st.selectbox("Evaluation retrieval", list(RETRIEVAL_METHODS), format_func=RETRIEVAL_METHODS.__getitem__)
        depth = st.number_input("Evaluation passages", min_value=1, max_value=10, value=4)
        reranking = st.checkbox("Rerank evaluation passages")
    cases = None
    if upload is not None:
        try:
            cases = parse_ground_truth(upload.name, upload.getvalue())
            st.caption(f"{len(cases)} reference rows loaded. Showing the first five.")
            st.dataframe(cases[:5], hide_index=True)
        except ValueError as error:
            st.error(str(error))
    if st.button("Run Ragas evaluation", type="primary", disabled=not cases or (use_rag and not manifest)):
        models = list(dict.fromkeys(name.strip() for name in models_text.split(",") if name.strip()))
        if not models or not judge.strip() or not embedding.strip():
            st.error("Enter at least one answer model, a judge model, and an embedding model.")
        else:
            settings = Namespace(
                db=db, output_dir=LAB_DIR / "runs", cases=cases, models=models, judge=judge.strip(),
                embedding_model=embedding.strip(), use_rag=use_rag, timeout=120,
            )
            if use_rag:
                settings.__dict__.update(
                    chunk_size=manifest["chunk_size"], overlap=manifest["overlap"],
                    chunking=manifest.get("chunking", "recursive"), retrieval=method, k=depth,
                    candidates=12, reranking="on" if reranking else "off", book=None,
                )
            bar = st.progress(0.0, text="Starting evaluation")

            def progress(done, total, model, case_id):
                bar.progress(done / total, text=f"{done}/{total} scored · {model} · row {case_id}" if model else f"{done}/{total} processed")

            st.session_state.pop("evaluation_dir", None)
            try:
                code, folder = logged_operation(
                    "ragas_evaluation", settings, lambda args, path: run_evaluation(args, path, progress),
                )
                if (folder / "results.jsonl").is_file():
                    st.session_state["evaluation_run"] = folder
                if code:
                    st.warning(f"Some evaluation steps failed. See {folder / 'run.log'}.")
            except Exception as error:
                st.error(str(error))

    runs = LAB_DIR / "runs" / "ragas_evaluation"
    saved = sorted((path.parent for path in runs.glob("*/results.jsonl")), reverse=True)
    if saved:
        with output:
            if st.session_state.get("evaluation_run") not in saved:
                st.session_state["evaluation_run"] = saved[0]
            folder = st.selectbox("Saved evaluation run", saved, key="evaluation_run", format_func=lambda path: path.name)
            show_scores(folder)


def show_scores(folder):
    st.subheader("Evaluation results")
    result_file = folder / "results.jsonl"
    lines = result_file.read_text(encoding="utf-8").splitlines()
    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            st.warning("A result row is incomplete. Showing the rows saved so far.")
            break
    if not rows:
        st.info("This run has no complete result rows yet.")
        return
    summary_file = folder / "summary.json"
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        st.success(f"Evaluation finished. Showing {len(rows)} result rows.")
    else:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        settings = manifest["settings"]
        summary = summarize(rows, settings["models"], settings["use_rag"])
        expected = len(settings["models"]) * len(settings["cases"])
        st.warning(f"Partial results: {len(rows)}/{expected} rows saved. No final summary was written.")
    names = [name for name in METRICS if name in summary[0]]
    st.caption("Mean scores use successful metric calls. Counts show how many answers contributed to each mean.")
    st.dataframe([
        {
            "Model": row["model"], "Answered": f"{row['answered']}/{row['rows']}",
            **{
                METRICS[name]: f"{row[name]:.3f} ({row[f'{name}_scored']}/{row['rows']})" if row[name] is not None else "—"
                for name in names
            },
        }
        for row in summary
    ], hide_index=True)
    st.dataframe([
        {"Model": row["model"], "ID": row["id"], "Question": row["question"], "Reference": row["reference"],
         "Answer": row["answer"], "Status": row["status"], "Finish reason": row.get("finish_reason"),
         **{METRICS[name]: row["metrics"].get(name, {}).get("value") for name in names},
         "Errors": " | ".join(filter(None, [row["error"], *(v["error"] for v in row["metrics"].values())]))}
        for row in rows
    ], hide_index=True)
    selected = st.selectbox(
        "Read a full answer", range(len(rows)),
        format_func=lambda i: f"{rows[i]['model']} · {rows[i]['id']} · {rows[i]['question']}",
        key=f"evaluation_answer_{folder.name}",
    )
    row = rows[selected]
    st.caption("Reference answer")
    st.text(row["reference"])
    st.caption("Model answer")
    st.text(row["answer"] or "No answer text was returned.")
    st.code(str(folder), language=None)
    st.download_button("Download evaluation details", result_file.read_bytes(), "results.jsonl")
