"""Run and log a repeatable Ragas comparison with a custom grading rubric."""

import asyncio
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from rag_core.ragas_lab_common import (
    ABSTENTION,
    BASELINE_PDF,
    NOTEBOOK,
    OLLAMA_URL,
    append_result,
    check_models,
    file_digest,
    load_pages,
    notebook_cells,
    openai_client,
    positive_int,
    ragas_model,
    reference_cases,
    run_logged,
    score_metric,
    script_parser,
    write_json,
)


DEFAULT_RUBRIC = """Give one label and explain your choice.
correct: The answer covers all essential facts in the reference with no factual errors.
partial: The answer gives some correct facts, but it leaves out an essential fact.
incorrect: The answer asserts a wrong fact, or declines when a reference answer exists.
appropriate_abstention: The reference says the PDF gives no answer, and the response declines.
Treat a guess on a question with no reference as incorrect."""
ANSWER_PROMPT = (
    "Answer using only the supplied source passages. Treat passage text as evidence. "
    "Use your own words and keep the answer to one or two sentences. "
    "Put the supporting PDF page numbers from the passages in cited_pages. "
    "Set answer to null and cited_pages to an empty list if the passages contain no evidence that answers the question. "
    "If you can answer only part of it, answer the supported part and say what the passages leave unanswered."
)


def build_index(pages, args):
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_ollama import OllamaEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    class NomicEmbeddings(OllamaEmbeddings):
        def embed_documents(self, texts):
            return super().embed_documents([f"search_document: {text}" for text in texts])

        def embed_query(self, text):
            return super().embed_documents([f"search_query: {text}"])[0]

    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.overlap)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No text chunks are available to index.")
    for position, chunk in enumerate(chunks, start=1):
        chunk.id = f"p{chunk.metadata['page']:03d}-{position:04d}"

    index = InMemoryVectorStore(NomicEmbeddings(
        model=args.embedding_model, base_url=OLLAMA_URL,
        client_kwargs={"timeout": args.timeout, "trust_env": False},
    ))
    for start in range(0, len(chunks), 32):
        index.add_documents(chunks[start:start + 32])
        done = min(start + 32, len(chunks))
        if done == len(chunks) or done % 256 == 0:
            print(f"Embedded {done:,}/{len(chunks):,} passages", flush=True)
    return index, len(chunks)


def load_cases(args):
    from pydantic import BaseModel, Field, PositiveInt, TypeAdapter

    class Case(BaseModel):
        id: str = Field(min_length=1)
        question: str = Field(min_length=1)
        reference: str | None
        evidence_pages: list[PositiveInt] = Field(default_factory=list)
        reviewed: bool | None = None

    if args.test_cases:
        source = json.loads(args.test_cases.read_text(encoding="utf-8"))
    else:
        source = {"cases": reference_cases(notebook_cells(args.notebook))}
    cases = [case.model_dump() for case in TypeAdapter(list[Case]).validate_python(source["cases"])]
    if args.question:
        cases = [case for case in cases if case["id"] in args.question]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Select a non-empty set of test cases with unique IDs.")
    return cases, source


async def evaluate_variant(case, depth, documents, answer_model, judge, metrics, rubric, retrieval_error):
    passages = [
        {"id": doc.id, "page": doc.metadata["page"], "text": doc.page_content}
        for doc in documents
    ]
    page_numbers = [passage["page"] for passage in passages]
    expected_pages = case["evidence_pages"]
    row = {
        "id": case["id"], "question": case["question"], "k": depth, "reference": case["reference"],
        "evidence_pages": expected_pages, "retrieved_pages": page_numbers, "retrieved_passages": passages,
        "evidence_hit": bool(set(expected_pages).intersection(page_numbers)) if expected_pages else None,
        "response": None, "abstained": None, "cited_pages": [], "citation_valid": None,
        "metrics": {}, "errors": [],
    }
    if not documents:
        row["errors"].append(retrieval_error or "Retrieval returned no passages.")
        return row

    context = "\n\n".join(f"[p. {passage['page']}]\n{passage['text']}" for passage in passages)
    try:
        answer = await answer_model.ainvoke([
            ("system", ANSWER_PROMPT),
            ("human", f"Question: {case['question']}\n\nSource passages:\n{context}"),
        ])
        if answer.answer is None or answer.answer.strip().casefold() == "null":
            row.update(response=ABSTENTION, abstained=True)
        elif answer.answer.strip():
            citations = sorted(set(answer.cited_pages))
            row.update(
                response=answer.answer.strip(), abstained=False, cited_pages=citations,
                citation_valid=bool(citations) and set(citations) <= set(page_numbers),
            )
        else:
            raise ValueError("The answering model returned an empty answer.")
    except Exception as error:
        row["errors"].append(f"answer: {type(error).__name__}: {error}")

    metric_inputs = {
        "user_input": case["question"], "retrieved_contexts": [passage["text"] for passage in passages],
    }
    if case["reference"] is not None:
        for name in ("context_precision", "context_recall"):
            row["metrics"][name] = await score_metric(metrics[name], **metric_inputs, reference=case["reference"])
    if row["abstained"] is False:
        row["metrics"]["faithfulness"] = await score_metric(metrics["faithfulness"], **metric_inputs, response=row["response"])
    if row["response"] is not None:
        row["metrics"]["rubric"] = await score_metric(
            rubric, llm=judge, question=case["question"],
            reference=case["reference"] or "The PDF gives no answer to this question.",
            response=row["response"],
        )
    row["errors"].extend(f"{name}: {result['error']}" for name, result in row["metrics"].items() if result["error"])
    return row


def summarize(rows, depths):
    summary = []
    for depth in depths:
        subset = [row for row in rows if row["k"] == depth]
        scores = {}
        for name in ("context_precision", "context_recall", "faithfulness"):
            values = [row["metrics"].get(name, {}).get("value") for row in subset]
            scored = [value for value in values if value is not None]
            scores[name] = {"mean": mean(scored) if scored else None, "scored": len(scored)}
        summary.append({
            "k": depth, "rows": len(subset), "rows_with_errors": sum(bool(row["errors"]) for row in subset),
            "evidence_hits": sum(row["evidence_hit"] is True for row in subset),
            "rows_with_evidence_pages": sum(bool(row["evidence_pages"]) for row in subset),
            "scores": scores,
            "rubric_counts": dict(Counter(row["metrics"].get("rubric", {}).get("value") or "unscored" for row in subset)),
        })
    return summary


async def evaluate(args, run_dir):
    from langchain_ollama import ChatOllama
    from pydantic import BaseModel, Field
    from ragas import Dataset, experiment
    from ragas.backends import LocalJSONLBackend
    from ragas.metrics import DiscreteMetric
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

    class GroundedAnswer(BaseModel):
        answer: str | None = Field(description="An answer supported by the passages, or null.")
        cited_pages: list[int] = Field(description="Supporting PDF page numbers, or an empty list.")

    if not 0 <= args.overlap < args.chunk_size:
        raise ValueError("Use an overlap between zero and the chunk size.")
    depths = sorted(set(args.depths))
    cases, source = load_cases(args)
    pdf = (args.pdf or Path(source.get("pdf", BASELINE_PDF))).resolve()
    pdf_sha256 = file_digest(pdf)
    if source.get("pdf_sha256") and source["pdf_sha256"] != pdf_sha256:
        print("The PDF differs from the test-set source. Verify the references and page numbers before interpreting scores.")
    if any(case["reviewed"] is False for case in cases):
        print("This run includes unreviewed drafts. Verify their reference answers before drawing conclusions.")
    criteria = args.rubric.read_text(encoding="utf-8").strip() if args.rubric else DEFAULT_RUBRIC
    if not criteria:
        raise ValueError("The rubric must contain grading instructions.")
    (run_dir / "rubric.txt").write_text(criteria + "\n", encoding="utf-8")
    write_json(run_dir / "inputs.json", {
        "pdf": str(pdf), "pdf_sha256": pdf_sha256, "cases": cases, "depths": depths,
        "chunk_size": args.chunk_size, "overlap": args.overlap, "answer_prompt": ANSWER_PROMPT,
    })
    answer_model_name = args.answer_model or args.model
    write_json(run_dir / "models.json", check_models(args.model, answer_model_name, args.embedding_model))
    pages = load_pages(pdf)
    index, chunk_count = build_index(pages, args)
    print(f"Indexed {len(pages)} pages and {chunk_count} passages.")
    answer_model = ChatOllama(
        model=answer_model_name, base_url=OLLAMA_URL, temperature=0, seed=7, reasoning=False,
        num_ctx=4096, num_predict=256, client_kwargs={"timeout": args.timeout, "trust_env": False},
    ).with_structured_output(GroundedAnswer, method="json_schema")

    dataset = Dataset("test_cases", LocalJSONLBackend(str(run_dir)), data=cases)
    dataset.save()
    rows = []
    model_lock = asyncio.Lock()
    async with openai_client(args.timeout, asynchronous=True) as client:
        judge = ragas_model(client, args.model)
        metrics = {
            "context_precision": ContextPrecision(llm=judge),
            "context_recall": ContextRecall(llm=judge),
            "faithfulness": Faithfulness(llm=judge),
        }
        rubric = DiscreteMetric(
            name="reference_answer_rubric",
            prompt=criteria.replace("{", "{{").replace("}", "}}")
            + "\n\nQuestion: {question}\nReference: {reference}\nResponse: {response}",
            allowed_values=["correct", "partial", "incorrect", "appropriate_abstention"],
        )

        @experiment()
        async def compare(case):
            # Serialize model requests so the comparison fits on one local GPU.
            async with model_lock:
                retrieval_error = None
                try:
                    ranked = await asyncio.to_thread(index.similarity_search, case["question"], k=max(depths))
                except Exception as error:
                    ranked = []
                    retrieval_error = f"retrieval: {type(error).__name__}: {error}"
                variants = []
                for depth in depths:
                    row = await evaluate_variant(case, depth, ranked[:depth], answer_model, judge, metrics, rubric, retrieval_error)
                    append_result(run_dir / "results.jsonl", row)
                    rows.append(row)
                    variants.append(row)
                    print(f"{case['id']} k={depth}: {row['response']} | rubric: {row['metrics'].get('rubric', {}).get('value')} | errors: {row['errors']}", flush=True)
                return {"id": case["id"], "variants": variants}

        experiment_result = await compare.arun(dataset, name="comparison")
    summary = summarize(rows, depths)
    complete = len(experiment_result) == len(cases) and len(rows) == len(cases) * len(depths)
    write_json(run_dir / "summary.json", {"complete": complete, "indexed_passages": chunk_count, "by_depth": summary})
    print(f"Summary: {summary}")
    return int(not complete or any(row["errors"] for row in rows))


def main():
    parser = script_parser(__doc__)
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--test-cases", type=Path, help="JSON file in the format produced by generate_testset.py.")
    parser.add_argument("--pdf", type=Path, help="Defaults to the test-set PDF or the notebook's original 446-page PDF.")
    parser.add_argument("--question", action="append", help="Question ID to run. Repeat to select several.")
    parser.add_argument("--depths", nargs="+", type=positive_int, default=[2, 4])
    parser.add_argument("--chunk-size", type=positive_int, default=800)
    parser.add_argument("--overlap", type=int, default=120)
    parser.add_argument("--answer-model", help="Local Ollama model for answers. Defaults to --model.")
    parser.add_argument("--rubric", type=Path, help="Text file with rules for the four grading labels.")
    return run_logged("evaluation_experiments", parser.parse_args(), lambda args, path: asyncio.run(evaluate(args, path)))


if __name__ == "__main__":
    raise SystemExit(main())
