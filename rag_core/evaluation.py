"""Evaluate uploaded reference answers against local Ollama models."""

import asyncio
import csv
import io
import json
from argparse import Namespace
from statistics import mean

from .indexing import ollama_client
from .ragas_lab_common import append_result, check_models, openai_client, ragas_model, score_metric, write_json
from .workflow import ask


METRICS = {
    "factual_correctness": "Factual correctness",
    "answer_relevancy": "Answer relevancy",
    "faithfulness": "Faithfulness",
    "context_precision": "Context precision",
    "context_recall": "Context recall",
}
CONTEXT_METRICS = ("faithfulness", "context_precision", "context_recall")


def parse_ground_truth(filename, payload):
    source = payload.decode("utf-8-sig")
    if filename.lower().endswith(".csv"):
        rows = list(csv.DictReader(io.StringIO(source)))
    elif filename.lower().endswith(".jsonl"):
        rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    else:
        rows = json.loads(source)
        if isinstance(rows, dict):
            rows = rows.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Upload a non-empty CSV, JSON array, JSONL file, or JSON object with a cases list.")

    cases = []
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Row {number} must be an object.")
        question = row.get("question") or row.get("user_input")
        reference = row.get("ground_truth") or row.get("reference")
        if any(not isinstance(value, str) or not value.strip() for value in (question, reference)):
            raise ValueError(f"Row {number} needs a question and a non-empty ground_truth or reference.")
        cases.append({"row": number, "id": str(row.get("id") or number),
                      "question": question.strip(), "reference": reference.strip()})
    return cases


async def evaluate(args, run_dir, progress):
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, FactualCorrectness, Faithfulness

    write_json(run_dir / "ground_truth.json", args.cases)
    digests = check_models(*args.models, args.judge, args.embedding_model)
    write_json(run_dir / "models.json", digests)
    ollama = ollama_client(args.timeout)
    rows = []
    total = len(args.models) * len(args.cases)
    async with openai_client(args.timeout, asynchronous=True) as client:
        judge = ragas_model(client, args.judge)
        metrics = {
            "factual_correctness": FactualCorrectness(llm=judge),
            "answer_relevancy": AnswerRelevancy(
                llm=judge, embeddings=OpenAIEmbeddings(client=client, model=args.embedding_model),
            ),
            "faithfulness": Faithfulness(llm=judge),
            "context_precision": ContextPrecision(llm=judge),
            "context_recall": ContextRecall(llm=judge),
        }
        for model_number, model in enumerate(args.models, start=1):
            for case in args.cases:
                progress(len(rows), total, model, case["id"])
                folder = run_dir / f"model-{model_number:02d}" / f"row-{case['row']:04d}"
                folder.mkdir(parents=True)
                row = {**case, "model": model, "answer": None, "status": "error",
                       "contexts": [], "citations": [], "metrics": {}, "error": None}
                try:
                    if args.use_rag:
                        settings = Namespace(**vars(args))
                        settings.question, settings.model = case["question"], model
                        ask(settings, folder)
                        results = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))["results"]
                        answer = results[args.reranking]
                        if "error" in answer:
                            raise RuntimeError(answer["error"])
                        row.update(
                            answer=answer["answer"], status=answer["status"], citations=answer["citations"],
                            contexts=[passage["text"] for passage in answer["passages"]],
                        )
                    else:
                        response = ollama.chat(
                            model=model, messages=[
                                {"role": "system", "content": "Answer the question directly and concisely. Include essential facts and avoid unrelated background."},
                                {"role": "user", "content": case["question"]},
                            ],
                            think=False,
                            options={"temperature": 0, "num_predict": 512},
                        )
                        write_json(folder / "model_response.json", response.model_dump(mode="json"))
                        row["finish_reason"] = response.done_reason
                        row["answer"] = response.message.content.strip()
                        row["status"] = "answered" if row["answer"] else "empty_answer"
                        if not row["answer"]:
                            reason = response.done_reason or "unknown"
                            row["error"] = f"Ollama returned no answer text (finish reason: {reason})."

                    question, reference = case["question"], case["reference"]
                    context, answer = row["contexts"], row["answer"]
                    if row["status"] == "answered":
                        row["metrics"]["factual_correctness"] = await score_metric(
                            metrics["factual_correctness"], response=answer, reference=reference,
                        )
                        row["metrics"]["answer_relevancy"] = await score_metric(
                            metrics["answer_relevancy"], user_input=question, response=answer,
                        )
                        if context:
                            row["metrics"]["faithfulness"] = await score_metric(
                                metrics["faithfulness"], user_input=question, response=answer, retrieved_contexts=context,
                            )
                    if context:
                        for name in ("context_precision", "context_recall"):
                            row["metrics"][name] = await score_metric(
                                metrics[name], user_input=question, reference=reference, retrieved_contexts=context,
                            )
                except Exception as error:
                    row["error"] = str(error)
                append_result(run_dir / "results.jsonl", row)
                rows.append(row)
                print(f"{model} row {case['id']}: {row['status']} · {row['error'] or 'saved'}", flush=True)
    summary = summarize(rows, args.models, args.use_rag)
    write_json(run_dir / "summary.json", summary)
    progress(total, total, "", "")
    return int(any(row["error"] or any(m["error"] for m in row["metrics"].values()) for row in rows))


def summarize(rows, models, use_rag):
    summary = []
    for model in models:
        group = [row for row in rows if row["model"] == model]
        result = {"model": model, "rows": len(group), "answered": sum(row["status"] == "answered" for row in group)}
        for name in METRICS if use_rag else tuple(METRICS)[:2]:
            scores = [row["metrics"].get(name, {}).get("value") for row in group]
            scored = [value for value in scores if value is not None]
            result[name] = mean(scored) if scored else None
            result[f"{name}_scored"] = len(scored)
        summary.append(result)
    return summary


def run_evaluation(args, run_dir, progress):
    return asyncio.run(evaluate(args, run_dir, progress))
