"""Score saved notebook answers for factual correctness and answer relevancy."""

import asyncio
import re
from pathlib import Path
from statistics import mean

from rag_core.ragas_lab_common import (
    ABSTENTION,
    NOTEBOOK,
    append_result,
    check_models,
    file_digest,
    notebook_cells,
    openai_client,
    ragas_model,
    reference_cases,
    run_logged,
    score_metric,
    script_parser,
    write_json,
)


def read_saved_answers(path):
    from bs4 import BeautifulSoup

    cells = notebook_cells(path)
    cases = {case["id"]: case for case in reference_cases(cells) if case["reference"] is not None}
    answers = {}
    faithfulness = {}
    for output in cells["full-run"]["outputs"]:
        markup = output.get("data", {}).get("text/html", "")
        soup = BeautifulSoup("".join(markup), "html.parser")
        for table in soup.find_all("table"):
            headers = [column.get_text(strip=True) for column in table.select("thead tr:last-child th")][1:]
            records = [
                dict(zip(headers, [column.get_text(strip=True) for column in row.find_all("td")], strict=True))
                for row in table.select("tbody tr")
            ]
            if headers == ["id", "k", "response"]:
                answers.update({(row["id"], int(row["k"])): row["response"] for row in records})
            if "faithfulness" in headers:
                faithfulness.update({
                    (row["id"], int(row["k"])): (
                        None if row["faithfulness"] in {"", "None", "NaN", "<NA>"} else float(row["faithfulness"])
                    )
                    for row in records
                })

    if not answers or answers.keys() != faithfulness.keys():
        raise ValueError("The notebook needs the saved answer and score tables from its full-book scoring cell.")
    return [
        {**cases[case_id], "k": depth, "response": response, "saved_faithfulness": faithfulness[(case_id, depth)]}
        for (case_id, depth), response in sorted(answers.items())
    ]


async def evaluate(args, run_dir):
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.metrics.collections import AnswerRelevancy, FactualCorrectness

    path = args.notebook.resolve()
    inputs = [row for row in read_saved_answers(path) if not args.question or row["id"] in args.question]
    if not inputs:
        raise ValueError("No saved answers match --question. Use a question ID such as q05.")

    write_json(run_dir / "inputs.json", {"notebook": str(path), "sha256": file_digest(path), "answers": inputs})
    write_json(run_dir / "models.json", check_models(args.model, args.embedding_model))
    rows = []
    async with openai_client(args.timeout, asynchronous=True) as client:
        judge = ragas_model(client, args.model)
        embeddings = OpenAIEmbeddings(client=client, model=args.embedding_model)
        factual = FactualCorrectness(llm=judge)
        relevancy = AnswerRelevancy(llm=judge, embeddings=embeddings)
        for row in inputs:
            answer = re.sub(r"(?:\s*\[p\.\s*\d+\])+\s*$", "", row["response"]).strip()
            result = {**row, "answer_scored": answer, "factual_correctness": None, "answer_relevancy": None}
            if not answer or answer in {ABSTENTION, "None", "null", "NaN", "<NA>"}:
                result["skipped"] = "The saved row has no factual answer to score."
            else:
                result["factual_correctness"] = await score_metric(factual, response=answer, reference=row["reference"])
                result["answer_relevancy"] = await score_metric(relevancy, user_input=row["question"], response=answer)
            append_result(run_dir / "results.jsonl", result)
            rows.append(result)
            print(f"{row['id']} k={row['k']}: {result['factual_correctness']} | {result['answer_relevancy']}", flush=True)

    summary = {}
    for name in ("factual_correctness", "answer_relevancy"):
        attempts = [row[name] for row in rows if row[name] is not None]
        values = [attempt["value"] for attempt in attempts if attempt["value"] is not None]
        summary[name] = {
            "mean": mean(values) if values else None, "scored": len(values),
            "errors": len(attempts) - len(values), "skipped": len(rows) - len(attempts),
        }
    write_json(run_dir / "summary.json", summary)
    print(f"Summary: {summary}")
    return int(any(metric["errors"] for metric in summary.values()))


def main():
    parser = script_parser(__doc__)
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--question", action="append", help="Question ID to score. Repeat to select several.")
    return run_logged("answer_quality", parser.parse_args(), lambda args, path: asyncio.run(evaluate(args, path)))


if __name__ == "__main__":
    raise SystemExit(main())
