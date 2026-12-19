# Ragas scripts and run logs

These three scripts extend the notebook. Start Ollama, then run the commands in PowerShell from the `Ragas` folder using the same Python environment as the notebook.

## 1. Score the saved answers

```powershell
.\.venv\Scripts\python.exe -m learning.answer_quality --question q05
```

Start with `q05` to score the two saved Triwizard Cup answers. **Factual Correctness** compares the claims with the verified reference answer. **Answer Relevancy** checks whether the answer addresses the question. Each row also includes the saved notebook faithfulness score, so you can see all three together. Omit `--question q05` to score all saved results for the six answerable questions. This script reads the saved notebook tables.

## 2. Draft a new test set

```powershell
.\.venv\Scripts\python.exe -m learning.generate_testset --pages 6-12 --size 4
```

Ragas takes text from the selected PDF pages, identifies people or things in each passage, then drafts questions and reference answers. The example uses the current 468-page Book 4 PDF. Use `--pdf` with a file path to select a different document. Ragas can return fewer drafts than requested, and the summary shows the actual count.

Open `test_cases.json` in the run folder. Check each question, answer, and evidence page against the PDF, edit or remove weak drafts, and set `reviewed` to `true` on cases you have checked. `ragas_testset.json` keeps the original generated samples and their source passages for review.

## 3. Run an experiment with a grading rubric

```powershell
.\.venv\Scripts\python.exe -m learning.evaluation_experiments --question q05 --depths 2 4
```

The original notebook reference pages require the original 446-page PDF. Supply it with --pdf, or pass a reviewed test set for a current PDF with --test-cases. The script builds a full-book index, answers the question with two and four passages, and logs scores and the exact passages each answer received. Remove `--question q05` to compare all eight notebook questions. The built-in rubric grades answers as `correct`, `partial`, `incorrect`, or `appropriate_abstention`. The judge also writes a reason for its grade.

- Test a change by repeating the same command with `--chunk-size 1200`. The default chunk size is 800.
- To test your own grading rules, edit a copy of `rubric.txt` from a run and pass its path with `--rubric`. Describe what each of the four labels should mean for your task.
- To use reviewed questions from Script 2, pass their JSON file with `--test-cases` and use the draft IDs if you want to select specific questions with `--question`.
- To try different local models, use `--model` for the judge and `--answer-model` for answers. Both default to `qwen3.5:4b` unless you change the judge. Each script's `--help` lists its options.

## Find and read the logs

Each script prints the location of its new run folder under `Ragas/runs/<script>/<timestamp>`. Here is what to open.

| File | What it records |
|---|---|
| `run.log` | Console output, progress, warnings, and errors. |
| `manifest.json` | Run status, timestamps, settings, and package versions. |
| `inputs.json` or `source.json` | The inputs for the run and a fingerprint of the source file. |
| `models.json` | Local model tags and their digests. |
| `results.jsonl` | One row per scored answer or experiment result, with scores, available judge details, and errors. |
| `ragas_testset.json` and `test_cases.json` | Raw generated samples and the editable draft test set from Script 2. |
| `summary.json` | Counts and headline results for a completed workflow, including scoring errors when present. |

Script 3 also saves the dataset, Ragas experiment results, and the exact rubric in its run folder. The output files can include excerpts from the PDF and generated answers. When sharing a run, choose the files you want to share.

## Search all seven books with Chroma

From PowerShell in the Ragas folder, start Ollama and use these commands.

```powershell
.\.venv\Scripts\python.exe chroma_rag.py index
.\.venv\Scripts\python.exe chroma_rag.py ask "Who gave Harry gillyweed before the second task?" --book book-04 --k 10
.\.venv\Scripts\python.exe chroma_rag.py ask "What is the name of the school Harry attends?"
```

The index command reads every PDF in `data/pdfs`, splits text into passages, and saves Ollama embeddings with file names and PDF page numbers in `chroma_db`. Repeat the command to resume an interrupted build or to index a changed set of PDFs. The question command reuses the saved index. Omit `--book` to search every book or use `--k` to change the number of retrieved passages.

Set `CHUNK_SIZE` in `rag_core/indexing.py` to change the CLI default, or pass `--chunk-size` before `index` or `ask`. If the saved chunk size or overlap differs from the requested settings, `ask` builds the matching index before retrieving. The previous collection remains available, so switching back to the same settings and PDFs can reuse its embeddings. For a graphical workflow, see the [Streamlit app guide](../README.md).

```powershell
.\.venv\Scripts\python.exe chroma_rag.py --chunk-size 1200 ask "What school does Harry attend?"
```

The script resolves Ollama's evidence IDs to the exact text and page of each retrieved passage. Read the passage to check whether it supports the answer.

Look in `runs/chroma_index` for the indexing report and in `runs/chroma_ask` for the retrieved passages, raw model response, citations, and answer. [Chroma documentation](https://docs.trychroma.com/)

## Ragas documentation

- [Factual Correctness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/) and [Answer Relevancy](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/answer_relevance/)
- [Generating a RAG test set](https://docs.ragas.io/en/stable/getstarted/rag_testset_generation/)
- [Ragas experiments and custom scoring](https://docs.ragas.io/en/stable/howtos/cli/rag_eval/)
