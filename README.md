# PDF Retrieval Lab

## Screenshots

**RAG search** with the same question and passages compared with and without reranking.

![Streamlit RAG search showing index settings and answers with and without reranking](docs/screenshots/rag-comparison.png)

**Ragas evaluation** showing a saved one-question run. The factual correctness score of 0.000 is the judge's recorded score for the Hogwarts answer.

![Streamlit Ragas evaluation showing metric scores, the reference answer, and the model answer](docs/screenshots/ragas-evaluation.png)

## Run locally

Set up Python 3.11 from PowerShell in the Ragas folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/pdfs
```

Place your PDFs in `data/pdfs`. Start Ollama with `qwen3.5:4b` and `nomic-embed-text:latest` available locally, then start the app.

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Click **Apply and reindex** on the first launch to build the local Chroma index.

Choose **Recursive**, **Fixed character windows**, **Sentence-aware**, or **Paragraph-first**, then click **Apply and reindex**. The app builds or resumes the collection for the selected method, size, and overlap. It switches after all PDFs have been indexed. All methods keep PDF page metadata. Sentence-aware splits favor sentence endings, and paragraph-first keeps separate paragraphs apart when the PDF preserves blank lines.

Use **Run question** to search the active index. **Dense cosine** matches meaning, **Keyword (BM25)** matches terms, and **Hybrid** combines both ranked lists. **Dense with diversity (MMR)** trades some similarity for less repetitive context. **Exact phrase** matches the text inside double quotes, or the entire input if there are no quotes. The first keyword or phrase search builds an in-memory text index for the collection and selected book scope.

**Compare both** retrieves the candidates once. One answer takes the first few candidates, and the other uses Ollama to prioritize relevant candidates before choosing its context. Candidates omitted by the reranker keep their original order at the end. The final passage limit, answer model, prompt, and context budget are shared. Expand the context in each column to see which passages moved. The app shows timings, answer text, and quotes rather than assigning a correctness score.

Ollama returns evidence IDs. The app finds those IDs in the retrieved context and copies the original text into the citations. If Ollama returns invalid IDs, the app retries once and logs the result separately from an insufficient-evidence response. Read the cited passage to check whether it supports the answer.

## Project tree

### Evaluate models with Ragas

Open **Ragas evaluation** in the sidebar. Upload a UTF-8 CSV with `question,ground_truth` headers, a JSON array of rows, or a JSONL file. The uploader also accepts `user_input` and `reference` field names, and the lab's JSON files with a `cases` list. Each row needs a written reference answer. Download the CSV template from the app to get started.

Enter one or more local Ollama model tags separated by commas, and select a judge and scoring embedding model. **Model only** sends each question directly to the model. **RAG with active index** runs the same questions with the chosen retrieval settings and saves the passages and citations.

Both modes show Factual Correctness against the reference and Answer Relevancy against the question. RAG mode also shows Faithfulness, Context Precision, and Context Recall when their inputs are available. Results appear above the form after the evaluation finishes. Use **Saved evaluation run** to open an earlier run, including any rows saved before an interruption. Use **Read a full answer** to see the reference and model response together. Results are downloadable and saved under `runs/ragas_evaluation/`. [Ragas Factual Correctness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/)

### Files and folders

```text
Ragas/
├── streamlit_app.py        UI entry point
├── chroma_rag.py           CLI entry point
├── requirements.txt
├── rag_core/
│   ├── chunking.py        Page-safe chunking strategies
│   ├── indexing.py        Chroma collections and embeddings
│   ├── retrieval.py       Search and reranking
│   ├── generation.py      Answers and evidence IDs
│   ├── evaluation.py      Ground-truth parsing and Ragas workflow
│   ├── evaluation_ui.py   Upload and score display
│   ├── workflow.py        Shared comparison pipeline
│   └── ragas_lab_common.py PDF loading, Ollama and logging
├── data/pdfs/              Source PDFs
├── learning/              Notebook and Ragas evaluation scripts
├── docs/                  Learning guides
├── chroma_db/             Persistent indexes
└── runs/                  Saved experiment logs
```

## Logged data

- **Index manifest** records the source filenames and hashes, embedding model digest, chunk size, overlap, collection name, and passage counts.
- **Candidate** carries a chunk ID, book ID, filename, PDF page, passage text, and retrieval scores when available.
- **Comparison** records the chunking method, retrieval time, and candidate count. Each variant stores ranked IDs, final context, answer status, cited passage text, timings, and any error.

Find the shared candidates in `candidates.json` and the comparison in `comparison.json`. Each variant logs the exact model input passages and raw response. The UI also offers a download of the comparison.

The CLI uses the same services. [Scripts guide](docs/Ragas_Scripts_Guide.md)

```powershell
.\.venv\Scripts\python.exe -B chroma_rag.py ask "What school does Harry attend?" --retrieval hybrid --reranking compare
```
