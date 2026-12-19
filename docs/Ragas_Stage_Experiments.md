# How to test each stage of the seven-book RAG

The original baseline used 800-character chunks with 120 characters of overlap, Nomic embeddings, Chroma cosine search, six retrieved passages, and Qwen for answers. The Streamlit app lets you change chunking and retrieval and compare reranking side by side. Each run saves the passages and the answer so you can see where a result changed.

## Use the same questions every time

Start with these three cases. Open the cited PDF pages and verify the evidence before treating them as labels.

| Question | Answer to check | What it tests |
|---|---|---|
| What school does Harry attend? | Hogwarts School of Witchcraft and Wizardry. Book 1, PDF page 32 is a starting reference. | A direct fact |
| What kind of animal is Norbert in Book 1, and what kind of animal is Buckbeak in Book 3? | A dragon and a hippogriff. Mark one supporting passage in each book. | Evidence from two books |
| What is the orbital period of Neptune in Earth years? | The indexed books do not provide the answer. | Whether the assistant declines |

A page hit means the search reached a verified page. A passage hit means the returned text contains the fact. For the two-book case, count a complete hit only when the passages contain both facts.

## What the saved runs already show

In the school question, the cited passage was ranked second. In the gillyweed question, the successful answer cited rank nine. That passage says Dobby stole the gillyweed, which gives indirect evidence for the answer. These observations tell you where to start looking. A controlled comparison would rerun each question at the same settings except for the one change being tested.

## 1. Chunking

Compare 400-, 800-, and 1,200-character chunks. Keep the overlap at 120 characters, the embedding model fixed, and the retrieval depth at six. Record how many chunks each version creates, how long indexing takes, and how many questions retrieve complete evidence. Read a missed passage to see whether a chunk boundary separated a person from the fact about them.

## 2. Retrieval

Start with the saved index. Compare `k=2`, `k=6`, and `k=10`, one question at a time. Open `retrieval.json` in each run and mark the rank where the first useful passage appears. Later, compare dense search with keyword search and with a combination of both. This shows whether the search benefits from matching exact names, similar meanings, or both.

## 3. Indexing

An index makes vector search fast. Compare Chroma's cosine results with a direct cosine scan over the **same** saved vectors. Use the same query vector and compare the top six IDs and the time spent searching. A direct scan gives you a reference ranking. This test separates the search index's behavior from the quality of the embedding model. Record build time and storage size separately.

## 4. Reranking

Save the top ten candidates once. Compare keeping Chroma's first four with asking a reranker to choose four from those same ten. Count how often complete evidence makes the final four and how much time reranking adds. If the relevant passage was absent from the candidate list, look at retrieval first.

## 5. Context

Reuse the same ranked passages and the same answering model. Compare sending all four in rank order with sending the same four grouped by book. Record how much text reaches the model and read the citations. For the two-book question, check whether the evidence from each book survived the context assembly.

## 6. Generation

Freeze the exact context for each question. Compare two prompts or two local models, changing one at a time. Score Factual Correctness against the verified answer and Faithfulness against the supplied context. Also record whether the answer cited supporting text or declined. Check the scores against your own reading of the passages.

## First exercise you can run now

From PowerShell in the Ragas folder, with Ollama running:

```powershell
.\.venv\Scripts\python.exe chroma_rag.py ask "What school does Harry attend?" --k 2
.\.venv\Scripts\python.exe chroma_rag.py ask "What school does Harry attend?" --k 6
.\.venv\Scripts\python.exe chroma_rag.py ask "What school does Harry attend?" --k 10
```

Each command prints its run folder. Compare the three `retrieval.json` files first, then compare the three `answer.json` files. The question, index, and models stay the same in this exercise. The deeper settings give the model more passages, so this shows the combined effect of retrieval depth and added context. The index, reranking, and fixed-context comparisons above describe further experiments to build.
