# Ragas Lab Guide

This guide follows all 27 cells in `Ragas_Learning.ipynb`. The numbers count both text and code cells, starting from the title at the top. Read the notes before running the matching cell. Saved output is visible when you open the notebook. A fresh Python session needs the earlier code cells to run again before it can use their data.

**The whole lab in one line** · Split the book into passages → find passages for a question → answer from those passages → score the result → check it yourself.

For the manual audit, run through Cell 17, then use Cells 22 and 23. To try different chunk sizes, build the baseline index in Cell 16, then go to Cell 25.

- **RAG** is the search-and-answer process. It gives the model passages to use when answering.
- **Ragas** scores parts of that process. A person can use the scores to decide which examples to inspect.
- **A chunk** is a short passage cut from a PDF page. **An embedding** is a list of numbers that helps the search compare a passage with a question.
- **`k`** means how many passages the search returns. At `k=4`, the model sees four passages.

## Start with a small example

### 01 · Lab overview

- **What** Introduces the notebook and its goal.
- **Why** You need to know what you are building and what you will measure.
- **How** The text shows how to open JupyterLab and start Ollama for the PDF exercises.

### 02 · Set up Python

- **What** Loads the tools for reading PDFs, searching, answering, scoring, and drawing charts.
- **Why** Later cells use these tools through the names imported here.
- **How** Python imports the packages, prints some versions, and sets charts to appear inside the notebook.

### 03 · Explain the sample retrieval

- **What** Gives a tiny example of what the search found and what it should have found.
- **Why** You can work out precision and recall by hand before seeing the code.
- **How** The search found three passages. Only one was relevant, and it found one of the two passages known to be relevant.

### 04 · Score the sample

- **What** Runs the small Ragas example and plots two scores.
- **Why** You can check the results yourself just by counting IDs.
- **How** Ragas matches passage IDs. One of three retrieved IDs matches, so precision is about 0.33. One of two known relevant IDs was found, so recall is 0.50.

## Build the search and set up the test

### 05 · Keep PDF page numbers

- **What** Explains how the notebook keeps track of where a passage came from.
- **Why** You need a page number to check a citation or a reference answer.
- **How** Each chunk stays within one PDF page. Page 1 means the first page in the PDF viewer.

### 06 · Choose and read the PDF

- **What** Loads the text and sets the chunk size, overlap, and chapter range for the quick test.
- **Why** The index needs the text, and the evaluation needs the page numbers for this exact copy.
- **How** Python reads each page, keeps its page number, and reports pages without extractable text. The baseline uses 800 characters per chunk and repeats up to 120 characters across chunk boundaries.

The original 446-page copy is no longer in the lab. If you restore it to data/pdfs, use this setting in Cell 06 to reproduce the saved baseline with the original **446-page** PDF.

```python
PDF_NAME = (
    "Harry Potter and the Goblet of Fire -- J_ K_ Rowling, Jim Kay -- "
    "Harry Potter, #4, London, Great Britain, 2015 -- Bloomsbury -- "
    "isbn13 9781408865422 -- 8efbf8e9f8b4592c7b0dbedec9c0ec05 -- Anna’s .pdf"
)
```

The copy named `Book 4 - Harry Potter and the Goblet of Fire.pdf` has 468 pages. If you choose it, check the quick-test range and reference page numbers first.

### 07 · Explain what the local models do

- **What** Introduces the embedding model, the search, the answering model, and the judge.
- **Why** A bad answer can come from a search that missed the evidence or from a model that used the evidence poorly.
- **How** Nomic turns the question and passages into numbers for matching. Qwen answers from the retrieved passages. A separate call to Qwen grades the result for Ragas.

### 08 · Connect to Ollama and define the index builder

- **What** Checks the local models and prepares a function that can build a searchable index.
- **Why** Later cells need the same search and scoring setup for a fair comparison.
- **How** The cell checks that Ollama has the models, sets up Qwen to return an answer and page numbers, and defines a function that splits and embeds text in batches.

### 09 · Explain the reference questions

- **What** Introduces the questions and the verified answers used for evaluation.
- **Why** You need known evidence to check the system. Questions outside the book also test whether the model will say it lacks evidence.
- **How** The answering model gets the question and retrieved passages. The grader uses the verified answer where the scoring rule calls for it.

### 10 · Define the reference questions

- **What** Stores eight questions and displays them in a table.
- **Why** Both search settings need the same questions to make the comparison useful.
- **How** Six questions have a short verified answer and supporting PDF pages. Two have no reference answer because the book does not answer them.

### 11 · Explain the scores and checks

- **What** Gives the meaning of each column you will see in the results.
- **Why** A ranking score, a grounding score, and a page check answer different questions.
- **How** Context precision checks where useful passages rank. Context recall checks how much of the verified answer the passages support. Faithfulness checks support for claims in the model's answer. A page hit means the search reached a verified page. Citation validity means the cited pages were among the retrieved pages.

### 12 · Define how to answer and score a question

- **What** Creates the functions that search, answer, score, and save one result per question and setting.
- **Why** Reusing the same functions keeps the comparison consistent and gives the audit the exact passages the model saw.
- **How** The code asks Qwen to answer from the passages, records a decline when Qwen signals missing evidence, checks cited page numbers, and calls Ragas. Errors are saved in the result row.

## Run and read the baseline

### 13 · Explain the quick test

- **What** Introduces a short check on chapters 1–3. This is the smoke test.
- **Why** A small run can reveal setup problems before the notebook processes the whole book.
- **How** It previews one normal question and one example where the supplied passage cannot support the answer.

### 14 · Run the quick test

- **What** Checks that searching, answering, citing, and scoring work together.
- **Why** It gives you a working example before you wait for the full run.
- **How** The code builds a small index, runs the first question at `k=4`, and checks for scores and a citation to a retrieved page. It then asks the judge to score an unsupported answer as a check.

### 15 · Explain the full-book comparison

- **What** Describes the two search settings the notebook will compare.
- **Why** Changing only the number of passages makes it easier to see what the extra context does.
- **How** The top-two setting uses the first two passages from the same top-four search. Both settings use the same questions, prompts, and models.

### 16 · Build the full PDF index

- **What** Turns the pages with extractable text into a searchable collection of passages.
- **Why** The next cell needs an index before it can find passages for a question.
- **How** The index builder splits the pages, asks Ollama for embeddings, and keeps the text and page numbers in memory. You can reuse this index while the Python session stays open.

### 17 · Run the full-book comparison

- **What** Runs eight questions at two settings and shows the 16 results.
- **Why** Individual answers show which questions improved, got worse, or stayed the same.
- **How** The evaluation code searches once per question, tries two and four passages, and displays scores, generated answers, citations, and declines to answer.

### 18 · Summarize the results

- **What** Shows averages, score counts, rates, and a chart for the two settings.
- **Why** Averages show the overall pattern. Counts show how many results contributed to each average.
- **How** The code groups rows by `k` and averages available scores. Faithfulness is averaged over the answers with claims that received a score.

### 19 · Explain why to read an individual answer

- **What** Introduces a closer look at a question whose result changed.
- **Why** An average can hide a wrong answer or a judging mistake.
- **How** Compare the answer, the retrieved pages, and the verified evidence to see where the result went off track.

### 20 · Show a changed result

- **What** Displays both answers for one selected question.
- **Why** The side-by-side view gives you a concrete example to check against the book.
- **How** The code looks for the largest score change. If scores did not change, it looks for a changed answer and then falls back to the first question.

## Check the judge and try a retrieval change

### 21 · Explain how to review answers by hand

- **What** Introduces separate labels for correctness and grounding.
- **Why** The verified answer tells you whether the result is correct. The retrieved passages tell you whether the model had support for what it said.
- **How** Start with `q05` at `k=4`. Check the answer against the reference, then read the exact passages and judge which claims they support.

### 22 · Show the exact passages for one answer

- **What** Prints the question, reference, answer, score, and passages the model saw.
- **Why** A correct page number can still point to a chunk that leaves out the needed fact.
- **How** Choose a question ID and a retrieval depth. The cell reads the saved result from the current Python session and prints the passages in search order.

### 23 · Record your review

- **What** Provides a worksheet for the 12 answerable-question results and compares your grounding labels with the judge's.
- **Why** Scoring by hand helps you spot cases where you and the judge disagree.
- **How** Enter `True`, `False`, or `None` for correctness and grounding. Rerun the worksheet to see agreement for rows with both a human label and a judge score.

### 24 · Explain the chunk-size experiment

- **What** Introduces a comparison of 800- and 1,200-character chunks.
- **Why** A longer chunk might keep related facts together. It can also bring in extra text that makes a match less useful.
- **How** Keep the PDF, overlap, embedding model, and `k=4` fixed. Compare which setting retrieves the verified evidence pages.

### 25 · Run the chunk-size comparison

- **What** Builds a second index and counts evidence-page hits for both chunk sizes.
- **Why** The comparison shows which questions gained or lost a verified evidence page after changing the chunk size.
- **How** Both indexes search the same six answerable questions. The cell saves each set of retrieved passages and shows a table of the page hits. This is a search-only experiment.

### 26 · Explain what to inspect after the comparison

- **What** Points you to questions whose evidence-page result changed.
- **Why** Finding the right page is a useful lead. The passage still needs to contain the fact that answers the question.
- **How** Pick a changed question and open the passage viewer in the next cell.

### 27 · Read both sets of passages

- **What** Shows what both chunk sizes found for one question.
- **Why** Reading the text helps explain why a page hit helped or why it fell short.
- **How** Change the question ID as needed. The viewer prints the reference and reads the already retrieved passages from memory.
