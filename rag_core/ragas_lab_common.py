"""Shared settings, source data, and run logs for the Ragas lab scripts."""

import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from hashlib import file_digest as hash_stream
from importlib.metadata import PackageNotFoundError, version
import json
import logging
from math import isfinite
from numbers import Real
import os
from pathlib import Path
import sys
import traceback
from uuid import uuid4


LAB_DIR = Path(__file__).resolve().parents[1]
PDF_DIR = LAB_DIR / "data" / "pdfs"
NOTEBOOK = LAB_DIR / "learning" / "Ragas_Learning.ipynb"
BASELINE_PDF = PDF_DIR / (
    "Harry Potter and the Goblet of Fire -- J_ K_ Rowling, Jim Kay -- "
    "Harry Potter, #4, London, Great Britain, 2015 -- Bloomsbury -- "
    "isbn13 9781408865422 -- 8efbf8e9f8b4592c7b0dbedec9c0ec05 -- Anna’s .pdf"
)
OLLAMA_URL = "http://127.0.0.1:11434"
ABSTENTION = "I couldn't find that in the retrieved passages."


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return number


def script_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", default="qwen3.5:4b", help="Local Ollama model for scoring or generation.")
    parser.add_argument("--embedding-model", default="nomic-embed-text:latest")
    parser.add_argument("--timeout", type=positive_int, default=120, help="Seconds allowed per model request.")
    parser.add_argument("--output-dir", type=Path, default=LAB_DIR / "runs")
    return parser


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def append_result(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n")


class Tee:
    """Keep a readable transcript while showing normal terminal output."""

    def __init__(self, terminal, transcript):
        self.terminal = terminal
        self.transcript = transcript

    def write(self, text):
        self.transcript.write(text.replace("\r\n", "\n").replace("\r", "\n"))
        self.transcript.flush()
        try:
            self.terminal.write(text)
        except UnicodeEncodeError:
            encoding = self.terminal.encoding or "utf-8"
            self.terminal.write(text.encode(encoding, "replace").decode(encoding))
        return len(text)

    def flush(self):
        self.transcript.flush()
        self.terminal.flush()

    def isatty(self):
        return self.terminal.isatty()

    @property
    def encoding(self):
        return self.terminal.encoding


def run_logged(name, args, workflow):
    # Set these before importing Ragas or LangChain in the workflow.
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    start = datetime.now(timezone.utc)
    run_dir = args.output_dir.resolve() / name / f"{start:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in ("ragas", "ollama", "langchain-ollama", "openai", "pypdf", "chromadb", "rank-bm25", "streamlit"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    manifest = {
        "script": name, "started_utc": start.isoformat(), "status": "running",
        "settings": vars(args), "python": sys.version.split()[0], "packages": versions,
    }
    write_json(run_dir / "manifest.json", manifest)

    with (run_dir / "run.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            root_logger = logging.getLogger()
            old_level = root_logger.level
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
            root_logger.addHandler(handler)
            root_logger.setLevel(logging.INFO)
            print(f"Run folder: {run_dir}", flush=True)
            try:
                exit_code = workflow(args, run_dir)
                manifest["status"] = "completed" if exit_code == 0 else "completed_with_errors"
            except KeyboardInterrupt:
                exit_code = 130
                manifest["status"] = "interrupted"
                print("Interrupted. Outputs saved so far are in the run folder.", file=sys.stderr)
            except Exception as error:
                exit_code = 1
                manifest["status"] = "failed"
                manifest["error"] = f"{type(error).__name__}: {error}"
                traceback.print_exc()
            finally:
                root_logger.removeHandler(handler)
                root_logger.setLevel(old_level)
                manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
                write_json(run_dir / "manifest.json", manifest)
                print(f"Run status: {manifest['status']}")
    return exit_code


def notebook_cells(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return {cell["id"]: cell for cell in data["cells"]}


def reference_cases(cells):
    # Read the notebook's literal data without executing any cells.
    source = "".join(cells["reference-cases"]["source"])
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "cases" for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError("Could not find the reference question list in the notebook.")


def file_digest(path):
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("rb") as stream:
        return hash_stream(stream, "sha256").hexdigest()


def load_pages(path, page_range=None):
    from langchain_core.documents import Document
    from pypdf import PdfReader

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}. Use --pdf to select the file.")
    reader = PdfReader(path)
    first, last = page_range or (1, len(reader.pages))
    if not 1 <= first <= last <= len(reader.pages):
        raise ValueError(f"Page range {first}–{last} is outside this {len(reader.pages)}-page PDF.")

    documents = []
    skipped = []
    for page_number in range(first, last + 1):
        text = (reader.pages[page_number - 1].extract_text() or "").replace("\u00ad", "").strip()
        if text:
            documents.append(Document(page_content=text, metadata={"page": page_number}))
        else:
            skipped.append(page_number)
    if not documents:
        raise ValueError("No extractable text in the selected pages.")
    print(f"Loaded {len(documents)} text pages from PDF pages {first}–{last}. Skipped: {skipped}.")
    return documents


def check_models(*models):
    import httpx
    from ollama import Client, ResponseError

    try:
        listing = Client(host=OLLAMA_URL, timeout=5, trust_env=False).list()
    except (ConnectionError, httpx.HTTPError, ResponseError) as error:
        raise RuntimeError("Start the Ollama app or run ollama serve before running this script.") from error
    available = {entry.model: entry.digest for entry in listing.models}
    requested = {
        model: model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
        for model in models
    }
    missing = sorted(set(requested.values()) - available.keys())
    if missing:
        raise RuntimeError("Missing local model tags: " + ", ".join(missing) + ". Check ollama list or pull the models first.")
    return {model: available[tag] for model, tag in requested.items()}


def openai_client(timeout, *, asynchronous):
    import httpx
    from openai import AsyncOpenAI, OpenAI

    client_class, transport_class = (AsyncOpenAI, httpx.AsyncClient) if asynchronous else (OpenAI, httpx.Client)
    return client_class(
        base_url=f"{OLLAMA_URL}/v1", api_key="ollama", timeout=timeout, max_retries=0,
        http_client=transport_class(trust_env=False, timeout=timeout),
    )


def ragas_model(client, model):
    from ragas.llms import llm_factory

    return llm_factory(model, client=client, temperature=0, max_tokens=1024, reasoning_effort="none", extra_body={"think": False},)


async def score_metric(metric, **inputs):
    try:
        result = await metric.ascore(**inputs)
        value = result.value
        if isinstance(value, Real):
            value = float(value)
            if not isfinite(value):
                raise ValueError(f"Metric returned a non-finite score: {value}")
        return {"value": value, "reason": result.reason, "traces": result.traces, "error": None}
    except Exception as error:
        logging.getLogger(__name__).exception("Metric %s failed", metric.name)
        return {"value": None, "reason": None, "traces": None, "error": f"{type(error).__name__}: {error}"}
