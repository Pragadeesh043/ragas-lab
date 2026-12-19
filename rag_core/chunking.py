"""Page-safe chunking strategies for experiments."""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNKING_METHODS = {
    "recursive": "Recursive",
    "fixed": "Fixed character windows",
    "sentence": "Sentence-aware",
    "paragraph": "Paragraph-first",
}


def split_pages(pages, method, size, overlap):
    if method not in CHUNKING_METHODS:
        raise ValueError(f"Unknown chunking method: {method}")
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than the chunk size.")
    options = {"chunk_size": size, "chunk_overlap": overlap}
    if method == "fixed":
        options.update(separators=[""])
    elif method == "sentence":
        options.update(separators=[r"(?<=[.!?])\s+", r"\n+", " ", ""], is_separator_regex=True)
    splitter = RecursiveCharacterTextSplitter(**options)
    if method == "paragraph":
        pages = [
            Document(page_content=block, metadata=page.metadata)
            for page in pages
            for block in re.split(r"\n[ \t]*\n+", page.page_content)
            if block.strip()
        ]
    return splitter.split_documents(pages)
