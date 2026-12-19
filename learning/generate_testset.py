"""Draft single-passage test questions from a PDF with Ragas."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

from rag_core.ragas_lab_common import (
    PDF_DIR,
    check_models,
    file_digest,
    load_pages,
    openai_client,
    positive_int,
    ragas_model,
    run_logged,
    script_parser,
    write_json,
)


def page_range(value):
    try:
        first, last = map(int, value.split("-"))
        if not 1 <= first <= last:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a one-based range such as 6-12.") from error
    return first, last


def draft_cases(samples, documents):
    pages_by_text = defaultdict(set)
    for document in documents:
        pages_by_text[document.page_content].add(document.metadata["page"])
    cases = []
    for position, sample in enumerate(samples, start=1):
        question = (sample.get("user_input") or "").strip()
        reference = (sample.get("reference") or "").strip()
        if not question or not reference:
            print(f"Draft {position} is missing a question or reference. See ragas_testset.json.")
            continue
        pages = set()
        for context in sample.get("reference_contexts") or []:
            pages.update(pages_by_text[context])
        cases.append({
            "id": f"draft-{position:03d}", "question": question, "reference": reference,
            "evidence_pages": sorted(pages), "reviewed": False,
        })
    return cases


def generate(args, run_dir):
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.run_config import RunConfig
    from ragas.testset import TestsetGenerator
    from ragas.testset.persona import Persona
    from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer
    from ragas.testset.transforms.extractors import NERExtractor
    from ragas.tokenizers import BaseTokenizer

    class CharacterTokenizer(BaseTokenizer):
        """Apply the extractor's size limit locally using character count."""

        def encode(self, text):
            return list(map(ord, text))

        def decode(self, tokens):
            return "".join(map(chr, tokens))

    pdf = args.pdf.resolve()
    source = {"pdf": str(pdf), "pdf_sha256": file_digest(pdf), "page_range": args.pages}
    write_json(run_dir / "source.json", source)
    documents = load_pages(pdf, args.pages)
    write_json(run_dir / "models.json", check_models(args.model, args.embedding_model))
    random.seed(args.seed)
    with openai_client(args.timeout, asynchronous=False) as client:
        model = ragas_model(client, args.model)
        generator = TestsetGenerator(
            llm=model, embedding_model=OpenAIEmbeddings(client=client, model=args.embedding_model),
            persona_list=[Persona(name="Reader", role_description="A reader asking clear factual questions about the passage.")],
        )
        testset = generator.generate_with_chunks(
            documents,
            testset_size=args.size,
            transforms=[NERExtractor(llm=model, tokenizer=CharacterTokenizer(), max_token_limit=4000)],
            query_distribution=[(SingleHopSpecificQuerySynthesizer(llm=model), 1.0)],
            run_config=RunConfig(max_workers=1, timeout=args.timeout, max_retries=2, seed=args.seed),
        )

    raw_samples = testset.to_list()
    write_json(run_dir / "ragas_testset.json", raw_samples)
    cases = draft_cases(raw_samples, documents)
    write_json(run_dir / "test_cases.json", {**source, "cases": cases})
    summary = {"requested": args.size, "generated": len(raw_samples), "drafts": len(cases), "reviewed": 0}
    for case in cases:
        print(f"{case['id']} | PDF pages {case['evidence_pages']} | {case['question']} | Draft answer: {case['reference']}")
    write_json(run_dir / "summary.json", summary)
    print(f"Summary: {summary}. Review the draft questions, answers, and evidence before using the test set.")
    return int(len(cases) != args.size)


def main():
    parser = script_parser(__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF_DIR / "Book 4 - Harry Potter and the Goblet of Fire.pdf")
    parser.add_argument("--pages", type=page_range, default=(6, 12), help="Inclusive PDF page range, such as 6-12.")
    parser.add_argument("--size", type=positive_int, default=4, help="Number of draft question/answer pairs.")
    parser.add_argument("--seed", type=positive_int, default=7)
    return run_logged("generate_testset", parser.parse_args(), generate)


if __name__ == "__main__":
    raise SystemExit(main())
