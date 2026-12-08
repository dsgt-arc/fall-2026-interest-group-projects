import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ingest_plus as ip
from clef_rag.ingest import chunks_for_page
from clef_rag.models import EMBED_INPUT_BYTES
from clef_rag.retrieve import source_record

DOC = {
    "id": "paper1",
    "title": "TeamX at BioASQ 2026: Retrieval for biomedical QA",
    "track": "BioASQ: Biomedical QA",
    "url": "https://example.org/paper1.pdf",
    "filename": "paper1.pdf",
    "proceedings_pages": "1-10",
}
BODY = " ".join(f"Sentence {i} explains sparse retrieval and reranking." for i in range(60))
PAGES = [
    {
        "page": 1,
        "text": "TeamX at BioASQ 2026\nAbstract\n" + "We study ﬁne-grained retrieval. " * 8 + "\n"
        "Keywords\nretrieval, QA\n1. Introduction\n" + BODY + "\n"
        "CLEF 2026 Working Notes, 21–24 September 2026, Jena, Germany\n"
        "*Corresponding author.\n/envel⌢pe-⌢pen team@example.org (A. Author)\n"
        "©2026 Copyright for this paper by its authors. Use permitted under Creative Commons "
        "License Attribution 4.0 International (CC BY 4.0).",
    },
    {"page": 2, "text": "2. Method\n2.1. Sparse Retrieval\n" + BODY + "\nReferences\n[1] A. Smith, Retrieval, 2020.\n"},
    {
        "page": 3,
        "text": "[2] B. Jones, Ranking things, in: Proc. 2021.\nA. Prompt Templates\n"
        + "The prompt used for the reranker is shown here. " * 6,
    },
]


def test_starter_variant_reproduces_starter_chunks():
    text = PAGES[1]["text"]
    mine = [(c.id, c.page_content) for c in ip.document_chunks(DOC, [PAGES[1]], ip.VARIANTS["starter"])]
    theirs = [
        (c.id, c.page_content)
        for c in chunks_for_page(DOC, 2, ip.starter_page_text(text))
    ]
    assert mine == theirs


def test_headings():
    assert ip.heading("1. Introduction") == (1, "Introduction")
    assert ip.heading("3.2. Data Collection") == (2, "Data Collection")
    assert ip.heading("References") == (1, "References")
    assert ip.heading("Declaration on Generative AI") == (1, "Declaration on Generative AI")
    # Not headings: sentences, table rows, reference entries, letter headings outside refs.
    assert ip.heading("1. We fine-tune the model for three epochs.") is None
    assert ip.heading("2 Baseline 0.81 0.77") is None
    assert ip.heading("[3] A. Smith, B. Jones, Title, 2024.") is None
    assert ip.heading("A. Prompt Templates") is None
    assert ip.heading("A. Prompt Templates", in_refs=True) == (1, "Appendix A: Prompt Templates")
    assert ip.heading("A. Nentidis, G. Katsimpras, A. Krithara,", in_refs=True) is None


def test_boilerplate_removed_and_text_normalized():
    chunks = list(ip.document_chunks(DOC, PAGES, ip.VARIANTS["clean"]))
    text = " ".join(source_record(c)["text"] for c in chunks)
    assert "Copyright" not in text and "Jena" not in text and "@" not in text
    assert "Corresponding author" not in text
    assert "fine-grained" in text  # ligature normalized


def test_references_dropped_but_appendix_kept():
    full = list(ip.document_chunks(DOC, PAGES, ip.VARIANTS["full"]))
    text = " ".join(source_record(c)["text"] for c in full)
    assert "B. Jones" not in text and "A. Smith" not in text
    assert "The prompt used for the reranker" in text
    sections = {c.metadata["section"] for c in full}
    assert "Method > Sparse Retrieval" in sections
    assert "Appendix A: Prompt Templates" in sections
    assert all(c.metadata["page"] in (1, 2, 3) for c in full)


def test_section_header_and_offsets():
    for variant in ("full", "full_small"):
        chunks = list(ip.document_chunks(DOC, PAGES, ip.VARIANTS[variant]))
        assert chunks
        for chunk in chunks:
            first_line = chunk.page_content.split("\n", 1)[0]
            assert first_line.startswith("title: TeamX at BioASQ 2026")
            assert "Section: " in first_line
            assert len(chunk.page_content.encode()) <= EMBED_INPUT_BYTES
        # Offsets are page coordinates over the "\n\n"-joined section blocks.
        for page, blocks in ip.page_blocks(PAGES, ip.VARIANTS[variant]):
            page_text = "\n\n".join(body for _, body in ip.merge_small(blocks))
            for chunk in (c for c in chunks if c.metadata["page"] == page):
                record = source_record(chunk)
                assert page_text[record["start_char"] : record["end_char"]] == record["text"]


def test_opening_passage_keeps_title_with_abstract():
    chunks = list(ip.document_chunks(DOC, PAGES, ip.VARIANTS["full"]))
    opening = min(chunks, key=lambda c: (c.metadata["page"], c.metadata["start_char"]))
    text = source_record(opening)["text"]
    assert text.startswith("TeamX at BioASQ 2026 Abstract We study fine-grained retrieval.")
    assert opening.metadata["section"] == "Abstract"


def test_merge_small_keeps_all_text():
    blocks = [("A", "x" * 50), ("B", "y" * 500), ("C", "z" * 20)]
    merged = ip.merge_small(blocks)
    assert [name for name, _ in merged] == ["B"]
    assert merged[0][1].replace(" ", "") == "x" * 50 + "y" * 500 + "z" * 20


def test_numbered_appendix_after_references_is_kept():
    pages = [
        {"page": 1, "text": "Abstract\n" + BODY + "\n6. Conclusion\n" + BODY + "\nReferences\n[1] A. Smith, Retrieval, 2020.\n"},
        {"page": 2, "text": "[2] B. Jones, Ranking, 2021.\n3. Springer Nature\n8. Appendix\n8.2. String Detector Details\n" + BODY},
    ]
    chunks = list(ip.document_chunks(DOC, pages, ip.VARIANTS["full"]))
    text = " ".join(source_record(c)["text"] for c in chunks)
    assert "B. Jones" not in text and "Springer Nature" not in text
    assert "8.2. String Detector Details" in text
    assert "Appendix > String Detector Details" in {c.metadata["section"] for c in chunks}
