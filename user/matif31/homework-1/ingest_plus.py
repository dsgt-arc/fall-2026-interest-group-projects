"""Structure-aware ingestion for the CLEF RAG starter (homework 1, matif31).

The starter's ``clef_rag.ingest`` flattens every PDF page into one line of text
before splitting it. This module keeps the same LangChain + Chroma index format
(so ``clef-rag search/ask/evaluate --index-dir ...`` work unchanged) but changes
what goes into the index:

1. ``clean``     remove CEUR template boilerplate (copyright notice, venue line,
                 corresponding-author / e-mail / ORCID footnotes) and NFKC-normalize
                 ligatures and math-italic letters (``ﬁ`` -> ``fi``, ``𝑖`` -> ``i``).
2. ``no_refs``   drop bibliography text. About 20% of extracted characters are
                 reference lists, which match many queries on title words alone.
                 Text after the bibliography (appendices, acknowledgements) is kept.
3. ``sections``  track the section hierarchy across pages, split within sections
                 instead of across them, and add the section path to the header
                 that is embedded with every passage
                 (``title: ... | text: Track: ... Section: Methodology > Dataset``).
4. chunk size is configurable (the starter uses 1,400 bytes with 250 overlap).

Pages are still the unit of provenance: every passage belongs to exactly one PDF
page, so page-level citations and the starter's page-level metrics are unchanged.

Run from the repository root:

    uv run --project homework_1/clef-rag python user/matif31/homework-1/ingest_plus.py \
        --variant full --data-dir homework_1/clef-rag/data \
        --index-dir homework_1/clef-rag/index/full
"""

import argparse
import hashlib
import json
import logging
import re
import sqlite3
import sys
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from clef_rag.catalog import read_catalog
from clef_rag.config import EMBED_MODEL, RagError
from clef_rag.index import (
    COLLECTION,
    INDEX_SCHEMA_VERSION,
    cached_embeddings,
    chroma_client,
)
from clef_rag.ingest import SCHEMA, build_lock, content_hash
from clef_rag.models import EMBED_INPUT_BYTES, LocalModels
from langchain_chroma import Chroma
from langchain_classic.storage import LocalFileStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

RAW_EXTRACTION_VERSION = "langchain-pypdf-raw-lines-v1"


@dataclass(frozen=True)
class Variant:
    name: str
    clean: bool = False
    no_refs: bool = False
    sections: bool = False
    chunk_bytes: int = 1400
    overlap_bytes: int = 250


VARIANTS = {
    v.name: v
    for v in (
        # Re-implements the starter exactly (used to validate this module).
        Variant("starter"),
        Variant("clean", clean=True),
        Variant("clean_norefs", clean=True, no_refs=True),
        Variant("full", clean=True, no_refs=True, sections=True),
        Variant(
            "full_small",
            clean=True,
            no_refs=True,
            sections=True,
            chunk_bytes=900,
            overlap_bytes=150,
        ),
    )
}

# ---------------------------------------------------------------------------
# Line classification
# ---------------------------------------------------------------------------

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
BOILERPLATE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^©\s*\d{4}\s*Copyright for this paper",
        r"Use permitted under Creative Commons License",
        r"^CLEF\s*\d{4}\s*Working Notes,.*(September|Jena)",
        r"^Conference and Labs of the Evaluation Forum",
        r"^CEUR Workshop Proceedings",
        r"ceur-ws\.org\s*ISSN",
        r"^ISSN\s*1613-0073",
        r"^[*∗†‡§]*\s*Corresponding authors?\.?$",
        r"^[*∗†‡§]*\s*These authors contributed equally",
        r"^[*∗†‡§]+$",
        r"/envel",  # e-mail footnote glyph emitted by pypdf
        r"/orcid",
        r"orcid\.org/",
        r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b",  # bare ORCID iDs
        r"^\(?[\w.+-]+@[\w-]+(\.[\w-]+)+\)?[;,]?(\s*\(.*\))?$",  # e-mail-only lines
    )
]
UNNUMBERED_HEADINGS = {
    "abstract": "Abstract",
    "keywords": "Keywords",
    "references": "References",
    "bibliography": "References",
    "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
    "acknowledgment": "Acknowledgments",
    "acknowledgement": "Acknowledgments",
    "declaration on generative ai": "Declaration on Generative AI",
    "appendix": "Appendix",
    "appendices": "Appendix",
    "online resources": "Online Resources",
}
# "3. Methodology", "3.1. Data Collection" (CEUR template numbering).
NUMBERED_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.\s+([A-Z][^\n]{1,90})$")
# "A. Prompt templates", "Appendix B: Extra results" (only used after references).
LETTER_HEADING = re.compile(
    r"^(?:(?:Appendix|APPENDIX)\s+)?([A-H](?:\.\d{1,2})*)[.:]\s+([A-Z][^\n]{1,80})$"
)


def clean_line(line, variant):
    line = CONTROL.sub("", line)
    if variant.clean:
        line = unicodedata.normalize("NFKC", line)
    return line.strip()


def is_boilerplate(line):
    return any(pattern.search(line) for pattern in BOILERPLATE)


def heading(line, in_refs=False, last_top=0):
    """Return (depth, title) for a section heading line, else None.

    Inside the bibliography, a numbered heading only counts if its top-level number
    is larger than the last section number before the bibliography (numbered
    appendices such as "8.2. Detector Details" after "6. Conclusion").
    """
    key = line.casefold().rstrip(":").strip()
    if key in UNNUMBERED_HEADINGS:
        return 1, UNNUMBERED_HEADINGS[key]
    if key.startswith(("appendix ", "appendices ")) and len(line) < 90:
        return 1, line
    if len(line) > 100 or line.endswith((".", ",", ";", ":")) or "," in line:
        return None
    match = NUMBERED_HEADING.match(line)
    if match and (not in_refs or int(match.group(1).split(".")[0]) > last_top):
        number, title = match.groups()
        words = title.split()
        letters = sum(c.isalpha() for c in title)
        if (
            len(words) <= 12
            and letters >= 0.6 * len(title.replace(" ", ""))
            and int(number.split(".")[0]) <= 20
        ):
            return number.count(".") + 1, title
    if in_refs:
        match = LETTER_HEADING.match(line)
        if match and len(match.group(2).split()) <= 10 and " et al" not in line:
            return 1, f"Appendix {match.group(1)}: {match.group(2)}"
    return None


# ---------------------------------------------------------------------------
# Extraction: keep raw page text with line breaks (cached once for all variants)
# ---------------------------------------------------------------------------


def extract_raw(path):
    pages, warnings, error = [], [], ""
    try:
        for document in PyPDFLoader(
            str(path), mode="page", extract_images=False
        ).lazy_load():
            pages.append(
                {"page": document.metadata["page"] + 1, "text": document.page_content}
            )
    except Exception as exc:  # noqa: BLE001 - keep readable pages, like the starter
        error = str(exc)
        warnings.append(f"PDF loading stopped after {len(pages)} pages: {exc}")
    return {"pages": pages, "warnings": warnings, "error": error}


def starter_page_text(raw):
    """The starter's normalization (clef_rag.ingest.extract_pdf), applied to raw text."""
    text = CONTROL.sub("", raw)
    text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def page_warnings(raw_pages):
    return [
        f"PDF page {p['page']}: little or no extractable text"
        for p in raw_pages
        if len(starter_page_text(p["text"])) < 80
    ]


# ---------------------------------------------------------------------------
# Page -> blocks (one block per section fragment on a page)
# ---------------------------------------------------------------------------


def page_blocks(raw_pages, variant):
    """Yield (page, [(section_path, text), ...]) for every page of one document.

    Section state carries across pages. Dropped lines (boilerplate, bibliography)
    are removed before splitting, so they are neither embedded nor BM25-indexed.
    """
    stack = []  # [(depth, title)]
    section = "Title and authors"
    in_refs = False
    last_top = 0  # top-level number of the last numbered heading
    for page in raw_pages:
        text = CONTROL.sub("", page["text"])
        text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", text)
        blocks, current = [], []
        for raw_line in text.split("\n"):
            line = clean_line(raw_line, variant)
            if not line:
                continue
            if variant.clean and is_boilerplate(line):
                continue
            found = (
                heading(line, in_refs, last_top)
                if (variant.sections or variant.no_refs)
                else None
            )
            if found:
                depth, title = found
                number = NUMBERED_HEADING.match(line)
                if number:
                    top = int(number.group(1).split(".")[0])
                    if in_refs:
                        in_refs = False  # numbered appendix after the bibliography
                    last_top = max(last_top, top)
                if title == "References":
                    in_refs = variant.no_refs
                elif in_refs and (
                    title in UNNUMBERED_HEADINGS.values()
                    or title.casefold().startswith("appendix")
                ):
                    in_refs = False
                if in_refs and title != "References":
                    continue
                if title == "Abstract" and section == "Title and authors":
                    # Keep title, authors and abstract together: the starter's retriever
                    # always shows a paper's opening passage, so it should hold the abstract.
                    section = "Abstract"
                    stack = [(1, "Abstract")]
                    current.append(line)
                    continue
                if current:
                    blocks.append((section, current))
                current = []
                stack = [(d, t) for d, t in stack if d < depth] + [(depth, title)]
                section = " > ".join(t for _, t in stack)
                if in_refs:
                    continue  # do not even keep the "References" heading line
            if in_refs:
                continue
            current.append(line)
        if current:
            blocks.append((section, current))
        joined = [(name, re.sub(r"\s+", " ", " ".join(lines)).strip()) for name, lines in blocks]
        yield page["page"], [(name, body) for name, body in joined if body]


def merge_small(blocks, minimum=200):
    """Attach fragments shorter than ``minimum`` bytes to a neighbour on the same page."""
    merged = []
    pending = None
    for name, body in blocks:
        if pending is not None:
            body = pending[1] + " " + body
            pending = None
        if len(body.encode()) < minimum:
            pending = (name, body)
            continue
        merged.append((name, body))
    if pending is not None:
        if merged:
            name, body = merged[-1]
            merged[-1] = (name, body + " " + pending[1])
        else:
            merged.append(pending)
    return merged


# ---------------------------------------------------------------------------
# Splitting into passages
# ---------------------------------------------------------------------------


def make_splitter(capacity, variant):
    return RecursiveCharacterTextSplitter(
        chunk_size=capacity,
        chunk_overlap=min(variant.overlap_bytes, capacity // 5),
        length_function=lambda value: len(value.encode("utf-8")),
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )


def header(doc, section=None):
    if section:
        section = section[:120]
        return f"title: {doc['title']} | text: Track: {doc['track']}. Section: {section}\n"
    return f"title: {doc['title']} | text: Track: {doc['track']}\n"


def passage(doc, page, start, text, prefix, section=None):
    key = content_hash(f"{doc['id']}:{page}:{start}:{text}")
    metadata = {
        "chunk_id": key,
        "document_id": doc["id"],
        "page": page,
        "start_char": start,
        "end_char": start + len(text),
        "title": doc["title"],
        "track": doc["track"],
        "url": doc["url"],
        "filename": doc["filename"],
        "proceedings_pages": doc["proceedings_pages"],
    }
    if section:
        metadata["section"] = section
    return Document(id=key, page_content=prefix + text, metadata=metadata)


def capacity_for(prefix, variant, doc):
    capacity = min(variant.chunk_bytes, EMBED_INPUT_BYTES - len(prefix.encode("utf-8")))
    if capacity < 80:
        raise RagError(f"Catalog title/track is too long to embed: {doc['id']}")
    return capacity


def document_chunks(doc, raw_pages, variant):
    if variant.name == "starter":
        # Byte-for-byte the starter's chunks, as a check that this module is faithful.
        for page in raw_pages:
            text = starter_page_text(page["text"])
            prefix = header(doc)
            splitter = make_splitter(capacity_for(prefix, variant, doc), variant)
            for chunk in splitter.create_documents([text]):
                yield passage(doc, page["page"], chunk.metadata["start_index"], chunk.page_content, prefix)
        return
    for page, blocks in page_blocks(raw_pages, variant):
        if not variant.sections:
            # Same page-level splitting as the starter, on cleaned text.
            text = " ".join(body for _, body in blocks)
            prefix = header(doc)
            splitter = make_splitter(capacity_for(prefix, variant, doc), variant)
            for chunk in splitter.create_documents([text]):
                yield passage(doc, page, chunk.metadata["start_index"], chunk.page_content, prefix)
            continue
        offset = 0
        for section, body in merge_small(blocks):
            prefix = header(doc, section)
            splitter = make_splitter(capacity_for(prefix, variant, doc), variant)
            for chunk in splitter.create_documents([body]):
                start = offset + chunk.metadata["start_index"]
                yield passage(doc, page, start, chunk.page_content, prefix, section)
            offset += len(body) + 2  # blocks are joined by "\n\n" in page coordinates


# ---------------------------------------------------------------------------
# Index build (same layout and manifest as clef_rag.ingest, plus the variant)
# ---------------------------------------------------------------------------


def ingest(
    data_dir,
    index_dir,
    models,
    variant,
    *,
    html_file=None,
    raw_cache_dir=None,
    shared_embedding_cache=None,
    batch_size=64,
    progress=print,
):
    if not data_dir.is_dir():
        raise RagError(f"PDF directory does not exist: {data_dir}")
    index_dir.mkdir(parents=True, exist_ok=True)
    if shared_embedding_cache:
        # Passages with identical text are embedded once across all variants.
        link = index_dir / "embedding-cache"
        shared_embedding_cache.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(shared_embedding_cache.resolve(), target_is_directory=True)
    with build_lock(index_dir):
        return _ingest(
            data_dir, index_dir, models, variant, html_file,
            raw_cache_dir or index_dir / "raw-extraction-cache", batch_size, progress,
        )


def _ingest(data_dir, index_dir, models, variant, html_file, raw_cache_dir, batch_size, progress):
    started = time.perf_counter()
    digest = models.digest(EMBED_MODEL)
    documents, snapshot = read_catalog(index_dir, html_file, False)
    generation = f"build-{uuid.uuid4().hex}"
    build_dir = index_dir / generation
    build_dir.mkdir()
    raw_cache = LocalFileStore(raw_cache_dir)
    embeddings = cached_embeddings(index_dir, models)
    namespace = f"embeddinggemma-v2-{digest}-"

    def cached_count():
        return sum(
            1
            for key in LocalFileStore(index_dir / "embedding-cache").yield_keys()
            if key.startswith(namespace)
        )

    before = cached_count()
    client = chroma_client(build_dir / "chroma")
    store = Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=embeddings,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    db = sqlite3.connect(build_dir / "catalog.sqlite")
    try:
        db.executescript(SCHEMA)
        extracted = reused = chunks_total = 0
        for number, doc in enumerate(documents, 1):
            path = data_dir / doc["filename"]
            exists = path.is_file()
            file_hash, status = "", "missing"
            raw = {"pages": [], "warnings": [], "error": ""}
            if exists:
                with path.open("rb") as stream:
                    file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                key = content_hash(RAW_EXTRACTION_VERSION + file_hash)
                cached = raw_cache.mget([key])[0]
                if cached:
                    raw = json.loads(cached)
                    reused += 1
                else:
                    raw = extract_raw(path)
                    if not raw["error"]:
                        raw_cache.mset([(key, json.dumps(raw).encode())])
                    extracted += 1
                status = "error" if raw["error"] else "no_text"
            warnings = raw["warnings"] + page_warnings(raw["pages"])
            chunks = list(document_chunks(doc, raw["pages"], variant))
            if chunks:
                status = "partial" if warnings else "indexed"
            db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    doc["id"], doc["title"],
                    json.dumps(doc["authors"], ensure_ascii=False),
                    doc["author_search"], doc["track"], doc["url"], doc["filename"],
                    doc["kind"], doc["proceedings_pages"], int(exists), file_hash,
                    status, raw["error"], len(raw["pages"]), json.dumps(warnings),
                ),
            )
            for offset in range(0, len(chunks), batch_size):
                store.add_documents(chunks[offset : offset + batch_size])
            chunks_total += len(chunks)
            db.commit()
            progress(
                f"[{number}/{len(documents)}] {doc['id']}: {status}, {len(chunks)} passages; {chunks_total} total"
            )
        if not chunks_total:
            raise RagError("No passages were extracted; the previous index was preserved.")
        after = cached_count()
        collection = client.get_collection(COLLECTION, embedding_function=None)
        if collection.count() != chunks_total:
            raise RagError("Chroma passage count differs from ingestion.")
        manifest = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "generation": generation,
            "created_at": datetime.now(UTC).isoformat(),
            "catalog_snapshot": str(snapshot.resolve()),
            "data_dir": str(data_dir.resolve()),
            "embedding_model": EMBED_MODEL,
            "embedding_digest": digest,
            "vector_store": "chromadb",
            "collection": COLLECTION,
            "chunks": chunks_total,
            "documents": len(documents),
            "extraction_version": RAW_EXTRACTION_VERSION,
            "splitter": "RecursiveCharacterTextSplitter",
            "chunk_bytes": variant.chunk_bytes,
            "overlap_bytes": variant.overlap_bytes,
            "variant": asdict(variant),
            "extracted_documents": extracted,
            "reused_extractions": reused,
            "new_embeddings": after - before,
            "ingestion_seconds": round(time.perf_counter() - started, 2),
        }
        (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        pointer = index_dir / "current.tmp"
        pointer.write_text(json.dumps({"generation": generation}) + "\n")
        pointer.replace(index_dir / "current.json")
        return manifest
    finally:
        db.close()
        client.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="full")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--catalog-html", type=Path, help="Saved CEUR catalog HTML (offline)")
    parser.add_argument("--raw-cache-dir", type=Path, help="Shared raw-extraction cache")
    parser.add_argument("--shared-embedding-cache", type=Path, help="Shared embedding cache")
    parser.add_argument("--chunk-bytes", type=int, help="Override the variant's chunk size")
    parser.add_argument("--overlap-bytes", type=int, help="Override the variant's overlap")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    variant = VARIANTS[args.variant]
    if args.chunk_bytes or args.overlap_bytes:
        variant = replace(
            variant,
            name=f"{variant.name}-{args.chunk_bytes or variant.chunk_bytes}",
            chunk_bytes=args.chunk_bytes or variant.chunk_bytes,
            overlap_bytes=args.overlap_bytes or variant.overlap_bytes,
        )
    try:
        manifest = ingest(
            args.data_dir, args.index_dir, LocalModels(), variant,
            html_file=args.catalog_html, raw_cache_dir=args.raw_cache_dir,
            shared_embedding_cache=args.shared_embedding_cache,
            batch_size=args.batch_size,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
    except RagError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
