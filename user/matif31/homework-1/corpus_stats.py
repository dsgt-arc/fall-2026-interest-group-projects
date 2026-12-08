"""Corpus statistics per ingestion variant: how much text is indexed, how it is cut.

    uv run --project homework_1/clef-rag python user/matif31/homework-1/corpus_stats.py \
        --data-dir homework_1/clef-rag/data \
        --raw-cache-dir homework_1/clef-rag/index/raw-extraction-cache \
        --index-root homework_1/clef-rag/index \
        --output user/matif31/homework-1/results/corpus_stats.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import fmean, median

from clef_rag.ingest import content_hash
from langchain_classic.storage import LocalFileStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_plus as ip


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--raw-cache-dir", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    store = LocalFileStore(args.raw_cache_dir)
    raws = []
    for path in sorted(args.data_dir.glob("*.pdf")):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        cached = store.mget([content_hash(ip.RAW_EXTRACTION_VERSION + digest)])[0]
        raws.append(json.loads(cached) if cached else ip.extract_raw(path))
    starter_chars = sum(len(ip.starter_page_text(p["text"])) for r in raws for p in r["pages"])
    report = {"documents": len(raws), "starter_text_chars": starter_chars, "variants": {}}
    variants = dict(ip.VARIANTS)
    # Size-matched control built with: --variant clean_norefs --chunk-bytes 1100 --overlap-bytes 200
    variants["norefs_1100"] = ip.replace(ip.VARIANTS["clean_norefs"], name="norefs_1100", chunk_bytes=1100, overlap_bytes=200)
    for name, variant in variants.items():
        if name == "starter":
            kept = starter_chars
        else:
            kept = sum(
                len(body)
                for r in raws
                for _, blocks in ip.page_blocks(r["pages"], variant)
                for _, body in blocks
            )
        index_name = "baseline" if name == "starter" else name
        stats = {"text_chars": kept, "text_removed_share": round(1 - kept / starter_chars, 4)}
        current = args.index_root / index_name / "current.json"
        if current.is_file():
            generation = json.loads(current.read_text())["generation"]
            manifest = json.loads((args.index_root / index_name / generation / "manifest.json").read_text())
            stats["passages"] = manifest["chunks"]
            from clef_rag.index import Index

            with Index(args.index_root / index_name) as index:
                texts = [d.page_content.split("\n", 1)[1] for d in index.documents()]
            lengths = [len(t.encode()) for t in texts]
            stats["passage_bytes_mean"] = round(fmean(lengths))
            stats["passage_bytes_median"] = median(lengths)
            stats["passages_under_300_bytes"] = sum(n < 300 for n in lengths)
        report["variants"][name] = stats
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
