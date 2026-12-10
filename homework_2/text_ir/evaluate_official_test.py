"""Evaluate the validation-selected EmbeddingGemma configuration on BEIR SciFact test."""
import csv
import json
import io
import zipfile
from urllib.request import urlopen
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from text_ir.data import read_dataset
from text_ir.evaluate import ranking_metrics
from text_ir.model import select_device

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/scifact'
SPLITS = ROOT / 'text_ir/splits.json'
OUTPUT = ROOT / 'results/scifact-official-test.csv'
REVISION = '57c266a740f537b4dc058e1b0cda161fd15afa75'

def main():
    documents, splits = read_dataset(DATA, SPLITS)
    with (DATA / 'queries.jsonl').open() as stream:
        queries = {row['_id']: row['text'] for row in map(json.loads, stream)}
    test_qrels = DATA / 'qrels/test.tsv'
    if not test_qrels.exists():
        url = 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip'
        with urlopen(url, timeout=90) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        test_qrels.parent.mkdir(parents=True, exist_ok=True)
        test_qrels.write_bytes(archive.read('scifact/qrels/test.tsv'))
    positives = {}
    with test_qrels.open(newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if float(row['score']) > 0:
                positives.setdefault(row['query-id'], set()).add(row['corpus-id'])
    if not positives or any(qid not in queries or not ids <= documents.keys() for qid, ids in positives.items()):
        raise ValueError('Missing test queries or relevant corpus documents')
    seen = {qid for split in splits.values() for qid in split}
    if seen & positives.keys():
        raise ValueError('Official test query IDs overlap the train/validation split')
    norm = lambda s: ' '.join(s.casefold().split())
    seen_texts = {norm(row['text']) for split in splits.values() for row in split.values()}
    overlap = sum(norm(queries[qid]) in seen_texts for qid in positives)
    doc_ids, query_ids = sorted(documents), sorted(positives)
    print(f'{len(doc_ids)} documents; {len(query_ids)} test queries; {overlap} exact normalized query-text overlaps with train/validation', flush=True)
    model = SentenceTransformer('google/embeddinggemma-300m', revision=REVISION,
        cache_folder=str(ROOT / '.cache/models'), device=str(select_device()),
        model_kwargs={'dtype': torch.float32})
    doc_vectors = model.encode([documents[i] for i in doc_ids], prompt='title: none | text: ',
        batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    query_vectors = model.encode([queries[i] for i in query_ids], prompt='task: search result | query: ',
        batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    scores = query_vectors @ doc_vectors.T
    top = np.argsort(-scores, axis=1, kind='stable')[:, :10]
    rows = [ranking_metrics([doc_ids[i] for i in indices], positives[qid])
        for qid, indices in zip(query_ids, top)]
    metrics = {metric: float(np.mean([row[metric] for row in rows]))
        for metric in ('nDCG@10', 'Recall@10', 'MRR@10')}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['Method', *metrics])
        writer.writeheader()
        writer.writerow({'Method': 'EmbeddingGemma', **metrics})
    print('Official test:', metrics, flush=True)

if __name__ == '__main__':
    main()
