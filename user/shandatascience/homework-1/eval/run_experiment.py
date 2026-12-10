"""Run a single controlled retrieval configuration using the starter evaluator."""
import argparse
import json
import sys
from pathlib import Path

from clef_rag.index import Index
from clef_rag.models import LocalModels
from clef_rag.retrieve import Retriever
import clef_rag.evaluate as evaluation

p = argparse.ArgumentParser()
p.add_argument('--questions', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--index-dir', type=Path, default=Path('index'))
p.add_argument('--lexical-weight', type=float, required=True)
p.add_argument('--no-introductions', action='store_true')
p.add_argument('--intro-last', action='store_true')
a = p.parse_args()
if a.no_introductions and a.intro_last:
    p.error('--no-introductions and --intro-last cannot be combined')
if not 0 <= a.lexical_weight <= 1:
    p.error('--lexical-weight must be between 0 and 1')
weights = (1 - a.lexical_weight, a.lexical_weight)
# Change retrieval only for this evaluation process, not the default ask path.
evaluation.Retriever = lambda index, models: Retriever(index, models, weights=weights, introductions=not a.no_introductions, intro_last=a.intro_last)
with Index(a.index_dir) as index:
    result = evaluation.evaluate(index, LocalModels(), a.questions, a.output, retrieval_only=True)
result['experiment'] = {'semantic_weight': weights[0], 'lexical_weight': weights[1], 'introductions': not a.no_introductions, 'intro_last': a.intro_last, 'question_file': str(a.questions), 'command': sys.argv, 'note': 'Same index, model, corpus, and question set across arms.'}
a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(result['summary'], indent=2))
