"""Compare matching scored queries via a paired, two-sided sign-permutation test."""
import argparse
import json
import random

p = argparse.ArgumentParser()
p.add_argument('baseline')
p.add_argument('candidate')
p.add_argument('--samples', type=int, default=100000)
p.add_argument('--seed', type=int, default=42)
a = p.parse_args()

def scored(path):
    data = json.load(open(path))
    rows = {}
    for x in data['results']:
        if 'retrieval_metrics' in x:
            rows[x['id']] = x['retrieval_metrics']['6']['ndcg']
    return rows

left, right = scored(a.baseline), scored(a.candidate)
if set(left) != set(right) or not left:
    raise SystemExit('Scored question IDs differ or no questions were scored.')
deltas = [right[k] - left[k] for k in sorted(left)]
observed = sum(deltas) / len(deltas)
rng = random.Random(a.seed)
more_extreme = sum(abs(sum(d * rng.choice((-1, 1)) for d in deltas) / len(deltas)) >= abs(observed) - 1e-12 for _ in range(a.samples))
print(json.dumps({'n': len(deltas), 'mean_delta_ndcg_at_6': observed,
                  'wins': sum(d > 1e-12 for d in deltas),
                  'losses': sum(d < -1e-12 for d in deltas),
                  'ties': sum(abs(d) <= 1e-12 for d in deltas),
                  'permutation_p_two_sided': (more_extreme + 1) / (a.samples + 1),
                  'samples': a.samples, 'seed': a.seed}, indent=2))
