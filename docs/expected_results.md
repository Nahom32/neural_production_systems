# Expected Results

Reference results from the original code (Python 3.6, PyTorch 1.6), copied from `README.md`.
Use them as regression targets after any dependency or code change.

Exact numbers are not expected to match across PyTorch versions, GPUs or seeds. A change
**passes** when the qualitative behaviour (rules fully separating by operation) holds and the
MSE falls inside the ranges below.

## Arithmetic task: training

Run from `synthetic/`:

```
sh runner.sh 3 32 64 3
```

Arguments: `num_rules=3`, `rule_emb_dim=32`, `embed_dim=64`, `seed=3`.

### Rule separation

Each rule should end up used for exactly one operation, with zero counts for the other two.
Reference output (rule id → operation counts):

```
0 : {'addition': 16640, 'subtraction': 0, 'multiplication': 0}
2 : {'addition': 0, 'subtraction': 0, 'multiplication': 16501}
1 : {'addition': 0, 'subtraction': 16856, 'multiplication': 0}
```

Which rule id maps to which operation depends on the seed, so check for a one-to-one mapping
rather than these specific ids.

### Best evaluation MSE

Reference: `best_eval_mse ≈ 0.0005`.

| Seed run | best_eval_mse |
|---|---|
| (1) | 0.0005 |
| (2) | 0.0004 |
| (3) | 0.0006 |

**Pass range:** about 0.0004–0.0006.

## Arithmetic task: evaluation across sequence lengths

Run from `synthetic/` after training with the same arguments (it loads the saved model):

```
sh eval_runner.sh 3 32 64 3
```

Reference output:

| Sequence length | MSE |
|---|---|
| 10 | 0.0003 |
| 20 | 0.0005 |
| 30 | 0.0008 |
| 40 | 0.0014 |
| 50 | 0.0018 |

**Pass:** MSE values close to these, increasing with sequence length.
