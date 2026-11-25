# Frozen evaluation sets

Both sets are hand-written and are never used for training, generator design, or prompt tuning.
Training generators drop any row with >90% string similarity to either set.

| File | Cases | Frozen | sha256 |
|---|---|---|---|
| eval/testset.jsonl (Test Set 1) | 101 | 2026-11-25, before any training data existed | `28735972865afa36cb6c2c1ca955359cdfa3c2239c9cdc21324812ab9697c4ab` |
| eval/testset_v2.jsonl (Test Set 2, blind) | 102 | 2026-11-25, after v1 results but BEFORE the v2 generator rules were written | `b5fd78263964b83b61470279be28207c323cd9900c1ec9723be0e82aa0518c23` |

Verify: `shasum -a 256 eval/testset*.jsonl`
