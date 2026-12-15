# Split leakage checks

Manifest hash `a975fb2a612c719f`, test zone **Z4**, development zones Z1, Z2, Z3, Z5, Z6.

The near-duplicate row compares test-zone image embeddings against the development
zones'. That is the only check here that reads anything belonging to the test zone,
and it reads pixels, never ratings: the sealed quantity is the test zone's labels.

| check | result | detail |
|---|---|---|
| No location appears in more than one split | PASS | 0 locations straddle |
| Image ids are unique | PASS | 0 duplicate ids |
| Test zone is not among the development zones | PASS | - |
| LOZO folds cover the development zones exactly | PASS | - |
| No test-development pair with embedding cosine > 0.985 | PASS | 0 test-dev pairs with cosine > 0.985; max 0.957 |

**All checks pass.**
