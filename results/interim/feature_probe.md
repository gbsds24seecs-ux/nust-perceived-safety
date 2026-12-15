# Does CLIP add anything beyond day/night? (interim diagnostic)

Ridge regression, penalty chosen by inner cross-validation, leave-one-zone-out over the development zones. *Within-zone* is the mean Spearman inside each held-out zone, which is what the final single-zone test will measure; *pooled* correlates all held-out predictions at once and is inflated by easy between-zone differences.

| features | women pooled | women within-zone | men pooled | men within-zone |
|---|---|---|---|---|
| day/night indicator only (1 feature) | 0.619 | **0.662** | 0.594 | **0.617** |
| brightness only (1 feature) | 0.666 | **0.483** | 0.629 | **0.452** |
| day/night + brightness (2) | 0.680 | **0.574** | 0.648 | **0.509** |
| CLIP embedding (512) | 0.660 | **0.504** | 0.631 | **0.478** |
| CLIP + day/night + brightness (514) | 0.653 | **0.497** | 0.626 | **0.474** |

Read the within-zone column. A single binary day/night feature beats the 512-dimensional CLIP embedding, and adding CLIP on top of day/night makes it worse rather than better - the signature of overfitting with roughly 400 training images. Ridge-on-CLIP lands close to C3's own within-zone score, so C3 is not mis-trained: the ceiling here belongs to the features, not to the head on top of them.
