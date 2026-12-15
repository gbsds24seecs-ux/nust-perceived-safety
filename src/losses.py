"""Losses (T06).

Squared EMD (Hou, Yu & Samaras 2016, "Squared Earth Mover's Distance-based loss"):
for two distributions p, q over the ordered ratings 1..K with CDFs P, Q,

    sqEMD(p, q) = (1/K) * sum_{k=1..K} (P_k - Q_k)^2

Why it fits a 1-5 rating: the earth mover's distance on an ordered line is the sum of
|P_k - Q_k| (proved by tests/test_losses.py against a brute-force transport LP), so a
prediction that puts mass on 4 when the raters said 5 costs less than one that says 1.
Cross-entropy ignores that order: every wrong class costs the same. Squaring keeps the
loss smooth at zero, which trains better than the absolute value.

All functions take model logits (N, K), target distributions (N, K) and an optional
mask (N,) that is 1 where the target is valid (>= 10 ratings from that group).
"""
import torch
import torch.nn.functional as F

RATINGS = torch.arange(1, 6, dtype=torch.float32)


def _masked_mean(per_item, mask):
    if mask is None:
        return per_item.mean()
    mask = mask.to(per_item.dtype)
    return (per_item * mask).sum() / mask.sum().clamp_min(1.0)


def sq_emd_dist(p, q):
    """Per-item squared EMD between probability rows p and q (N, K)."""
    return ((torch.cumsum(p, -1) - torch.cumsum(q, -1)) ** 2).mean(-1)


def emd1_dist(p, q):
    """Per-item EMD with ground distance |i-j| (used as an evaluation metric)."""
    return (torch.cumsum(p, -1) - torch.cumsum(q, -1)).abs().sum(-1)


def sq_emd_loss(logits, target, mask=None):
    return _masked_mean(sq_emd_dist(F.softmax(logits, -1), target), mask)


def soft_ce_loss(logits, target, mask=None):
    """Cross-entropy against the soft target distribution (ablation A2)."""
    return _masked_mean(-(target * F.log_softmax(logits, -1)).sum(-1), mask)


def mse_mean_loss(pred_mean, target_mean, mask=None):
    """Squared error on the mean rating (single-score baseline C2)."""
    return _masked_mean((pred_mean - target_mean) ** 2, mask)


def expected_rating(probs):
    return probs @ RATINGS.to(probs)
