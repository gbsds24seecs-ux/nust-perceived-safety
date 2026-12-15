"""The squared-EMD loss is checked three independent ways:
1. the CDF formula equals a brute-force optimal-transport solution (linear program),
2. hand-derived closed-form values,
3. autograd gradients match finite differences, and the loss trains toward the target.
"""
import itertools

import numpy as np
import pytest
import torch
from scipy.optimize import linprog

from src.losses import emd1_dist, sq_emd_dist, sq_emd_loss, soft_ce_loss

K = 5


def brute_force_emd(p, q):
    """Earth mover's distance by solving the transport LP: move mass p -> q at cost |i-j|."""
    cost = np.abs(np.subtract.outer(np.arange(K), np.arange(K))).ravel()
    A_eq, b_eq = [], []
    for i in range(K):          # row sums = p
        row = np.zeros((K, K)); row[i, :] = 1; A_eq.append(row.ravel()); b_eq.append(p[i])
    for j in range(K):          # column sums = q
        col = np.zeros((K, K)); col[:, j] = 1; A_eq.append(col.ravel()); b_eq.append(q[j])
    return linprog(cost, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=(0, None), method="highs").fun


def test_cdf_formula_equals_transport_lp():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, q = rng.dirichlet(np.ones(K)), rng.dirichlet(np.ones(K))
        got = emd1_dist(torch.tensor(p)[None], torch.tensor(q)[None]).item()
        assert got == pytest.approx(brute_force_emd(p, q), abs=1e-7)


def test_hand_derived_values():
    e = torch.eye(K, dtype=torch.float64)
    # point mass at rating i vs rating j: CDFs differ by 1 on |i-j| of the K positions
    for i, j in itertools.product(range(K), range(K)):
        assert sq_emd_dist(e[i:i + 1], e[j:j + 1]).item() == pytest.approx(abs(i - j) / K)
    # uniform vs point mass at 3: CDF of uniform = .2 .4 .6 .8 1, of delta_3 = 0 0 1 1 1
    u = torch.full((1, K), 0.2, dtype=torch.float64)
    expect = (0.2 ** 2 + 0.4 ** 2 + 0.4 ** 2 + 0.2 ** 2) / K
    assert sq_emd_dist(u, e[2:3]).item() == pytest.approx(expect)


def test_order_matters_but_not_for_ce():
    target = torch.tensor([[0, 0, 0, 0, 1.0]])
    near = torch.log(torch.tensor([[1e-4, 1e-4, 1e-4, 1.0, 1e-4]]))   # predicts 4
    far = torch.log(torch.tensor([[1.0, 1e-4, 1e-4, 1e-4, 1e-4]]))    # predicts 1
    assert sq_emd_loss(near, target) < sq_emd_loss(far, target)
    assert soft_ce_loss(near, target).item() == pytest.approx(soft_ce_loss(far, target).item(), rel=1e-3)


def test_properties_and_mask():
    rng = np.random.default_rng(1)
    p = torch.tensor(rng.dirichlet(np.ones(K), 50)); q = torch.tensor(rng.dirichlet(np.ones(K), 50))
    assert torch.allclose(sq_emd_dist(p, q), sq_emd_dist(q, p))
    assert torch.allclose(sq_emd_dist(p, p), torch.zeros(50, dtype=p.dtype))
    logits = torch.randn(4, K); tgt = torch.softmax(torch.randn(4, K), -1)
    m = torch.tensor([1, 0, 1, 0])
    full = sq_emd_dist(torch.softmax(logits, -1), tgt)
    assert sq_emd_loss(logits, tgt, m).item() == pytest.approx(full[[0, 2]].mean().item(), rel=1e-6)


def test_gradcheck_and_training():
    logits = torch.randn(6, K, dtype=torch.float64, requires_grad=True)
    tgt = torch.softmax(torch.randn(6, K, dtype=torch.float64), -1)
    assert torch.autograd.gradcheck(lambda x: sq_emd_loss(x, tgt), (logits,))
    x = torch.zeros(1, K, requires_grad=True); t = torch.tensor([[0.05, 0.1, 0.2, 0.4, 0.25]])
    opt = torch.optim.SGD([x], lr=20.0)
    for _ in range(500):
        opt.zero_grad(); sq_emd_loss(x, t).backward(); opt.step()
    assert torch.allclose(torch.softmax(x, -1), t, atol=2e-2)
