"""Part II model checks on a tiny random dataset (no network, a few seconds)."""
import numpy as np
import pytest

from src import models as M
from src.models import GROUPS, Data, make


def _toy(n=60, d=16, seed=0):
    rng = np.random.default_rng(seed)
    P, valid, mean = {}, {}, {}
    for g in GROUPS + ["all"]:
        p = rng.dirichlet(np.ones(5), n)
        P[g], valid[g], mean[g] = p, np.ones(n, bool), p @ np.arange(1, 6)
    return Data(np.array([f"i{k}" for k in range(n)]), rng.normal(size=(n, d)).astype(np.float32),
                rng.random(n), (np.arange(n) % 2), P, valid, mean,
                np.array([f"L{k}" for k in range(n)]), np.array(["Z1"] * n))


def test_f1_starts_at_c0():
    """With zero epochs F1 must reproduce the C0 day/night distribution exactly."""
    d = _toy()
    f1 = make("F1")[0]().fit(d, seed=0, epochs=0)
    c0 = make("C0")[0]().fit(d)
    pf, pc = f1.predict(d), c0.predict(d)
    for g in GROUPS:
        assert np.allclose(pf.dist[g], pc.dist[g], atol=1e-3)


def test_f1_penalty_reaches_residual_heads():
    m = make("F1")[0]()
    m.build(16)
    assert m.net.resid is m.net.base.resid


def test_a6_adds_copies_to_training_only():
    d = _toy()
    k = 3
    M.AUX["aug"] = (np.repeat(d.ids, k), np.repeat(d.X, k, 0) + 0.01)
    try:
        m = make("A6")[0]().fit(d, seed=0, epochs=2)
        p = m.predict(d.subset(np.arange(10)))
        assert p.dist["women"].shape == (10, 5)
        M.AUX["aug"] = (np.array(["other"]), d.X[:1])
        with pytest.raises(RuntimeError):
            make("A6")[0]().fit(d, seed=0, epochs=1)
    finally:
        M.AUX.pop("aug", None)


def test_distributions_sum_to_one():
    d = _toy()
    for c in ["C3", "F1"]:
        p = make(c)[0]().fit(d, seed=0, epochs=5).predict(d)
        for g in GROUPS:
            assert np.allclose(p.dist[g].sum(1), 1, atol=1e-5)
