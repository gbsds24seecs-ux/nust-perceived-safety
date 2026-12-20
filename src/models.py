"""Baselines C0-C2, the proposed model C3 and its ablation variants (T13, T14, T16).

Every model has fit(train: Data) and predict(data: Data) -> Pred, where Pred holds, for
each group (women, men), a predicted mean rating and, for distribution models, a
predicted distribution over 1..5. Single-score models give both groups the same output,
so their predicted women-men gap is 0 by construction: that is the point of comparison.

  C0  mean rating by day/night in the training zones (per group)            no learning
  C1  linear regression of each group's mean on photo brightness            1 feature
  C2  frozen CLIP embedding -> MLP -> one mean score (MSE on all raters)    single score
  C3  frozen CLIP embedding -> shared trunk -> shared 5-way head + one residual head per
      group, logits_g = shared(h) + residual_g(h); loss = sum_g sqEMD(p_g, target_g)
      + lambda * sum_g ||W_residual_g||^2. lambda is partial pooling: large lambda forces
      both groups to share one distribution, lambda = 0 lets them differ freely.
  A1  C3 without group conditioning (one head on the all-rater distribution)
  A2  C3 with soft-label cross-entropy instead of squared EMD
  A3  C3 with fully independent per-group networks (no sharing)
  A4  C3 on DINOv2 embeddings (chosen by the harness, not here)
  A5  C3 with the last CLIP transformer block, final norm and projection fine-tuned
      (Amendment 5): the head is first trained on the frozen embedding exactly as C3, then
      block and head are trained together for a few epochs at a small learning rate
  A6  C3 trained on its training images plus 10 augmented copies of each (Amendment 2)
  F1  C3 anchored on the training-fold day/night distribution of each group (C0): the
      network learns only a residual on the anchor's log-probabilities (Amendment 5)
"""
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses import expected_rating, mse_mean_loss, soft_ce_loss, sq_emd_loss

GROUPS = ["women", "men"]
R = np.arange(1, 6)

# Auxiliary inputs keyed by image id, loaded by the harness when a configuration needs them:
#   AUX["aug"]    = (ids, X) augmented CLIP embeddings of development images (A6)
#   AUX["tokens"] = (ids, T) CLIP tokens before the last transformer block (A5)
AUX = {}


@dataclass
class Data:
    ids: np.ndarray
    X: np.ndarray                 # embeddings (N, D)
    bright: np.ndarray            # (N,)
    night: np.ndarray             # (N,) 0/1
    P: dict                       # group -> (N, 5) observed distribution (nan where no ratings)
    valid: dict                   # group -> (N,) bool, >= 10 ratings
    mean: dict                    # group -> (N,) observed mean
    loc: np.ndarray = None        # location ids (for the bootstrap)
    zone: np.ndarray = None

    def subset(self, idx):
        idx = np.asarray(idx)
        return Data(self.ids[idx], self.X[idx], self.bright[idx], self.night[idx],
                    {g: v[idx] for g, v in self.P.items()}, {g: v[idx] for g, v in self.valid.items()},
                    {g: v[idx] for g, v in self.mean.items()},
                    None if self.loc is None else self.loc[idx], None if self.zone is None else self.zone[idx])


@dataclass
class Pred:
    mean: dict                    # group -> (N,)
    dist: dict = field(default_factory=dict)   # group -> (N, 5); empty for mean-only models


class C0DayNight:
    name, kind = "C0", "mean"

    def fit(self, d, **_):
        self.tab = {}
        for g in GROUPS:
            for n in (0, 1):
                m = d.valid[g] & (d.night == n)
                self.tab[g, n] = (d.mean[g][m].mean(), np.nanmean(d.P[g][m], 0))
        return self

    def predict(self, d):
        mean = {g: np.array([self.tab[g, int(n)][0] for n in d.night]) for g in GROUPS}
        dist = {g: np.stack([self.tab[g, int(n)][1] for n in d.night]) for g in GROUPS}
        return Pred(mean, dist)


class C1Brightness:
    name, kind = "C1", "mean"

    def fit(self, d, **_):
        self.coef = {g: np.polyfit(d.bright[d.valid[g]], d.mean[g][d.valid[g]], 1) for g in GROUPS}
        return self

    def predict(self, d):
        return Pred({g: np.clip(np.polyval(self.coef[g], d.bright), 1, 5) for g in GROUPS})


class _Torch:
    """Shared training loop: full-batch Adam, inputs standardised on the training set only."""
    hidden, dropout, lr, wd, epochs = 128, 0.2, 1e-3, 1e-4, 300

    def _prep(self, X, fit=False):
        if fit:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)

    def _trunk(self, d_in):
        return nn.Sequential(nn.Linear(d_in, self.hidden), nn.GELU(), nn.Dropout(self.dropout))

    def fit(self, d, seed=0, **hp):
        for k, v in hp.items():
            setattr(self, k, v)
        torch.manual_seed(seed); np.random.seed(seed)
        X = self._prep(d.X, fit=True)
        self.build(X.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        tgt = {g: torch.tensor(np.nan_to_num(d.P[g]), dtype=torch.float32) for g in GROUPS + ["all"] if g in d.P}
        msk = {g: torch.tensor(d.valid[g], dtype=torch.float32) for g in d.valid}
        mean = {g: torch.tensor(np.nan_to_num(d.mean[g]), dtype=torch.float32) for g in d.mean}
        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = self.loss(X, tgt, msk, mean)
            loss.backward(); opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, d):
        return self.forward_pred(self._prep(d.X))


class C2SingleScore(_Torch):
    name, kind = "C2", "mean"

    def build(self, d_in):
        self.net = nn.Sequential(self._trunk(d_in), nn.Linear(self.hidden, 1))

    def loss(self, X, tgt, msk, mean):
        return mse_mean_loss(self.net(X).squeeze(-1) + 3.0, mean["all"], msk["all"])

    def forward_pred(self, X):
        m = (self.net(X).squeeze(-1) + 3.0).clamp(1, 5).numpy()
        return Pred({g: m for g in GROUPS})


class _GroupNet(nn.Module):
    def __init__(self, trunk, hidden, independent=False, trunks=None):
        super().__init__()
        self.independent = independent
        if independent:
            self.trunks = nn.ModuleDict(trunks)
            self.heads = nn.ModuleDict({g: nn.Linear(hidden, 5) for g in GROUPS})
        else:
            self.trunk = trunk
            self.shared = nn.Linear(hidden, 5)
            self.resid = nn.ModuleDict({g: nn.Linear(hidden, 5) for g in GROUPS})
            for g in GROUPS:                       # residuals start at zero: groups begin identical
                nn.init.zeros_(self.resid[g].weight); nn.init.zeros_(self.resid[g].bias)

    def forward(self, X):
        if self.independent:
            return {g: self.heads[g](self.trunks[g](X)) for g in GROUPS}
        h = self.trunk(X)
        s = self.shared(h)
        return {g: s + self.resid[g](h) for g in GROUPS}


class C3GroupResidual(_Torch):
    """The proposed model. loss_fn = 'sqemd' (C3) or 'ce' (A2); independent=True gives A3."""
    name, kind = "C3", "dist"
    lam, loss_fn, independent = 0.01, "sqemd", False

    def build(self, d_in):
        if self.independent:
            self.net = _GroupNet(None, self.hidden, True, {g: self._trunk(d_in) for g in GROUPS})
        else:
            self.net = _GroupNet(self._trunk(d_in), self.hidden)

    def loss(self, X, tgt, msk, mean):
        out = self.net(X)
        f = sq_emd_loss if self.loss_fn == "sqemd" else soft_ce_loss
        L = sum(f(out[g], tgt[g], msk[g]) for g in GROUPS)
        if not self.independent and self.lam > 0:
            L = L + self.lam * sum(self.net.resid[g].weight.pow(2).sum() for g in GROUPS)
        return L

    def forward_pred(self, X):
        out = self.net(X)
        dist = {g: F.softmax(out[g], -1) for g in GROUPS}
        return Pred({g: expected_rating(p).numpy() for g, p in dist.items()},
                    {g: p.numpy() for g, p in dist.items()})


class A1NoGroup(_Torch):
    name, kind = "A1", "dist"

    def build(self, d_in):
        self.net = nn.Sequential(self._trunk(d_in), nn.Linear(self.hidden, 5))

    def loss(self, X, tgt, msk, mean):
        return sq_emd_loss(self.net(X), tgt["all"], msk["all"])

    def forward_pred(self, X):
        p = F.softmax(self.net(X), -1)
        m = expected_rating(p).numpy()
        return Pred({g: m for g in GROUPS}, {g: p.numpy() for g in GROUPS})


class A6Augmented(C3GroupResidual):
    """C3 plus training-only augmentation. Copies inherit their original's targets; they are
    added only to the training set, never to validation or test predictions."""
    name = "A6"

    def fit(self, d, seed=0, **hp):
        ids, Xa = AUX["aug"]
        rows = [np.where(ids == i)[0] for i in d.ids]
        src = np.concatenate([np.full(len(r), n) for n, r in enumerate(rows)])
        if len(src) == 0:
            raise RuntimeError("A6 found no augmented copies for its training images")
        big = d.subset(np.concatenate([np.arange(len(d.ids)), src]))
        big.X = np.concatenate([d.X, Xa[np.concatenate(rows)]])
        return super().fit(big, seed=seed, **hp)


class _AnchoredNet(nn.Module):
    """F1: logits_g = log(anchor_g) + shared(h) + residual_g(h), shared head zero-initialised,
    so training starts exactly at C0 and the network can only move away from it."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        nn.init.zeros_(base.shared.weight); nn.init.zeros_(base.shared.bias)
        self.anchor = None                      # dict group -> (N, 5) log-probabilities

    def forward(self, X):
        out = self.base(X)
        return {g: self.anchor[g] + out[g] for g in GROUPS}


class F1Anchored(C3GroupResidual):
    name = "F1"

    def build(self, d_in):
        super().build(d_in)
        self.net = _AnchoredNet(self.net)
        self.net.resid = self.net.base.resid     # the lambda penalty reaches the residual heads

    def _anchor(self, night):
        return {g: torch.tensor(np.log(np.stack([self.tab[g, int(n)] for n in night]) + 1e-4),
                                dtype=torch.float32) for g in GROUPS}

    def fit(self, d, seed=0, **hp):
        self.tab = {}
        for g in GROUPS:
            for n in (0, 1):
                m = d.valid[g] & (d.night == n)
                self.tab[g, n] = np.nanmean(d.P[g][m], 0)
        self._train_anchor = self._anchor(d.night)
        return super().fit(d, seed=seed, **hp)

    def loss(self, X, tgt, msk, mean):
        self.net.anchor = self._train_anchor
        return super().loss(X, tgt, msk, mean)

    @torch.no_grad()
    def predict(self, d):
        self.net.anchor = self._anchor(d.night)
        return self.forward_pred(self._prep(d.X))


class _FineTuneNet(nn.Module):
    """Last CLIP block + final norm + projection, then the C3 head on the standardised,
    L2-normalised embedding (the same input C3 sees when nothing is fine-tuned)."""

    def __init__(self, block, ln_post, proj, head, mu, sd, pool):
        super().__init__()
        self.block, self.ln_post, self.proj, self.head = block, ln_post, proj, head
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.pool = pool

    def embed(self, T):
        x = self.block(T)
        pooled = self.ln_post(self.pool(x))
        f = pooled @ self.proj
        f = f / f.norm(dim=-1, keepdim=True)
        return (f - self.mu) / self.sd

    def forward(self, T):
        return self.head(self.embed(T))


class A5FineTune(C3GroupResidual):
    name = "A5"
    ft_epochs, ft_batch, ft_lr_block, ft_lr_head = 8, 32, 1e-5, 1e-3

    def _tokens(self, ids):
        tid, T = AUX["tokens"]
        pos = {k: i for i, k in enumerate(tid)}
        return torch.tensor(T[[pos[i] for i in ids]].astype(np.float32))

    def fit(self, d, seed=0, **hp):
        import copy
        import open_clip
        super().fit(d, seed=seed, **hp)                     # stage 1: C3 head on frozen CLIP
        if not hasattr(A5FineTune, "_clip"):
            A5FineTune._clip = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")[0].visual.eval()
        v = A5FineTune._clip
        assert v.attn_pool is None and not v.final_ln_after_pool
        self.ft = _FineTuneNet(copy.deepcopy(v.transformer.resblocks[-1]), copy.deepcopy(v.ln_post),
                               nn.Parameter(v.proj.detach().clone()), self.net, self.mu, self.sd,
                               lambda x: x[:, 0])
        T = self._tokens(d.ids)
        tgt = {g: torch.tensor(np.nan_to_num(d.P[g]), dtype=torch.float32) for g in GROUPS}
        msk = {g: torch.tensor(d.valid[g], dtype=torch.float32) for g in GROUPS}
        enc = list(self.ft.block.parameters()) + list(self.ft.ln_post.parameters()) + [self.ft.proj]
        opt = torch.optim.AdamW([{"params": enc, "lr": self.ft_lr_block},
                                 {"params": self.net.parameters(), "lr": self.ft_lr_head}], weight_decay=self.wd)
        g_ = torch.Generator().manual_seed(seed)
        self.ft.train()
        for _ in range(self.ft_epochs):                     # stage 2: block and head together
            for b in torch.randperm(len(T), generator=g_).split(self.ft_batch):
                opt.zero_grad()
                L = self.loss(self.ft.embed(T[b]), {g: tgt[g][b] for g in GROUPS},
                              {g: msk[g][b] for g in GROUPS}, None)
                L.backward(); opt.step()
        self.ft.eval()
        return self

    @torch.no_grad()
    def predict(self, d):
        return self.forward_pred(self.ft.embed(self._tokens(d.ids)))


def make(config: str):
    """Config name -> (model factory, embedding key, tunable hyper-parameter grid)."""
    lam_grid = [0.0, 0.001, 0.01, 0.1, 1.0]
    table = {
        "C0": (C0DayNight, "clip", {}),
        "C1": (C1Brightness, "clip", {}),
        "C2": (C2SingleScore, "clip", {}),
        "C3": (C3GroupResidual, "clip", {"lam": lam_grid}),
        "A1": (A1NoGroup, "clip", {}),
        "A2": (lambda: _named(C3GroupResidual(), "A2", loss_fn="ce"), "clip", {"lam": lam_grid}),
        "A3": (lambda: _named(C3GroupResidual(), "A3", independent=True), "clip", {}),
        "A4": (lambda: _named(C3GroupResidual(), "A4"), "dino", {"lam": lam_grid}),
        "A5": (A5FineTune, "clip", {"lam": lam_grid}),
        "A6": (A6Augmented, "clip", {"lam": lam_grid}),
        "F1": (F1Anchored, "clip", {"lam": lam_grid}),
    }
    return table[config]


def _named(m, name, **attrs):
    m.name = name
    for k, v in attrs.items():
        setattr(m, k, v)
    return m
