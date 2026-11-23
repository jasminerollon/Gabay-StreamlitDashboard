import copy

import numpy as np
import torch
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn

from src.features.build_features import CATEGORICAL


class Net(nn.Module):
    def __init__(self, sizes, n_num, hidden, dropout, emb_dim):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(n, min(emb_dim, n)) for n in sizes])
        d = sum(min(emb_dim, n) for n in sizes) + n_num
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, 4)

    def forward(self, cat, num):
        z = [e(cat[:, i]) for i, e in enumerate(self.emb)]
        return self.out(self.body(torch.cat(z + [num], dim=1)))


class MLP:
    """Feed-forward network with embeddings for the categorical columns."""

    def __init__(self, hidden=(256, 128, 64), dropout=0.2, lr=1e-3, weight_decay=1e-5, emb_dim=8,
                 batch_size=1024, max_epochs=40, patience=5, seed=0):
        self.hidden, self.dropout, self.lr, self.weight_decay = hidden, dropout, lr, weight_decay
        self.emb_dim, self.batch_size, self.max_epochs = emb_dim, batch_size, max_epochs
        self.patience, self.seed = patience, seed

    def _tensors(self, X):
        cat = np.column_stack([X[c].cat.codes.to_numpy() for c in self.cat_cols])
        num = (X[self.num_cols].to_numpy("float32") - self.mu) / self.sd
        return torch.as_tensor(cat, dtype=torch.long), torch.as_tensor(num, dtype=torch.float32)

    def fit(self, X, y, sample_weight, eval_set):
        torch.manual_seed(self.seed)
        Xv, yv = eval_set
        self.cat_cols = [c for c in X.columns if c in CATEGORICAL]
        self.num_cols = [c for c in X.columns if c not in CATEGORICAL]
        num = X[self.num_cols].to_numpy("float32")
        self.mu, self.sd = num.mean(axis=0), num.std(axis=0) + 1e-6
        cat, num = self._tensors(X)
        cat_v, num_v = self._tensors(Xv)
        y_t = torch.as_tensor(np.asarray(y), dtype=torch.long)
        w_t = torch.as_tensor(sample_weight, dtype=torch.float32)
        y_v = torch.as_tensor(np.asarray(yv), dtype=torch.long)
        w_v = torch.as_tensor(compute_sample_weight("balanced", np.asarray(yv)), dtype=torch.float32)

        sizes = [len(X[c].cat.categories) for c in self.cat_cols]
        self.net = Net(sizes, num.shape[1], self.hidden, self.dropout, self.emb_dim)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        best, best_state, stale = np.inf, None, 0
        for _ in range(self.max_epochs):
            self.net.train()
            order = torch.randperm(len(y_t))
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss = (loss_fn(self.net(cat[b], num[b]), y_t[b]) * w_t[b]).mean()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val = (loss_fn(self.net(cat_v, num_v), y_v) * w_v).mean().item()
            if val < best - 1e-4:
                best, best_state, stale = val, copy.deepcopy(self.net.state_dict()), 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        cat, num = self._tensors(X)
        self.net.eval()
        with torch.no_grad():
            parts = [torch.softmax(self.net(cat[i:i + 8192], num[i:i + 8192]), dim=1)
                     for i in range(0, len(cat), 8192)]
        return torch.cat(parts).numpy()


def mlp(**params):
    return MLP(**params)