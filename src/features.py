"""Shared feature helpers: activity transfer rate, chunked Tanimoto similarity,
and stratified few-shot selection. Imported by the evaluation engine."""
import numpy as np


def _tanimoto_chunk(A, B, chunk_size=512):
    """Row-wise Tanimoto similarity of binary fingerprint matrices A and B."""
    n = A.shape[0]
    sum_B = B.sum(axis=1)
    sims = np.zeros((n, B.shape[0]), dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        Ac = A[start:end]
        sA = Ac.sum(axis=1)
        AB = Ac @ B.T
        denom = sA[:, None] + sum_B[None, :] - AB
        denom = np.maximum(denom, 1e-8)
        sims[start:end] = AB / denom
    return sims


def compute_transfer_rate(X_test, X_train, y_train, test_ids, train_ids, k=10):
    """Mean activity of k neighbours excluding the query compound."""
    test_ids, train_ids, y_train = map(np.asarray, (test_ids, train_ids, y_train))
    if len(test_ids) != len(X_test) or len(train_ids) != len(X_train) or len(y_train) != len(X_train):
        raise ValueError("transfer length mismatch")
    if k < 1:
        raise ValueError("k must be positive")
    rates = np.empty(len(X_test), dtype=np.float32)
    for start in range(0, len(X_test), 512):
        sims = _tanimoto_chunk(X_test[start:start+512], X_train)
        for offset, row in enumerate(sims):
            i = start + offset
            row[train_ids == test_ids[i]] = -np.inf
            if np.isfinite(row).sum() < k:
                raise ValueError(f"query {i}: fewer than {k} eligible neighbours")
            cutoff = np.partition(row, len(row)-k)[len(row)-k]
            high = np.flatnonzero(row > cutoff)
            ties = np.flatnonzero(row == cutoff)[:k-len(high)]
            rates[i] = y_train[np.r_[high, ties]].mean()
    return rates


def activity_transfer_block(X_train, X_test, y_train, train_ids, test_ids, k=10):
    a = compute_transfer_rate(X_train, X_train, y_train, train_ids, train_ids, k)
    b = compute_transfer_rate(X_test, X_train, y_train, test_ids, train_ids, k)
    return a.reshape(-1, 1), b.reshape(-1, 1)


def select_stratified(test_idx, k, rng, pred_probs):
    """Sample exactly k rows across five probability intervals."""
    if not 0 < k <= len(test_idx):
        raise ValueError("Invalid shot count")
    bins = np.digitize(pred_probs, np.linspace(0, 1, 6)[1:-1])
    counts = np.bincount(bins, minlength=5)
    quota = np.minimum(counts, np.maximum(1, k * counts // len(test_idx)))
    while quota.sum() > k:
        quota[np.argmax(quota)] -= 1
    while quota.sum() < k:
        quota[np.argmax(counts - quota)] += 1
    selected = np.concatenate([
        rng.choice(test_idx[bins == b], int(n), replace=False)
        for b, n in enumerate(quota) if n
    ])
    if len(selected) != k or len(np.unique(selected)) != k:
        raise ValueError("Invalid shot selection")
    return selected
