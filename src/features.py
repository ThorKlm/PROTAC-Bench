"""Shared feature helpers: warhead transfer rate, chunked Tanimoto similarity,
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


def compute_transfer_rate(X_test, X_train, y_train, k=10):
    """Mean training label over each test row's k nearest training compounds."""
    sims = _tanimoto_chunk(X_test, X_train)
    if k < sims.shape[1]:
        topk_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
    else:
        topk_idx = np.tile(np.arange(sims.shape[1]), (sims.shape[0], 1))
    rates = np.zeros(X_test.shape[0], dtype=np.float32)
    for i in range(X_test.shape[0]):
        rates[i] = y_train[topk_idx[i]].mean()
    return rates


def warhead_transfer_block(X_train, X_test, y_train, k=10):
    """Warhead transfer-rate columns for the train and test fingerprint blocks."""
    a = compute_transfer_rate(X_train, X_train, y_train, k=k)
    b = compute_transfer_rate(X_test, X_train, y_train, k=k)
    return a.reshape(-1, 1), b.reshape(-1, 1)


def select_stratified(test_idx, y_test, k, rng, pred_probs):
    """Select k shots by binning on predicted probability quintiles and
    sampling proportionally to bin occupancy."""
    n_bins = 5
    bins = np.digitize(pred_probs, np.linspace(0, 1, n_bins + 1)[1:-1])

    bin_counts = np.bincount(bins, minlength=n_bins)
    samples_per_bin = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        if bin_counts[b] > 0:
            samples_per_bin[b] = max(1, int(k * bin_counts[b] / len(test_idx)))

    total = samples_per_bin.sum()
    while total < k:
        biggest = np.argmax(bin_counts - samples_per_bin)
        samples_per_bin[biggest] += 1
        total += 1
    while total > k:
        biggest = np.argmax(samples_per_bin)
        samples_per_bin[biggest] -= 1
        total -= 1

    selected = []
    for b in range(n_bins):
        bin_idx = test_idx[bins == b]
        n_sample = min(samples_per_bin[b], len(bin_idx))
        if n_sample > 0 and len(bin_idx) > 0:
            selected.extend(rng.choice(bin_idx, n_sample, replace=False))

    if len(selected) < k:
        remaining_pool = np.setdiff1d(test_idx, selected)
        if len(remaining_pool) > 0:
            extra = rng.choice(remaining_pool,
                               min(k - len(selected), len(remaining_pool)),
                               replace=False)
            selected.extend(extra)

    return np.array(selected[:k])
