"""Finds the spikes of a cluster that probably do not belong to it. Works on waveforms from any number of channels.

    from spike_cleaning import suspicion, looks_like_two_cells

    score = suspicion(own, other)                  # waveforms: spikes x channels x samples
    remove = score > 0.9                           # the most suspicious 10 %

The scores run from 0 to 1 and are ranks within the cluster: they say which spikes to look at first, not how many are
wrong. How much to remove is the user's choice.

Modes
    limits      upper and lower limits around the median waveform, near the peak and trough (the idea of gebaSpike)
    neighbors   is the spike closer to spikes of other clusters than to its own?
    standard    limits and neighbors together
    trained     a model of which spikes an expert removed by hand (155 tetrode clusters from mouse MEC, 48 kHz)
    combined    the average of limits, neighbors and trained (the default)

Needs numpy and scipy.
"""
import os

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.stats import rankdata

MODES = ('combined', 'trained', 'standard', 'neighbors', 'limits')
MAX_SAMPLE = 15000     # spikes used on each side of the neighbor comparison
MAX_CHANNELS = 8       # the largest channels that the neighbor comparison uses
MERGE_VALLEY = 0.9     # see looks_like_two_cells

_model = None


# ------------------------------------------------------------------ helpers

def _rank(x, rng):
    """Ranks from 0 to 1, ties in random order."""
    return rankdata(x + 1e-9 * rng.random(len(x)) * (np.std(x) + 1e-9)) / len(x)


def _spread(x, floor):
    return np.maximum(1.4826 * np.median(np.abs(x - np.median(x, 0)), 0), floor)


def _step(own):
    """The smallest meaningful difference: 1 for the whole numbers of an Axona file, else 1 % of the waveform."""
    if np.issubdtype(own.dtype, np.integer) or (np.abs(own[:200]) == np.round(own[:200])).all():
        return 1.
    m = np.median(own, 0)
    return max(np.ptp(m, axis=1).max() / 100., 1e-12)


def largest_channels(own, n):
    """The n channels on which the cluster is largest, largest first."""
    return np.argsort(-np.median(np.ptp(own, axis=2), 0), kind='stable')[:n]


def pc_space(w, n=3):
    """The first principal components of each channel, each scaled to a spread of 1."""
    F = []
    for c in range(w.shape[1]):
        x = w[:, c] - w[:, c].mean(0)
        F.append(x @ np.linalg.eigh(x.T @ x)[1][:, -n:])
    F = np.hstack(F).astype(float)
    return F / np.maximum(F.std(0), 1e-9)


def quality_space(w):
    """Energy, and first principal component of the energy-normalized waveform, of each channel
    (Schmitzer-Torbert et al. 2005). Used for isolation distance and L-ratio."""
    E = np.sqrt((w.astype(float) ** 2).mean(2))
    F = [E]
    for c in range(w.shape[1]):
        x = w[:, c] / np.maximum(E[:, c:c + 1], 1e-6)
        x = x - x.mean(0)
        F.append((x @ np.linalg.eigh(x.T @ x)[1][:, -1])[:, None])
    return np.hstack(F).astype(float)


# ------------------------------------------------------------------ the separate scores

def limit_score(W, step=1.):
    """How far a spike leaves the median waveform, in units of spread, near the peak and trough of the large channels.
    Works for spikes that go up (Axona) and down (most probes)."""
    M = np.median(W, 0)
    S = np.maximum(1.4826 * np.median(np.abs(W - M), 0), 3. * step)
    big = np.unravel_index(np.abs(M).argmax(), M.shape)
    if M[big] < 0:
        M, W = -M, -W
    pk = M.max(1)
    mask = np.zeros(M.shape, bool)
    after = 10 if M.shape[1] > 20 else 0
    for c in (np.where(pk >= .5 * pk.max())[0] if pk.max() > 0 else range(len(pk))):
        for s in (int(M[c].argmax()), int(M[c][after:].argmin()) + after):
            mask[c, max(0, s - 4):s + 5] = True
    return np.abs((W - M) / S)[:, mask].max(1)


def distance_score(A):
    """Mahalanobis distance to the middle of the cluster, estimated from its inner 75 %."""
    mu, C = np.median(A, 0), np.atleast_2d(np.cov(A.T))
    for _ in range(4):
        d = A - mu
        m = np.einsum('ij,jk,ik->i', d, np.linalg.pinv(C), d)
        k = m <= np.quantile(m, .75)
        mu, C = A[k].mean(0), np.atleast_2d(np.cov(A[k].T))
    d = A - mu
    return np.einsum('ij,jk,ik->i', d, np.linalg.pinv(C), d)


def neighbor_score(own, other, rng, k=15):
    """Distance to the nearest spikes of the own cluster, compared with those of all the others."""
    a = own if len(own) <= MAX_SAMPLE else own[rng.choice(len(own), MAX_SAMPLE, False)]
    b = other if len(other) <= MAX_SAMPLE else other[rng.choice(len(other), MAX_SAMPLE, False)]
    if len(b) < k or len(a) <= k:
        return np.zeros(len(own))
    return np.log(cKDTree(a).query(own, k + 1)[0][:, -1] + 1e-6) - np.log(cKDTree(b).query(own, k)[0][:, -1] + 1e-6)


def _load_model():
    """Reads trained_on_hand_cuts.txt: a starting value, then one decision tree per line. A token that starts with a
    letter asks a question (a = first feature, ... s = 19th feature; 'c.315' = is the third feature at most 0.315?) and
    is followed by the branch for yes and the branch for no. A bare number is what the branch adds to the sum."""
    with open(os.path.join(os.path.dirname(__file__), 'trained_on_hand_cuts.txt')) as f:
        lines = f.read().split('\n')
    nodes, starts = [], []

    def build(tokens):
        token, i = next(tokens), len(nodes)
        nodes.append(None)
        if token[0].isalpha():
            nodes[i] = [ord(token[0]) - ord('a'), float(token[1:]), 0., False, build(tokens), build(tokens)]
        else:
            nodes[i] = [0, 0., float(token), True, 0, 0]
        return i

    for line in lines[1:]:
        if line.strip():
            starts.append(build(iter(line.split())))
    feature, threshold, value, leaf, left, right = (np.array(x) for x in zip(*nodes))
    return float(lines[0]), starts, feature, threshold, value, leaf, left, right


def _trained_logit(X):
    """The trained model: a sum of small decision trees."""
    global _model
    if _model is None:
        _model = _load_model()
    base, starts, feature, threshold, value, leaf, left, right = _model
    out, rows = np.full(len(X), base), np.arange(len(X))
    for start in starts:
        i = np.full(len(X), start)
        while not leaf[i].all():
            a = ~leaf[i]
            j = i[a]
            i[a] = np.where(X[rows[a], feature[j]] <= threshold[j], left[j], right[j])
        out += value[i]
    return out


def trained_features(W, limits, distance, neighbors, rng, step=1.):
    """What the trained model sees of each spike: its size on the four largest channels, relative to the cluster."""
    if W.shape[1] < 4:
        raise ValueError('The trained model needs waveforms on at least 4 channels.')
    size = np.ptp(W, axis=2).astype(float)
    ch = np.argsort(-np.median(size, 0), kind='stable')[:4]
    size, peak, trough = size[:, ch], W[:, ch].max(2).astype(float), W[:, ch].min(2).astype(float)
    if np.median(peak[:, 0]) < -np.median(trough[:, 0]):       # spikes that go down: turn them over
        peak, trough = -trough, -peak
    z = lambda x: (x - np.median(x, 0)) / _spread(x, step)
    far = lambda x: _rank(distance_score(x + 1e-3 * step * rng.standard_normal(x.shape)), rng)[:, None]
    zs, zp = z(size), z(peak)
    X = np.hstack([zs, zp, z(trough), np.abs(zs).max(1)[:, None], np.abs(zp).max(1)[:, None], far(size), far(peak),
                   _rank(limits, rng)[:, None], _rank(distance, rng)[:, None], _rank(neighbors, rng)[:, None]])
    return np.clip(X, -20, 20)


# ------------------------------------------------------------------ the two functions to use

def suspicion(own, other, mode='combined', rng=None, spaces=None):
    """How suspicious each spike of a cluster is, as a rank from 0 to 1.

    own, other: waveforms of the cluster and of the other clusters nearby (spikes x channels x samples)
    spaces: optional, (pc_space of own, of other, quality_space of own), if they were computed for the whole recording
    """
    if mode not in MODES:
        raise ValueError('mode must be one of ' + ', '.join(MODES))
    rng = np.random.default_rng(0) if rng is None else rng
    step = _step(own)
    if mode in ('combined', 'trained') and own.shape[1] < 4:
        mode = 'standard'
    if spaces is None:
        ch = largest_channels(own, MAX_CHANNELS)
        P = pc_space(np.concatenate([own[:, ch], other[:, ch]]))
        F = quality_space(np.concatenate([own[:, ch[:4]], other[:, ch[:4]]]))
        spaces = P[:len(own)], P[len(own):], F[:len(own)]
    if mode == 'limits':
        return _rank(limit_score(own, step), rng)
    near = neighbor_score(spaces[0], spaces[1], rng)
    if mode == 'neighbors':
        return _rank(near, rng)
    limits = limit_score(own, step)
    if mode == 'standard':
        a, b = _rank(limits, rng), _rank(near, rng)
        return _rank(np.maximum(a, b) + 1e-3 * (a + b), rng)
    trained = _trained_logit(trained_features(own, limits, distance_score(spaces[2]), near, rng, step))
    if mode == 'trained':
        return _rank(trained, rng)
    return _rank(_rank(limits, rng) + _rank(near, rng) + _rank(trained, rng), rng)


def looks_like_two_cells(W, rng=None):
    """Returns (flag, valley). The cluster is split in two on one half of its spikes, and the dip between the two parts
    is measured on the other half, so that chance dips of small clusters do not count. valley: 1 = one lump, 0 = two
    lumps far apart. In tests on tetrode clusters that an expert kept as one cell it flagged about 1 in 50; of pairs
    of cells that were joined on purpose it found about two thirds."""
    rng = np.random.default_rng(0) if rng is None else rng
    A = W.reshape(len(W), -1).astype(float)
    A = A - A.mean(0)
    s = A[rng.choice(len(A), min(4000, len(A)), False)]
    if A.shape[1] <= 400:
        V = np.linalg.eigh(s.T @ s)[1][:, -6:]
    else:
        V = np.linalg.svd(s, full_matrices=False)[2][:6][::-1].T
    X = A @ V
    p = rng.permutation(len(X))[:12000]
    halves, found = (p[::2], p[1::2]), []
    for a, b in (halves, halves[::-1]):
        best = None
        for seed in range(5):
            for Y in (X[a][:, -2:], X[a][:, -4:], X[a] / np.maximum(X[a].std(0), 1e-9)):
                l = kmeans2(Y, 2, minit='++', seed=seed, iter=40)[1]
                u, v = X[a][l == 0], X[a][l == 1]
                if min(len(u), len(v)) < max(.05 * len(a), 10):
                    continue
                w = np.linalg.pinv((np.cov(u.T) + np.cov(v.T)) / 2) @ (u.mean(0) - v.mean(0))
                lo, hi = sorted((np.median(u @ w), np.median(v @ w)))
                dip = _valley(X[a] @ w, lo, hi)
                if best is None or dip < best[0]:
                    best = dip, w, lo, hi
        found.append(1. if best is None else _valley(X[b] @ best[1], best[2], best[3]))
    valley = float(np.mean(found))
    return valley < MERGE_VALLEY, valley


def _valley(y, lo, hi):
    if hi <= lo:
        return 1.
    g = np.linspace(lo - .5 * (hi - lo), hi + .5 * (hi - lo), 81)
    h = gaussian_filter1d(np.histogram(y, g)[0].astype(float), max(2., 14 * (len(y) / 1000) ** -.2 / 3))
    c = (g[1:] + g[:-1]) / 2
    j = np.where((c >= lo) & (c <= hi))[0]
    v = j[h[j].argmin()]
    return h[v] / max(min(h[:v + 1].max(), h[v:].max()), 1e-9)
