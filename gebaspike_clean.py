#!/usr/bin/env python3
"""Clean TINT/Axona clusters without a GUI. Prototype.

    gebaspike-clean session.1 session_1.cut [--percent 10] [--out session_1_cleaned.cut]

For each cluster (cluster 0 is left alone):
  1. blank waveforms and repeat copies of a spike within the cluster go to cluster 0
  2. clusters that look like two cells are flagged and not cut
  3. the most suspicious spikes (--percent of the cluster) go to cluster 0. A spike is suspicious
     if it leaves the upper/lower limits near the peak and trough, or if it sits closer to
     other clusters' spikes than to its own.
Writes a new .cut file and a .csv report. Input files are never changed.
Needs numpy and scipy.
"""
import argparse, csv, os, sys
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import chi2, rankdata

MIN_SPIKES = 300      # smaller clusters are not cut
MERGE_VALLEY = 0.7    # dip between two halves, as a share of the lower peak; below this = flagged
MAX_SAMPLE = 15000    # spikes used on each side of the neighbour comparison


def read_tetrode(path):
    raw = open(path, 'rb').read()
    i = raw.find(b'data_start')
    if i < 0:
        sys.exit(f'{path}: no data_start found; is this a tetrode file?')
    head = dict(l.split(' ', 1) for l in raw[:i].decode('latin1').splitlines() if ' ' in l)
    n, ns = int(head['num_spikes']), int(head['samples_per_spike'])
    if int(head.get('bytes_per_sample', 1)) != 1:
        sys.exit('Only 1-byte samples are supported.')
    rec = np.dtype([(f'c{k}', [('t', '>u4'), ('w', 'i1', (ns,))]) for k in range(4)])
    r = np.frombuffer(raw[i + 10:][:n * rec.itemsize], dtype=rec)
    if len(r) != n:
        sys.exit(f'{path}: header says {n} spikes, file holds {len(r)}.')
    t = r['c0']['t'] / float(head['timebase'].split()[0])
    rate = float(head['sample_rate'].split()[0])
    return t, np.stack([r[f'c{k}']['w'] for k in range(4)], 1).astype(np.float32), rate


def read_cut(path):
    s = open(path, encoding='latin1').read()
    i = s.find('Exact_cut_for')
    if i < 0:
        sys.exit(f'{path}: no Exact_cut_for line; is this a .cut file?')
    return np.array(s[s.find('\n', i) + 1:].split(), int)


def write_cut(path, cut, base):
    n = int(cut.max()) + 1
    zero = '    0' * 8 + '\n'
    with open(path, 'x') as f:            # 'x': refuses to overwrite
        f.write(f'n_clusters: {n}\nn_channels: 4\nn_params: 2\ntimes_used_in_Vt:' + '    0' * 4 + '\n')
        for k in range(n):
            f.write(f' cluster: {k} center:{zero}               min:{zero}               max:{zero}')
        f.write(f'\nExact_cut_for: {base} spikes: {len(cut)}\n')
        for i in range(0, len(cut), 25):
            f.write(''.join('%3u' % x for x in cut[i:i + 25]) + '\n')


def repeat_copies(t, w, cut, rate):
    """True for a later copy of the same waveform, shifted by a few samples, in the same cluster."""
    dup, ns = np.zeros(len(t), bool), w.shape[2]
    for u in np.unique(cut):
        if u == 0:
            continue
        q = np.where(cut == u)[0]
        q = q[np.argsort(t[q], kind='stable')]
        for j in range(1, 8):
            if len(q) <= j:
                break
            d = t[q[j:]] - t[q[:-j]]
            idx = np.where(d < 0.0008)[0]
            lag = np.rint(d[idx] * rate).astype(int)
            for L in np.unique(lag[lag < ns - 11]):
                i = idx[lag == L]
                same = (np.abs(w[q[i]][:, :, L:] - w[q[i + j]][:, :, :ns - L]) <= 1).mean((1, 2)) > .98
                dup[q[i[same] + j]] = True
    return dup


def limit_score(W):
    """How far a spike leaves median +/- spread near the peak and trough of the large channels."""
    M = np.median(W, 0)
    S = np.maximum(1.4826 * np.median(np.abs(W - M), 0), 3.)
    pk = M.max(1)
    mask = np.zeros(M.shape, bool)
    for c in (np.where(pk >= .5 * pk.max())[0] if pk.max() > 0 else range(4)):
        for s in (int(M[c].argmax()), int(M[c][10:].argmin()) + 10):
            mask[c, max(0, s - 4):s + 5] = True
    return np.abs((W - M) / S)[:, mask].max(1)


def pc_space(w):
    F = []
    for c in range(4):
        x = w[:, c] - w[:, c].mean(0)
        F.append(x @ np.linalg.eigh(x.T @ x)[1][:, -3:])
    F = np.hstack(F).astype(float)
    return F / np.maximum(F.std(0), 1e-9)


def quality_space(w):
    E = np.sqrt((w ** 2).mean(2))
    F = [E]
    for c in range(4):
        x = w[:, c] / np.maximum(E[:, c:c + 1], 1e-6)
        x = x - x.mean(0)
        F.append((x @ np.linalg.eigh(x.T @ x)[1][:, -1])[:, None])
    return np.hstack(F).astype(float)


def neighbour_score(own, other, rng, k=15):
    a = own if len(own) <= MAX_SAMPLE else own[rng.choice(len(own), MAX_SAMPLE, False)]
    b = other if len(other) <= MAX_SAMPLE else other[rng.choice(len(other), MAX_SAMPLE, False)]
    if len(b) < k:
        return np.zeros(len(own))
    return np.log(cKDTree(a).query(own, k + 1)[0][:, -1] + 1e-6) - np.log(cKDTree(b).query(own, k)[0][:, -1] + 1e-6)


def merge_valley(W, rng):
    """1 = one lump; near 0 = two well separated lumps."""
    A = W.reshape(len(W), -1)
    A = A - A.mean(0)
    s = A[rng.choice(len(A), min(4000, len(A)), False)]
    X = A @ np.linalg.eigh(s.T @ s)[1][:, -6:]
    best = 1.
    for seed in range(5):
        for Y in (X[:, -2:], X[:, -4:], X / np.maximum(X.std(0), 1e-9)):
            l = kmeans2(Y, 2, minit='++', seed=seed, iter=40)[1]
            a, b = X[l == 0], X[l == 1]
            if min(len(a), len(b)) < .05 * len(X):
                continue
            y = X @ (np.linalg.pinv((np.cov(a.T) + np.cov(b.T)) / 2) @ (a.mean(0) - b.mean(0)))
            lo, hi = sorted([np.median(y[l == 0]), np.median(y[l == 1])])
            g = np.linspace(lo - .5 * (hi - lo), hi + .5 * (hi - lo), 80)
            h = gaussian_filter(np.histogram(y, g)[0].astype(float), 2)
            c = (g[1:] + g[:-1]) / 2
            j = np.arange(len(h))[np.searchsorted(c, lo):np.searchsorted(c, hi) + 1]
            v = j[h[j].argmin()]
            best = min(best, h[v] / max(min(h[:v + 1].max(), h[v:].max()), 1e-9))
    return best


def isolation(A, N):
    d = N - A.mean(0)
    m = np.einsum('ij,jk,ik->i', d, np.linalg.pinv(np.cov(A.T)), d)
    return (np.sort(m)[len(A) - 1] if len(m) >= len(A) else np.nan), chi2.sf(m, A.shape[1]).sum() / len(A)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tetrode')
    ap.add_argument('cut')
    ap.add_argument('--percent', type=float, default=10, help='share of each cluster to remove (default 10)')
    ap.add_argument('--out', help='new .cut file (default: <cut>_cleaned.cut)')
    a = ap.parse_args()
    if not 0 <= a.percent <= 50:
        sys.exit('--percent must be between 0 and 50.')
    out = a.out or os.path.splitext(a.cut)[0] + '_cleaned.cut'
    report = os.path.splitext(out)[0] + '_report.csv'
    for p in (out, report):
        if os.path.exists(p):
            sys.exit(f'{p} already exists; choose another --out.')
    t, w, rate = read_tetrode(a.tetrode)
    cut = read_cut(a.cut)
    if len(cut) != len(t):
        sys.exit(f'The .cut file has {len(cut)} spikes but the tetrode file has {len(t)}.')
    rng = np.random.default_rng(0)
    new = cut.copy()
    blank = (w == 0).all((1, 2))
    dup = repeat_copies(t, w, cut, rate) & ~blank
    new[blank | dup] = 0
    good = np.where(~blank)[0]
    P, F = np.zeros((len(t), 12)), np.zeros((len(t), 8))
    P[good], F[good] = pc_space(w[good]), quality_space(w[good])
    base, rows = new.copy(), []
    for u in np.unique(cut[cut > 0]):
        q = np.where(base == u)[0]
        r = dict(cluster=u, spikes_in=int((cut == u).sum()), blank=int((blank & (cut == u)).sum()),
                 repeat_copies=int((dup & (cut == u)).sum()), removed=0, spikes_out=len(q), action='', merge_valley='',
                 isolation_before='', isolation_after='', l_ratio_before='', l_ratio_after='')
        if len(q) < MIN_SPIKES:
            r['action'] = 'too few spikes, not cut'
            rows.append(r)
            continue
        # spikes of other clusters, minus any that are copies of this cluster's spikes
        o = np.where((base != u) & ~blank & ~dup)[0]
        ts = np.sort(t[q])
        near = np.searchsorted(ts, t[o])
        gap = np.minimum(np.abs(t[o] - ts[np.clip(near, 0, len(ts) - 1)]), np.abs(t[o] - ts[np.clip(near - 1, 0, len(ts) - 1)]))
        o = o[gap >= 0.0008]
        v = merge_valley(w[q], rng)
        r['merge_valley'] = round(float(v), 2)
        if v < MERGE_VALLEY:
            r['action'] = 'looks like two cells, not cut: re-split by hand'
            rows.append(r)
            continue
        rank = lambda s: rankdata(s) / len(s)
        L, K = rank(limit_score(w[q])), rank(neighbour_score(P[q], P[o], rng))
        s = np.maximum(L, K) + 1e-3 * (L + K) + 1e-9 * rng.random(len(q))
        n = int(round(a.percent / 100 * len(q)))
        order = np.argsort(s)
        keep, drop = q[order[:len(q) - n]], q[order[len(q) - n:]]
        new[drop] = 0
        b, c = isolation(F[q], F[o]), isolation(F[keep], np.vstack([F[o], F[drop]]))
        r.update(removed=n, spikes_out=len(keep), action='cut', isolation_before=round(b[0], 2), isolation_after=round(c[0], 2),
                 l_ratio_before=round(b[1], 3), l_ratio_after=round(c[1], 3))
        rows.append(r)
    write_cut(out, new, os.path.splitext(os.path.basename(a.cut))[0])
    if not rows:
        sys.exit('No clusters above 0 in this file.')
    with open(report, 'x', newline='') as f:
        wr = csv.DictWriter(f, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print(f'{len(rows)} clusters: {sum(r["action"] == "cut" for r in rows)} cut, '
          f'{sum("two cells" in r["action"] for r in rows)} flagged as possible merges.')
    print('Wrote', out, 'and', report)


if __name__ == '__main__':
    main()
