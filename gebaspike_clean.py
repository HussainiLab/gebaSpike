#!/usr/bin/env python3
"""Clean TINT/Axona clusters without a GUI. Prototype.

    gebaspike-clean session.1 session_1.cut [--percent 10] [--mode combined] [--out session_1_cleaned.cut]

For each cluster (cluster 0 is left alone):
  1. blank waveforms and repeat copies of a spike within the cluster go to cluster 0
  2. clusters that look like two cells are flagged and not cut (unless --cut-flagged)
  3. the most suspicious spikes (--percent of the cluster) go to cluster 0. --mode says how they are chosen:
       limits     spikes that leave upper/lower limits near the peak and trough
       neighbors  spikes that sit closer to other clusters than to their own
       trained    like the spikes that an expert removed by hand
       combined   the average of these three
       standard   limits and neighbors together (the only mode of version 1.2)
Writes a new .cut file and a .csv report. Input files are never changed.
Needs numpy and scipy.
"""
import argparse, csv, os, sys
import numpy as np
from scipy.stats import chi2

from spike_cleaning import MODES, looks_like_two_cells, pc_space, quality_space, suspicion

MIN_SPIKES = 300      # smaller clusters are not cut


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


def isolation(A, N):
    d = N - A.mean(0)
    m = np.einsum('ij,jk,ik->i', d, np.linalg.pinv(np.cov(A.T)), d)
    return (np.sort(m)[len(A) - 1] if len(m) >= len(A) else np.nan), chi2.sf(m, A.shape[1]).sum() / len(A)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tetrode')
    ap.add_argument('cut')
    ap.add_argument('--percent', type=float, default=10, help='share of each cluster to remove (default 10)')
    ap.add_argument('--mode', choices=MODES, default='combined', help='how to choose the spikes (default combined)')
    ap.add_argument('--cut-flagged', action='store_true', help='also cut clusters that look like two cells')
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
        two, v = looks_like_two_cells(w[q], rng)
        r['merge_valley'] = round(v, 2)
        if two and not a.cut_flagged:
            r['action'] = 'looks like two cells, not cut: re-split by hand'
            rows.append(r)
            continue
        s = suspicion(w[q], w[o], a.mode, rng, (P[q], P[o], F[q]))
        n = int(round(a.percent / 100 * len(q)))
        order = np.argsort(s)
        keep, drop = q[order[:len(q) - n]], q[order[len(q) - n:]]
        new[drop] = 0
        b, c = isolation(F[q], F[o]), isolation(F[keep], np.vstack([F[o], F[drop]]))
        r.update(removed=n, spikes_out=len(keep), action='cut, but looks like two cells' if two else 'cut', isolation_before=round(b[0], 2), isolation_after=round(c[0], 2),
                 l_ratio_before=round(b[1], 3), l_ratio_after=round(c[1], 3))
        rows.append(r)
    write_cut(out, new, os.path.splitext(os.path.basename(a.cut))[0])
    if not rows:
        sys.exit('No clusters above 0 in this file.')
    with open(report, 'x', newline='') as f:
        wr = csv.DictWriter(f, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print(f'{len(rows)} clusters: {sum(r["removed"] > 0 for r in rows)} cut, '
          f'{sum("two cells" in r["action"] for r in rows)} flagged as possible merges.')
    print('Wrote', out, 'and', report)


if __name__ == '__main__':
    main()
