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
The report gives isolation distance, L-ratio and the percent of intervals under 2 ms before and after, with removed
spikes counted as noise. The "random" columns are the mean of 10 random cuts of the same size.
To clean many sessions at once, use gebaspike-clean-all.
Needs numpy and scipy.
"""
import argparse, csv, os, re, sys
import numpy as np
from scipy.stats import chi2

from spike_cleaning import MODES, looks_like_two_cells, pc_space, quality_space, suspicion

MIN_SPIKES = 300      # smaller clusters are not cut
COLUMNS = ('cluster', 'action', 'spikes_in', 'blank', 'repeat_copies', 'removed', 'spikes_out',
           'isolation_before', 'isolation_after', 'isolation_random', 'l_ratio_before', 'l_ratio_after', 'l_ratio_random',
           'refractory_before', 'refractory_after', 'refractory_random', 'merge_valley', 'percent', 'mode',
           'spikes_by_session', 'removed_by_session')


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


def refractory(t):
    """Percent of intervals under 2 ms."""
    return 100 * (np.diff(np.sort(t)) < .002).mean() if len(t) > 1 else np.nan


def channel_gains(tetrode):
    """Gains of the four channels from the .set file next to the tetrode file; None if there is none."""
    stem, k = os.path.splitext(tetrode)
    try:
        text = open(stem + '.set', encoding='latin1').read()
        return np.array([float(re.search(rf'^gain_ch_{4 * (int(k[1:]) - 1) + c}\s+(\S+)', text, re.M)[1]) for c in range(4)])
    except (OSError, TypeError, ValueError):
        return None


def read_sessions(tetrodes, cuts):
    """One tetrode over several sessions that were sorted together: times follow each other, 10 s apart."""
    T, W, C, S, start, reference = [], [], [], [], 0, None
    for i, (a, b) in enumerate(zip(tetrodes, cuts)):
        t, w, rate = read_tetrode(a)
        cut = read_cut(b)
        if len(cut) != len(t):
            sys.exit(f'{b} has {len(cut)} spikes but the tetrode file has {len(t)}.')
        if len(tetrodes) > 1:               # the same spike looks larger in a session with a higher gain
            g = channel_gains(a)
            if g is not None and (g > 0).all():
                reference = g if reference is None else reference
                if not np.allclose(g, reference):
                    w = w * (reference / g)[None, :, None].astype(np.float32)
        T.append(t + start)
        W.append(w)
        C.append(cut)
        S.append(np.full(len(t), i))
        start += (t.max() if len(t) else 0) + 10
    return np.concatenate(T), np.concatenate(W), rate, np.concatenate(C), np.concatenate(S)


def clean(tetrode, cut_path, percent=10, mode='combined', cut_flagged=False, only_if_better=False):
    """Clean one tetrode. Returns the new cluster numbers and one report row per cluster. Writes nothing.

    With lists of files, the sessions were sorted together and are cleaned as one; the new cluster numbers then come as
    a list, one array per session.
    """
    several = not isinstance(tetrode, str)
    t, w, rate, cut, session = read_sessions(tetrode if several else [tetrode], cut_path if several else [cut_path])
    if not (cut > 0).any():
        sys.exit('No clusters above 0 in this file.')
    rng, rng2 = np.random.default_rng(0), np.random.default_rng(1)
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
        r = dict.fromkeys(COLUMNS, '')
        if several:
            r['spikes_by_session'] = '/'.join(str(((cut == u) & (session == i)).sum()) for i in range(len(tetrode)))
        r.update(cluster=u, spikes_in=int((cut == u).sum()), blank=int((blank & (cut == u)).sum()),
                 repeat_copies=int((dup & (cut == u)).sum()), removed=0, spikes_out=len(q), percent=percent, mode=mode)
        rows.append(r)
        if len(q) < MIN_SPIKES:
            r['action'] = 'too few spikes, not cut'
            continue
        # spikes of other clusters, minus any that are copies of this cluster's spikes
        o = np.where((base != u) & ~blank & ~dup)[0]
        ts = np.sort(t[q])
        near = np.searchsorted(ts, t[o])
        gap = np.minimum(np.abs(t[o] - ts[np.clip(near, 0, len(ts) - 1)]), np.abs(t[o] - ts[np.clip(near - 1, 0, len(ts) - 1)]))
        o = o[gap >= 0.0008]
        two, v = looks_like_two_cells(w[q], rng)
        r['merge_valley'] = round(v, 2)
        n = int(round(percent / 100 * len(q)))
        s = suspicion(w[q], w[o], mode, rng, (P[q], P[o], F[q]))
        order = np.argsort(s)
        keep, drop = q[order[:len(q) - n]], q[order[len(q) - n:]]
        b, c = isolation(F[q], F[o]), isolation(F[keep], np.vstack([F[o], F[drop]]))
        chance = []
        for _ in range(10):
            z = rng2.permutation(len(q))
            k, d = q[z[:len(q) - n]], q[z[len(q) - n:]]
            chance.append((*isolation(F[k], np.vstack([F[o], F[d]])), refractory(t[k])))
        chance = np.mean(chance, 0)
        r.update(isolation_before=round(b[0], 3), isolation_after=round(c[0], 3), isolation_random=round(chance[0], 3),
                 l_ratio_before=round(b[1], 4), l_ratio_after=round(c[1], 4), l_ratio_random=round(chance[1], 4),
                 refractory_before=round(refractory(t[q]), 4), refractory_after=round(refractory(t[keep]), 4),
                 refractory_random=round(chance[2], 4))
        if two and not cut_flagged:
            r['action'] = 'looks like two cells, not cut: re-split by hand'
        elif only_if_better and not c[0] > b[0]:
            r['action'] = 'isolation distance does not rise, not cut'
        elif n:
            new[drop] = 0
            r.update(removed=n, spikes_out=len(keep), action='cut, but looks like two cells' if two else 'cut')
        if not r['removed']:            # nothing was changed, so there is no "after"
            r.update({k: '' for k in COLUMNS if k.endswith(('_after', '_random'))})
        elif several:
            r['removed_by_session'] = '/'.join(str((session[drop] == i).sum()) for i in range(len(tetrode)))
    return ([new[session == i] for i in range(len(tetrode))] if several else new), rows


def write_report(path, rows):
    with open(path, 'x', newline='') as f:
        wr = csv.DictWriter(f, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def add_options(ap):
    ap.add_argument('--percent', type=float, default=10, help='share of each cluster to remove (default 10)')
    ap.add_argument('--mode', choices=MODES, default='combined', help='how to choose the spikes (default combined)')
    ap.add_argument('--cut-flagged', action='store_true', help='also cut clusters that look like two cells')
    ap.add_argument('--only-if-better', action='store_true', help='leave a cluster as it was if its isolation distance would not rise')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tetrode')
    ap.add_argument('cut')
    add_options(ap)
    ap.add_argument('--out', help='new .cut file (default: <cut>_cleaned.cut)')
    a = ap.parse_args()
    if not 0 <= a.percent <= 50:
        sys.exit('--percent must be between 0 and 50.')
    out = a.out or os.path.splitext(a.cut)[0] + '_cleaned.cut'
    report = os.path.splitext(out)[0] + '_report.csv'
    for p in (out, report):
        if os.path.exists(p):
            sys.exit(f'{p} already exists; choose another --out.')
    new, rows = clean(a.tetrode, a.cut, a.percent, a.mode, a.cut_flagged, a.only_if_better)
    write_cut(out, new, os.path.splitext(os.path.basename(a.cut))[0])
    write_report(report, rows)
    print(f'{len(rows)} clusters: {sum(r["removed"] > 0 for r in rows)} cut, '
          f'{sum("two cells" in r["action"] for r in rows)} flagged as possible merges.')
    print('Wrote', out, 'and', report)


if __name__ == '__main__':
    main()
