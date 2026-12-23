#!/usr/bin/env python3
"""Clean every sorted tetrode in a folder and its subfolders, for example after a ConSort batch. Prototype.

    gebaspike-clean-all FOLDER [--out-dir OTHER_FOLDER] [--percent 10] [--mode combined] [--jobs 2]

Takes every pair  session.N + session_N.cut  and cleans it as gebaspike-clean does. Original files are never changed.
Without --out-dir, session_N_cleaned.cut and session_N_cleaned_report.csv are written next to the originals.
With --out-dir, nothing is written in FOLDER: the same subfolders are made there, with the .cut files under their
original names. Sessions that were stitched and sorted as one, and then split again, must be cleaned with --stitched:
all sessions in the same folder are then cleaned as one, so a unit gets one decision and one cut for the whole day.
Do not use it for sessions that were sorted separately. Add --copy-data to copy the tetrode, .set, .pos and .eeg files too, so that they open as sessions.
Run it again after a stop or a new sort: finished tetrodes are skipped. A bad file is reported and the rest goes on.
cleaning_summary.csv lists every cluster with its quality before and after.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # one core per tetrode; --jobs says how many tetrodes at once
import argparse, csv, re, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

from gebaspike_clean import add_options, clean, write_cut, write_report

SUMMARY = 'cleaning_summary.csv'


def long_path(p, windows=os.name == 'nt'):
    """Windows refuses paths over 260 characters unless they start with this prefix."""
    if not windows or p.startswith('\\\\?\\'):
        return p
    return '\\\\?\\UNC\\' + p[2:] if p.startswith('\\\\') else '\\\\?\\' + p


def find(root, skip=None):
    """All (folder, session name, tetrode number) with a tetrode file and its .cut file."""
    jobs = []
    for folder, subs, files in os.walk(root):
        if skip:
            subs[:] = [d for d in subs if os.path.join(folder, d) != skip]
        have = set(files)
        for f in files:
            m = re.fullmatch(r'(.+)_(\d+)\.cut', f)
            if m and f'{m[1]}.{m[2]}' in have:
                jobs.append((folder, m[1], m[2]))
    return sorted(jobs)


def one(job, target, stems, options, copy, stitched):
    """Clean one tetrode. The .cut files appear last and only when they are complete."""
    folder, names, k = job
    tetrodes, cuts = [os.path.join(folder, f'{n}.{k}') for n in names], [os.path.join(folder, f'{n}_{k}.cut') for n in names]
    news, rows = clean(tetrodes, cuts, **options) if stitched else clean(tetrodes[0], cuts[0], **options)
    for name, stem, new in zip(names, stems, news if stitched else [news]):
        write(folder, name, k, target, stem, new, rows, copy)
    return rows


def write(folder, name, k, target, stem, new, rows, copy):
    os.makedirs(target, exist_ok=True)
    out, report = os.path.join(target, stem + '.cut'), os.path.join(target, stem + '_report.csv')
    for p in (out, report):
        if os.path.exists(p + '.part'):
            os.remove(p + '.part')
    write_cut(out + '.part', new, f'{name}_{k}')
    write_report(report + '.part', rows)
    if copy:
        for f in os.listdir(folder):
            if f == f'{name}.{k}' or (f.startswith(name + '.') and re.fullmatch(r'(set|pos|eeg\d*|egf\d*)', f[len(name) + 1:])):
                if not os.path.exists(os.path.join(target, f)):
                    shutil.copyfile(os.path.join(folder, f), os.path.join(target, f))
    os.replace(report + '.part', report)
    os.rename(out + '.part', out)


def num(rows, key):
    return np.array([float(r[key]) if r[key] not in ('', None) else np.nan for r in rows])


def print_summary(rows):
    done = [r for r in rows if int(r['removed']) > 0]
    print(f'{len(rows)} clusters: {len(done)} cut, {sum("two cells" in r["action"] for r in rows)} flagged as possible merges, '
          f'{sum("too few" in r["action"] for r in rows)} too small, {sum("not rise" in r["action"] for r in rows)} left because isolation would not rise.')
    if not done:
        return
    b, a, c = (num(done, 'isolation_' + x) for x in ('before', 'after', 'random'))
    ok = np.isfinite(b) & np.isfinite(a) & np.isfinite(c)
    if ok.any():
        ch = lambda x: 100 * np.median(x[ok] / b[ok] - 1)
        print(f'Isolation distance: median change {ch(a):+.1f}%, rose in {(a[ok] > b[ok]).sum()} of {ok.sum()}; '
              f'random cuts of the same size {ch(c):+.1f}%.')
    print('Intervals under 2 ms (mean): %.3f%% before, %.3f%% after, %.3f%% with random cuts.' % tuple(
        np.nanmean(num(done, 'refractory_' + x)) for x in ('before', 'after', 'random')))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--out-dir', help='write here and nothing in FOLDER')
    ap.add_argument('--copy-data', action='store_true', help='with --out-dir: copy the session files too')
    ap.add_argument('--jobs', type=int, default=2, help='tetrodes at the same time (default 2; about 1.5 GB of memory each)')
    ap.add_argument('--stitched', action='store_true', help='sessions in one folder were sorted together: clean them as one')
    ap.add_argument('--list', action='store_true', help='only show what would be cleaned')
    add_options(ap)
    a = ap.parse_args()
    if not 0 <= a.percent <= 50:
        sys.exit('--percent must be between 0 and 50.')
    if a.copy_data and not a.out_dir:
        sys.exit('--copy-data needs --out-dir.')
    root = long_path(os.path.abspath(a.folder))
    if not os.path.isdir(root):
        sys.exit(f'{a.folder} is not a folder.')
    dest = long_path(os.path.abspath(a.out_dir)) if a.out_dir else None
    if dest == root:
        sys.exit('--out-dir must be another folder.')
    show = lambda p: os.path.relpath(p, root)
    todo, rows, failed, skipped, other = [], [], [], 0, 0
    options = dict(percent=a.percent, mode=a.mode, cut_flagged=a.cut_flagged, only_if_better=a.only_if_better)

    def keep(job, new):
        rows.extend(dict(session=os.path.join(show(job[0]), ' + '.join(job[1])), tetrode=job[2], **r) for r in new)

    groups = {}
    for folder, name, k in find(root, dest):
        groups.setdefault((folder, k) if a.stitched else (folder, k, name), []).append(name)
    for key, names in groups.items():
        folder, k = key[:2]
        job = (folder, names, k)
        target = os.path.join(dest, show(folder)) if dest else folder
        stems = [f'{n}_{k}' if dest else f'{n}_{k}_cleaned' for n in names]
        outs = [os.path.join(target, x + '.cut') for x in stems]
        report = os.path.join(target, stems[0] + '_report.csv')
        if any(map(os.path.exists, outs)) and not all(map(os.path.exists, outs)):
            failed.append((show(outs[0]), 'only some sessions of this day were cleaned; delete their cleaned files and run again'))
        elif os.path.exists(outs[0]):
            skipped += 1
            if os.path.exists(report):
                with open(report, newline='') as f:
                    old = list(csv.DictReader(f))
                keep(job, old)
                other += any((float(r.get('percent') or -1) != a.percent or r.get('mode') != a.mode) for r in old)
        else:
            todo.append((job, target, stems, options, a.copy_data, a.stitched))
    print(f'{len(todo)} tetrodes to clean, {skipped} already done.', flush=True)
    if other:
        print(f'Note: {other} of those were cleaned earlier with another percentage or mode and stay as they are.')
    if a.list:
        print('\n'.join('  ' + show(os.path.join(j[0][0], ' + '.join(j[0][1]) + '.' + j[0][2])) for j in todo))
        return
    start = time.time()
    with ProcessPoolExecutor(max(1, a.jobs)) as pool:
        runs = {pool.submit(guarded, x): x[0] for x in todo}
        for i, r in enumerate(as_completed(runs), 1):
            job = runs[r]
            try:
                new, error = r.result()
            except Exception as e:
                new, error = None, f'{type(e).__name__}: {e}'
            label = show(os.path.join(job[0], ' + '.join(job[1]) + '.' + job[2]))
            if error:
                failed.append((label, error))
                print(f'[{i}/{len(todo)}] FAILED {label}: {error}', flush=True)
            else:
                keep(job, new)
                print(f'[{i}/{len(todo)}] {label}: {sum(x["removed"] > 0 for x in new)} of {len(new)} clusters cut', flush=True)
    if rows:
        rows.sort(key=lambda r: (r['session'], int(r['tetrode']), int(r['cluster'])))
        path = os.path.join(dest or root, SUMMARY)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        try:
            f = open(path, 'w', newline='')
        except PermissionError:             # open in Excel
            path = path[:-4] + time.strftime('_%Y%m%d_%H%M%S.csv')
            f = open(path, 'w', newline='')
        with f:
            wr = csv.DictWriter(f, keys)
            wr.writeheader()
            wr.writerows(rows)
        print()
        print_summary(rows)
        print('Every cluster:', path.replace('\\\\?\\', ''))
    print(f'{(time.time() - start) / 60:.1f} minutes.')
    if failed:
        for label, error in failed:
            print('Not cleaned:', label, '-', error)
        sys.exit(f'{len(failed)} tetrodes failed; run the same command again to retry them.')


def guarded(x):
    try:
        return one(*x), None
    except (Exception, SystemExit) as e:
        return None, str(e) or type(e).__name__


if __name__ == '__main__':
    main()
