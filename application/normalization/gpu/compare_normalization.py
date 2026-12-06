# Modified: 2026-10-11 Asia/Shanghai - sequential, pinned-device legacy/joint comparison with explicit checks.
import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from run_matrix import BINARY, DATASETS, GPU_DIR, ROOT, save_table, validate

COMMON = ('dataset', 'init_mode', 'seed', 'initial_indices', 'samples', 'features',
          'clusters', 'iterations', 'relaxation', 'gamma', 'exp_degree', 'inv_degree',
          'slots', 'ring_dim', 'cuda_devices', 'plaintext_sse', 'plaintext_acc_pct')


def read_table(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def compare_pair(legacy_dir, joint_dir, legacy, joint, max_delta, min_agreement):
    if any(legacy[key] != joint[key] for key in COMMON):
        raise RuntimeError('Pair does not have matching public settings, initialization, devices or plaintext reference.')
    legacy_hashes = {item['file']: item['sha256'] for item in read_table(legacy_dir / 'hashes.csv')}
    joint_hashes = {item['file']: item['sha256'] for item in read_table(joint_dir / 'hashes.csv')}
    if legacy_hashes != joint_hashes:
        raise RuntimeError('Source/data/binary hashes differ within pair.')
    left = read_table(legacy_dir / 'centroids.csv')
    right = read_table(joint_dir / 'centroids.csv')
    expected = int(legacy['clusters']) * int(legacy['features'])
    if len(left) != expected or len(right) != expected:
        raise RuntimeError('Incomplete centroid coordinate table.')
    coordinates = [(str(k), str(j)) for k in range(int(legacy['clusters']))
                   for j in range(int(legacy['features']))]
    for table in (left, right):
        if [(r['cluster'], r['feature']) for r in table] != coordinates:
            raise RuntimeError('Centroid indices are missing, duplicated or reordered.')
        if any(not math.isfinite(float(r[key])) for r in table for key in ('plaintext', 'fhe')):
            raise RuntimeError('Non-finite centroid coordinate.')
    if any(a['plaintext'] != b['plaintext'] for a, b in zip(left, right)):
        raise RuntimeError('Plaintext centroid references differ.')
    delta = max(abs(float(a['fhe']) - float(b['fhe'])) for a, b in zip(left, right))
    assignments = [read_table(path / 'clusters.csv') for path in (legacy_dir, joint_dir)]
    n = int(legacy['samples'])
    if any(len(table) != n or [r['SampleID'] for r in table] != [str(i) for i in range(n)]
           for table in assignments):
        raise RuntimeError('Missing, duplicated or reordered sample assignments.')
    k = int(legacy['clusters'])
    if any(not 0 <= int(r['ClusterID']) < k for table in assignments for r in table):
        raise RuntimeError('Invalid assigned cluster index.')
    agreement = sum(a['ClusterID'] == b['ClusterID'] for a, b in zip(*assignments)) / n
    if delta > max_delta or agreement < min_agreement:
        raise RuntimeError(f'Pair fails predeclared tolerance: centroid delta={delta}, assignment agreement={agreement}.')
    return delta, agreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=['iris'])
    parser.add_argument('--init', choices=('uniform', 'first_k', 'random', 'kmeans++'), default='uniform')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--batch-id', default='norm_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    parser.add_argument('--gpu-ids', required=True, help='Pinned logical CUDA device IDs, e.g. 0 or 0,1.')
    parser.add_argument('--max-centroid-delta', type=float, default=0.005)
    parser.add_argument('--min-assignment-agreement', type=float, default=0.99)
    args = parser.parse_args()
    if (args.repeats < 1 or args.seed < 0 or
            not re.fullmatch(r'[A-Za-z0-9_-]{1,40}', args.batch_id) or
            not re.fullmatch(r'\d+(,\d+)*', args.gpu_ids) or
            len(set(args.gpu_ids.split(','))) != len(args.gpu_ids.split(',')) or
            not math.isfinite(args.max_centroid_delta) or args.max_centroid_delta < 0 or
            not math.isfinite(args.min_assignment_agreement) or
            not 0 <= args.min_assignment_agreement <= 1):
        parser.error('Invalid public configuration, pinned devices, or comparison tolerances.')
    if not BINARY.is_file():
        parser.error(f'Build the Linux/CUDA application first: {BINARY}')
    out = ROOT / args.batch_id
    out.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    for key in ('HE_GPU_ID', 'HE_STOP_AFTER_GPU_SELECTION', 'HE_STOP_AFTER_KEY_LOAD'):
        environment.pop(key, None)
    environment['HE_GPU_IDS'] = args.gpu_ids
    pairs = []
    attempts = []
    for dataset in dict.fromkeys(args.datasets):
        for repetition in range(1, args.repeats + 1):
            # Alternate order to reduce a fixed execution-order confound.
            order = ('legacy', 'joint') if repetition % 2 else ('joint', 'legacy')
            rows, directories, walls = {}, {}, {}
            for mode in order:
                run_id = f'{args.batch_id}_{dataset}_r{repetition}_{mode}'
                print(f'RUN {run_id}', flush=True)
                started = time.monotonic()
                with (out / (run_id + '_console.log')).open('w') as log:
                    try:
                        process = subprocess.run(
                            [str(BINARY), '--dataset', dataset, '--init', args.init,
                             '--seed', str(args.seed), '--run-id', run_id, '--normalization', mode],
                            cwd=GPU_DIR, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
                        code = process.returncode
                    except subprocess.TimeoutExpired:
                        code = 124
                walls[mode] = time.monotonic() - started
                attempts.append(dict(run_id=run_id, dataset=dataset, repetition=repetition,
                                     normalization=mode, exit_code=code, process_wall_seconds=walls[mode]))
                save_table(out / 'attempts.csv', list(attempts[0]), attempts)
                if code:
                    raise RuntimeError(f'{run_id} failed (exit {code}); logs retained, no silent fallback or retry.')
                directories[mode] = ROOT / run_id
                rows[mode] = validate(directories[mode], (dataset, args.init, args.seed), mode)
            delta, agreement = compare_pair(directories['legacy'], directories['joint'],
                                            rows['legacy'], rows['joint'],
                                            args.max_centroid_delta, args.min_assignment_agreement)
            pair = dict(dataset=dataset, repetition=repetition, order=';'.join(order),
                        legacy_run=directories['legacy'].name, joint_run=directories['joint'].name,
                        centroid_max_abs_difference=delta, assignment_agreement=agreement,
                        max_centroid_delta_allowed=args.max_centroid_delta,
                        min_assignment_agreement_allowed=args.min_assignment_agreement,
                        legacy_training_seconds=float(rows['legacy']['training_seconds']),
                        joint_training_seconds=float(rows['joint']['training_seconds']),
                        legacy_process_wall_seconds=walls['legacy'], joint_process_wall_seconds=walls['joint'])
            pairs.append(pair)
            save_table(out / 'pairs.csv', list(pair), pairs)
    summary = []
    for dataset in dict.fromkeys(args.datasets):
        group = [p for p in pairs if p['dataset'] == dataset]
        item = dict(dataset=dataset, paired_runs=len(group))
        for scope in ('training', 'process_wall'):
            for mode in ('legacy', 'joint'):
                values = [p[f'{mode}_{scope}_seconds'] for p in group]
                item[f'{mode}_{scope}_mean'] = statistics.mean(values)
                item[f'{mode}_{scope}_sd'] = statistics.stdev(values) if len(values) > 1 else ''
            item[f'{scope}_ratio_legacy_over_joint'] = item[f'legacy_{scope}_mean'] / item[f'joint_{scope}_mean']
        summary.append(item)
    save_table(out / 'summary.csv', list(summary[0]), summary)
    print(f'COMPLETE {len(pairs)} pairs: {out}', flush=True)


if __name__ == '__main__':
    main()
