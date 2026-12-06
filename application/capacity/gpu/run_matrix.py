# Modified: 2026-10-12 Asia/Shanghai - validate all layouts, counters and public selection.
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

GPU_DIR = Path(__file__).resolve().parent
ROOT = GPU_DIR.parent / 'data' / 'experiments'
BINARY = GPU_DIR / 'build' / 'heaan_kmeans_gpu'
DATASETS = ('iris', 'wine', 'breast_cancer', 'twodiamonds')
METRICS = ('fhe_sse', 'fhe_acc_pct', 'centroid_max_abs', 'centroid_rmse',
           'training_seconds', 'total_seconds', 'process_vram_peak_sampled_mib')
REQUIRED = ('run_metrics.csv', 'clusters.csv', 'gpu_resources.csv',
            'plaintext_bounds.csv', 'hashes.csv', 'run.log')


def suite(smoke, datasets=DATASETS):
    if smoke:
        extra = [('iris', 'random', 1), ('iris', 'kmeans++', 1)] if 'iris' in datasets else []
        return [(name, 'uniform', 0) for name in datasets] + extra
    return ([(name, mode, 0) for name in datasets for mode in ('uniform', 'first_k')]
            + [(name, mode, seed) for name in datasets
               for mode in ('random', 'kmeans++') for seed in range(1, 6)])


def load_csv_one(path):
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise RuntimeError(f'{path}: expected one metric row, got {len(rows)}')
    return rows[0]


def validate_normalization(row, normalization):
    requested=normalization
    if normalization=='auto':
        if row.get('normalization_requested')!='auto':
            raise RuntimeError('Expected an automatic layout decision.')
        normalization=row.get('normalization')
        if normalization not in ('legacy','joint','grouped'):
            raise RuntimeError('Invalid resolved automatic layout.')
    if row.get('normalization', 'legacy') != normalization:
        raise RuntimeError('Normalization mode mismatch; do not mix historical or other-mode runs.')
    if 'normalization' not in row:
        return  # Historical legacy records have no new counters.
    k, d, rounds = (int(row[key]) for key in ('clusters', 'features', 'iterations'))
    group=int(row.get('group_size',k if normalization=='joint' else 1))
    if not 1<=group<=k or (normalization=='legacy' and group!=1) or (normalization=='joint' and group!=k):
        raise RuntimeError('Invalid normalization group size.')
    groups=(k+group-1)//group
    inverse_calls = rounds * (k if normalization == 'legacy' else groups)
    normalization_mults = rounds * (k*d if normalization == 'legacy' else groups)
    if (int(row['inverse_evaluations']) != inverse_calls or
            int(row['normalization_mults']) != normalization_mults or
            int(row['weighted_feature_mults']) != rounds*k*d or
            int(row['centroid_bootstraps']) != rounds):
        raise RuntimeError('Incomplete normalization circuit counters.')
    if 'normalization_requested' in row:
        if row['normalization_requested']!=requested or row['layout_selected_before_encryption']!='1':
            raise RuntimeError('Layout request or planning boundary mismatch.')
        n,slots=int(row['samples']),int(row['slots'])
        log_sum=(n-1).bit_length()
        common=(k+k*d)*log_sum
        damp=float(row['relaxation'])<1
        if normalization=='legacy':
            rotations=common+sum(bin(q).count('1') for q in range(k*d))
            masks=k+k*d;adds=common+k*d-1+damp;padding=0
        else:
            widths=[min(group,k-first)*d for first in range(0,k,group)]
            placement=sum(sum(bin(q).count('1') for q in range(width)) for width in widths)
            shifts=sum(bin(first*d).count('1') for first in range(group,k,group))
            rotations=common+2*placement+shifts
            masks=2*k+k*d+groups;adds=common+2*(k*d-groups)+(groups-1)+damp
            padding=sum(width<slots for width in widths)
        counts={'normalization_rotations':rotations,'normalization_plaintext_mults':masks,
                'normalization_additions':adds,'padding_additions':padding,
                'normalization_scalar_mults':2*damp}
        if any(int(row[key])!=rounds*value for key,value in counts.items()):
            raise RuntimeError('Grouped/layout operation model disagrees with actual counters.')
        if int(row['weight_bootstraps'])!=rounds*k:
            raise RuntimeError('Weight bootstrap count changed.')


def validate(run_dir, expected, normalization='legacy'):
    for name in REQUIRED:
        if not (run_dir / name).is_file() or (run_dir / name).stat().st_size == 0:
            raise RuntimeError(f'{run_dir}: missing or empty {name}')
    row = load_csv_one(run_dir / 'run_metrics.csv')
    validate_normalization(row, normalization)
    if 'normalization_requested' in row:
        decision=load_csv_one(run_dir/'layout_decision.csv')
        if (decision['requested']!=normalization or decision['selected']!=row['normalization'] or
            decision['group_size']!=row['group_size'] or decision['selected_before_feature_encryption']!='1'):
            raise RuntimeError('Invalid public layout decision record.')
        if normalization=='auto':
            candidates=list(csv.DictReader((run_dir/'layout_candidates.csv').open(newline='')))
            selected=[c for c in candidates if c['selected']=='1']
            if len(selected)!=1 or selected[0]['mode']!=row['normalization'] or selected[0]['feasible']!='1':
                raise RuntimeError('Auto selected an invalid or infeasible candidate.')
    if 'normalization' in row:
        for name in ('normalization_levels.csv', 'centroids.csv'):
            if not (run_dir / name).is_file() or not (run_dir / name).stat().st_size:
                raise RuntimeError(f'{run_dir}: missing {name}')
    if (row['dataset'], row['init_mode'], int(row['seed'])) != expected:
        raise RuntimeError(f'{run_dir}: identity mismatch')
    if int(row['iterations']) != 5 or int(row['memory_samples']) < 1:
        raise RuntimeError(f'{run_dir}: incomplete run or GPU telemetry')
    indices = [int(value) for value in row['initial_indices'].split(';')]
    k = int(row['clusters'])
    n = int(row['samples'])
    if len(indices) != k or len(set(indices)) != k or any(i < 0 or i >= n for i in indices):
        raise RuntimeError(f'{run_dir}: invalid or repeated initial sample indices')
    if row['init_mode'] == 'uniform' and indices != [i * n // k for i in range(k)]:
        raise RuntimeError(f'{run_dir}: uniform initialization changed')
    if row['init_mode'] == 'first_k' and indices != list(range(k)):
        raise RuntimeError(f'{run_dir}: first_k initialization changed')
    if int(row['failed_gpu_queries']) != 0:
        raise RuntimeError(f'{run_dir}: failed GPU telemetry query')
    for name in METRICS:
        if not math.isfinite(float(row[name])):
            raise RuntimeError(f'{run_dir}: invalid {name}')
    with (run_dir / 'gpu_resources.csv').open(newline='') as handle:
        resources = list(csv.DictReader(handle))
    if (not resources or any(item['selected'] != '1' for item in resources) or
            len(resources) != len(row['cuda_devices'].split(';'))):
        raise RuntimeError(f'{run_dir}: unexpected GPU allocation')
    with (run_dir / 'plaintext_bounds.csv').open(newline='') as handle:
        bounds = list(csv.DictReader(handle))
    if len(bounds) != 5 * int(row['clusters']):
        raise RuntimeError(f'{run_dir}: incomplete plaintext bounds')
    for item in bounds:
        for key in ('min_distance_sq', 'max_distance_sq', 'sum_weight'):
            if not math.isfinite(float(item[key])):
                raise RuntimeError(f'{run_dir}: non-finite plaintext bound')
        if (float(item['min_distance_sq']) < -1e-8 or
            float(item['max_distance_sq']) > float(item['exp_upper']) * (1 + 1e-8) or
            float(item['sum_weight']) < float(item['inv_lower']) * (1 - 1e-8) or
            float(item['sum_weight']) > float(item['inv_upper']) * (1 + 1e-8)):
            raise RuntimeError(f'{run_dir}: plaintext approximation bound failed')
    with (run_dir / 'hashes.csv').open(newline='') as handle:
        hashes = list(csv.DictReader(handle))
    if len(hashes) < 11 or any(len(item['sha256']) != 64 for item in hashes):
        raise RuntimeError(f'{run_dir}: incomplete hashes')
    for item in hashes:
        name = item['file']
        if name == 'heaan_kmeans_gpu':
            source = BINARY
        elif name == row['dataset'] + '_data':
            source = GPU_DIR.parent / 'data' / (row['dataset'] + '_label.csv')
        elif name=='layout_profile_used.csv':
            source=run_dir/name
        else:
            source = GPU_DIR / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError(f'{run_dir}: source/data/binary hash mismatch for {name}')
    return row


def save_table(path, fieldnames, rows):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def summarize(batch_id, entries):
    groups = {}
    for entry in entries:
        groups.setdefault((entry['dataset'], entry['init_mode'], entry.get('normalization', 'legacy')), []).append(entry)
    result = []
    for (dataset, mode, normalization), rows in sorted(groups.items()):
        item = {'dataset': dataset, 'init_mode': mode, 'normalization': normalization, 'runs': len(rows)}
        for key in METRICS:
            values = [float(row[key]) for row in rows]
            item[key + '_mean'] = statistics.mean(values)
            item[key + '_sd'] = statistics.stdev(values) if len(values) > 1 else ''
        result.append(item)
    fields = ['dataset', 'init_mode', 'normalization', 'runs']
    for key in METRICS:
        fields += [key + '_mean', key + '_sd']
    save_table(ROOT / (batch_id + '_summary.csv'), fields, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--batch-id')
    parser.add_argument('--normalization', choices=('legacy', 'joint','grouped','auto'), default='legacy')
    parser.add_argument('--group-size',type=int)
    parser.add_argument('--layout-profile')
    parser.add_argument('--gpu-ids')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS),
                        help='Datasets to run; default includes all five datasets.')
    parser.add_argument('--wait-minutes', type=int, default=30)
    args = parser.parse_args()
    if args.normalization=='auto' and (not args.layout_profile or not args.gpu_ids):
        parser.error('auto requires --layout-profile and pinned --gpu-ids')
    if args.normalization=='grouped' and (args.group_size is None or args.group_size<1):
        parser.error('grouped requires positive --group-size')
    if args.gpu_ids and not re.fullmatch(r'\d+(,\d+)*',args.gpu_ids):
        parser.error('Invalid pinned GPU IDs')
    if args.layout_profile:
        profile=Path(args.layout_profile).resolve()
        if not profile.is_file():parser.error('Missing layout profile')
        args.layout_profile=str(profile)
    if args.wait_minutes < 0:
        parser.error('--wait-minutes must be nonnegative')
    batch_id = args.batch_id or (('smoke_' if args.smoke else 'matrix_') +
               (args.normalization+'_' if args.normalization != 'legacy' else '') +
               datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', batch_id):
        parser.error('invalid batch id')
    ROOT.mkdir(parents=True, exist_ok=True)
    print(f'BATCH_ID={batch_id}', flush=True)
    items = suite(args.smoke, tuple(dict.fromkeys(args.datasets)))
    status_path = ROOT / (batch_id + '_status.csv')
    status = []
    if status_path.exists():
        with status_path.open(newline='') as handle:
            status = list(csv.DictReader(handle))
    entries = []
    for dataset, mode, seed in items:
        expected = (dataset, mode, seed)
        existing = next((item for item in status if item['dataset'] == dataset and
                         item['init_mode'] == mode and int(item['seed']) == seed and
                         item['state'] == 'complete'), None)
        if existing:
            entries.append(validate(ROOT / existing['run_id'], expected, args.normalization))
            continue
        stem = f'{batch_id}_{dataset}_{mode.replace("++", "pp")}_s{seed}'
        deadline = time.monotonic() + args.wait_minutes * 60
        attempt = 0
        while True:
            attempt += 1
            run_id = f'{stem}_a{attempt}'
            while (ROOT / run_id).exists():
                attempt += 1
                run_id = f'{stem}_a{attempt}'
            print(f'RUN {len(entries)+1}/{len(items)} {dataset} {mode} seed={seed} {run_id}', flush=True)
            environment = os.environ.copy()
            for key in ('HE_GPU_ID', 'HE_GPU_IDS', 'HE_STOP_AFTER_GPU_SELECTION',
                        'HE_STOP_AFTER_KEY_LOAD'):
                environment.pop(key, None)
            command = [str(BINARY), '--dataset', dataset, '--init', mode,
                       '--seed', str(seed), '--run-id', run_id,
                       '--normalization', args.normalization]
            if args.gpu_ids:environment['HE_GPU_IDS']=args.gpu_ids
            if args.layout_profile:command+=['--layout-profile',args.layout_profile]
            if args.group_size is not None:command+=['--group-size',str(args.group_size)]
            try:
                process = subprocess.run(command, cwd=GPU_DIR, env=environment,
                                         stdout=subprocess.DEVNULL,
                                         stderr=subprocess.STDOUT, timeout=1800)
                code = process.returncode
            except subprocess.TimeoutExpired:
                code = 124
            if code == 0:
                row = validate(ROOT / run_id, expected, args.normalization)
                entries.append(row)
                status.append({'dataset': dataset, 'init_mode': mode, 'seed': seed,
                               'run_id': run_id, 'state': 'complete', 'exit_code': 0})
                save_table(status_path, ['dataset', 'init_mode', 'seed', 'run_id',
                                         'state', 'exit_code'], status)
                summarize(batch_id, entries)
                print(f'PASS {dataset} {mode} seed={seed}', flush=True)
                break
            log_path = ROOT / run_id / 'run.log'
            tail = log_path.read_text(errors='replace')[-1600:] if log_path.exists() else ''
            status.append({'dataset': dataset, 'init_mode': mode, 'seed': seed,
                           'run_id': run_id, 'state': 'failed', 'exit_code': code})
            save_table(status_path, ['dataset', 'init_mode', 'seed', 'run_id',
                                     'state', 'exit_code'], status)
            transient = ('No validated GPU layout has enough free VRAM.' in tail or
                         'out of memory' in tail.lower())
            print(f'FAIL {dataset} {mode} seed={seed} exit={code}: {tail[-350:]}', flush=True)
            if not transient or time.monotonic() + 60 > deadline:
                return 1
            time.sleep(60)
    summarize(batch_id, entries)
    print(f'COMPLETE {len(entries)}/{len(items)} summary={ROOT / (batch_id + "_summary.csv")}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
