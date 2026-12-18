"""Repeated CPU benchmark of the frozen historical deployment, separate from new accuracy.

Runs before nested training so timing is not measured alongside that workload.
Raw-file I/O, acquisition, network, browser rendering, and model loading are excluded.
"""
import argparse
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.artifacts import ROOT, canonical_hash, lock, read_json, sha256_file, write_json
from src.data import LEADS, segment_windows
from research_v2.data import denoise
from research_v11.morphology import measure_record
from iot_localization.engine import INFERENCE_CHUNK, InferenceEngine

# v1 (chunk 16) kept as measured; v2 uses the deployed INFERENCE_CHUNK after the batch-size fix.
OUT = ROOT / 'results/agers_revision/20261026_historical_repeated_latency_v2'
SOURCE = ROOT / 'results/agers_2026/holdout_offline_ensemble.csv'


def sysctl(name):
    try:
        return subprocess.run(['/usr/sbin/sysctl', '-n', name], text=True,
                              capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


def cnn(raw, engine):
    start = perf_counter()
    clean = denoise(raw, 2000, engine.preprocessing)
    blocks = np.stack([block for _, valid, block in segment_windows(clean, 5000, .5) if valid == 5000])
    tensor = torch.from_numpy((blocks - engine.mean) / engine.scale)
    ready = perf_counter()
    probability = np.mean([m.all_segments(tensor, INFERENCE_CHUNK)[0].numpy() for m in engine.models], axis=0)
    end = perf_counter()
    return probability, {'preprocessing_ms': 1000*(ready-start), 'cnn_inference_ms': 1000*(end-ready),
                         'cnn_pipeline_ms': 1000*(end-start)}, len(blocks)


def rf(raw, engine):
    start = perf_counter()
    summary, _, _, _ = measure_record(raw, 2000, engine.rf_params)
    frame = pd.DataFrame([summary])[engine.rf_columns]
    ready = perf_counter()
    probability = np.mean([m.predict_proba(frame)[0] for m in engine.forests], axis=0)
    end = perf_counter()
    return probability, {'rf_features_ms': 1000*(ready-start), 'rf_inference_ms': 1000*(end-ready),
                         'rf_pipeline_ms': 1000*(end-start)}


def trial(raw, engine, cnn_first):
    if cnn_first:
        pc, tc, windows = cnn(raw, engine)
        pr, tr = rf(raw, engine)
    else:
        pr, tr = rf(raw, engine)
        pc, tc, windows = cnn(raw, engine)
    return pc, pr, {**tc, **tr}, windows


def summarize(out):
    frame = pd.read_csv(out / 'measurements.csv', dtype={'hospital_id': str})
    names = [n for n in frame if n.endswith('_ms')]
    record_rows, summary = [], []
    for (threads, hid), g in frame.groupby(['cnn_threads', 'hospital_id']):
        record_rows.append({'cnn_threads': int(threads), 'hospital_id': hid,
                            'duration_s': float(g.duration_s.iloc[0]), 'windows': int(g.windows.iloc[0]),
                            'repeats': len(g),
                            **{n+'_median': float(g[n].median()) for n in names},
                            **{n+'_p95': float(g[n].quantile(.95)) for n in names}})
    records = pd.DataFrame(record_rows)
    records.to_csv(out / 'per_record.csv', index=False)
    for threads, g in frame.groupby('cnn_threads'):
        per = records[records.cnn_threads == threads]
        for name in names:
            summary.append({'cnn_threads': int(threads), 'stage': name, 'records': g.hospital_id.nunique(),
                            'trials': len(g), 'median_all_trials_ms': float(g[name].median()),
                            'p95_all_trials_ms': float(g[name].quantile(.95)),
                            'median_record_medians_ms': float(per[name+'_median'].median()),
                            'p95_record_medians_ms': float(per[name+'_median'].quantile(.95)),
                            'spearman_record_duration_vs_median': float(per.duration_s.corr(per[name+'_median'], method='spearman'))})
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


def run(out=OUT, repeats=10):
    engine = InferenceEngine()
    ref = pd.read_csv(SOURCE, dtype={'hospital_id': str}).sort_values('hospital_id').set_index('hospital_id')
    spec = {'model_id': engine.model_id, 'seeds': list(engine.seeds), 'repeats': repeats,
            'warmups_per_record_per_thread_setting': 1, 'inference_chunk': INFERENCE_CHUNK, 'cnn_threads': [1, 4], 'rf_jobs_per_forest': 1,
            'record_order_seed': 20261022, 'order': 'alternating CNN-first/RF-first within record',
            'scope': 'historical_frozen_models_local_compute_after_record_acquisition',
            'excluded': ['raw_CSV_IO', 'acquisition', 'network', 'browser', 'model_loading'],
            'source_sha256': sha256_file(SOURCE), 'script_sha256': sha256_file(Path(__file__)),
            'engine_sha256': sha256_file(ROOT / 'iot_localization/engine.py'),
            'signal_processing_sha256': sha256_file(ROOT / 'research_v2/data.py'),
            'feature_processing_sha256': sha256_file(ROOT / 'research_v11/morphology.py'),
            'raw_sha256': {hid: sha256_file(ROOT / f'PVCVTRawECGData/{hid}.csv') for hid in ref.index},
            'environment': {'platform': platform.platform(), 'cpu': sysctl('machdep.cpu.brand_string'),
                            'memory_bytes': sysctl('hw.memsize'), 'logical_cpus': sysctl('hw.logicalcpu'),
                            'packages': {n: importlib.metadata.version(n) for n in ['torch', 'numpy', 'scikit-learn', 'scipy']}}}
    with lock(out / '.benchmark.lock'):
        path = out / 'protocol.json'
        if path.exists() and read_json(path) != spec:
            raise RuntimeError('Benchmark identity changed; use a new output directory')
        write_json(path, spec)
        if (out / 'complete.json').exists():
            print('Repeated historical latency benchmark already complete', flush=True)
            return
        # Verify the models retained by the running app still reproduce stored offline probabilities.
        all_rows = []
        for threads in spec['cnn_threads']:
            torch.set_num_threads(threads)
            ordered = np.random.default_rng(20261022).permutation(ref.index.to_numpy()).tolist()
            for i, hid in enumerate(ordered, 1):
                shard = out / 'records' / f'threads_{threads}' / f'{hid}.csv'
                if shard.exists():
                    rows = pd.read_csv(shard, dtype={'hospital_id': str})
                    if len(rows) != repeats:
                        raise RuntimeError('Incomplete benchmark shard')
                    all_rows.extend(rows.to_dict('records')); continue
                raw = pd.read_csv(ROOT / f'PVCVTRawECGData/{hid}.csv', usecols=LEADS)[LEADS].to_numpy(float)
                rows = []
                with torch.inference_mode():
                    trial(raw, engine, True)
                    for repeat in range(repeats):
                        pc, pr, times, windows = trial(raw, engine, repeat % 2 == 0)
                        dc, dr = abs(float(pc[1])-ref.loc[hid, 'cnn_prob_rvot']), abs(float(pr[1])-ref.loc[hid, 'rf_prob_rvot'])
                        if dc > 2e-6 or dr > 1e-12 or bool(pc[1] > .5) != bool(ref.loc[hid, 'cnn_prob_rvot'] > .5) or bool(pr[1] > .5) != bool(ref.loc[hid, 'rf_prob_rvot'] > .5):
                            raise RuntimeError(f'Offline prediction consistency changed for {hid}')
                        rows.append({'hospital_id': hid, 'cnn_threads': threads, 'rf_jobs': 1, 'repeat': repeat+1,
                                     'cnn_first': repeat % 2 == 0, 'duration_s': len(raw)/2000, 'windows': windows,
                                     'cnn_prob_rvot': float(pc[1]), 'rf_prob_rvot': float(pr[1]),
                                     'cnn_offline_abs_delta': dc, 'rf_offline_abs_delta': dr, **times})
                shard.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(shard, index=False)
                all_rows.extend(rows)
                print(f'LATENCY threads={threads} records={i}/{len(ordered)} repeats={repeats}', flush=True)
        frame = pd.DataFrame(all_rows)
        if len(frame) != len(ref)*repeats*len(spec['cnn_threads']):
            raise RuntimeError('Benchmark trial coverage mismatch')
        frame.to_csv(out / 'measurements.csv', index=False)
        summarize(out)
        write_json(out / 'complete.json', {'protocol_hash': canonical_hash(spec), 'trials': len(frame),
                   'records': len(ref), 'class_parity_all_trials': True,
                   'cnn_max_abs_delta': float(frame.cnn_offline_abs_delta.max()),
                   'rf_max_abs_delta': float(frame.rf_offline_abs_delta.max()),
                   'new_nested_models_measured': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 3:
        raise ValueError('At least three repetitions are required')
    run(args.output, args.repeats)


if __name__ == '__main__':
    main()
