"""Post-review engineering experiment: CPU inference window chunks 4, 8, and 16.

All 59 historical recordings, same five frozen CNN weights, one warm-up and
three measured repetitions per recording and chunk. Diagnostic labels are not
used for this timing choice. It is not an independent accuracy evaluation.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch

from src.artifacts import ROOT, canonical_hash, lock, read_json, sha256_file, write_json
from src.data import LEADS, segment_windows
from research_v2.data import denoise
from iot_localization.engine import InferenceEngine
from .benchmark import SOURCE

OUT = ROOT / 'results/agers_revision/20261022_cpu_window_chunks_v1'


def process(raw, engine, chunk):
    start = perf_counter()
    clean = denoise(raw, 2000, engine.preprocessing)
    windows = np.stack([block for _, valid, block in segment_windows(clean, 5000, .5) if valid == 5000])
    tensor = torch.from_numpy((windows-engine.mean)/engine.scale)
    ready = perf_counter()
    probability = np.mean([m.all_segments(tensor, chunk)[0].numpy() for m in engine.models], axis=0)
    end = perf_counter()
    return probability, {'preprocessing_ms': 1000*(ready-start), 'inference_ms': 1000*(end-ready),
                          'pipeline_ms': 1000*(end-start), 'windows': len(windows)}


def main():
    engine = InferenceEngine(); torch.set_num_threads(4)
    ref = pd.read_csv(SOURCE, dtype={'hospital_id': str}).set_index('hospital_id')
    ordered = np.random.default_rng(20261022).permutation(sorted(ref.index)).tolist()
    spec = {'chunks': [4, 8, 16], 'threads': 4, 'repeats': 3, 'warmups_per_record_per_chunk': 1,
            'record_order_seed': 20261022, 'model_id': engine.model_id,
            'script_sha256': sha256_file(Path(__file__)), 'offline_reference_sha256': sha256_file(SOURCE),
            'primary_accuracy_results_used_for_timing_selection': False,
            'selection': 'lowest pooled P95 pipeline latency then median then smaller chunk',
            'scope': 'posthoc_engineering_optimization_on_historical_workload',
            'raw_sha256': {hid: sha256_file(ROOT / f'PVCVTRawECGData/{hid}.csv') for hid in ref.index}}
    with lock(OUT / '.lock'):
        if (OUT / 'protocol.json').exists() and read_json(OUT / 'protocol.json') != spec:
            raise RuntimeError('Chunk experiment changed; use a new output folder')
        write_json(OUT / 'protocol.json', spec)
        if (OUT / 'complete.json').exists():
            print('Chunk experiment already complete', flush=True); return
        rows = []
        for chunk in spec['chunks']:
            for i, hid in enumerate(ordered, 1):
                shard = OUT / 'records' / f'chunk_{chunk}' / f'{hid}.csv'
                if shard.exists():
                    part = pd.read_csv(shard, dtype={'hospital_id': str})
                    if len(part) != spec['repeats']:
                        raise RuntimeError('Partial chunk experiment shard')
                    rows.extend(part.to_dict('records')); continue
                raw = pd.read_csv(ROOT / f'PVCVTRawECGData/{hid}.csv', usecols=LEADS)[LEADS].to_numpy(float)
                part = []
                with torch.inference_mode():
                    process(raw, engine, chunk)
                    for repeat in range(spec['repeats']):
                        prob, times = process(raw, engine, chunk)
                        delta = abs(float(prob[1])-ref.loc[hid, 'cnn_prob_rvot'])
                        if delta > 2e-6 or bool(prob[1]>.5) != bool(ref.loc[hid, 'cnn_prob_rvot']>.5):
                            raise RuntimeError(f'Prediction changed at chunk {chunk}, patient {hid}')
                        part.append({'hospital_id': hid, 'chunk': chunk, 'repeat': repeat+1,
                                     'duration_s': len(raw)/2000, 'probability_RVOT': float(prob[1]),
                                     'offline_abs_delta': delta, **times})
                shard.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(part).to_csv(shard, index=False); rows.extend(part)
                if i % 10 == 0 or i == len(ordered):
                    print(f'CHUNK {chunk}: {i}/{len(ordered)} records', flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / 'measurements.csv', index=False)
        summary = []
        for chunk, g in frame.groupby('chunk'):
            summary.append({'chunk': int(chunk), 'records': int(g.hospital_id.nunique()), 'trials': len(g),
                            'pipeline_median_ms': float(g.pipeline_ms.median()), 'pipeline_p95_ms': float(g.pipeline_ms.quantile(.95)),
                            'inference_median_ms': float(g.inference_ms.median()), 'inference_p95_ms': float(g.inference_ms.quantile(.95)),
                            'max_probability_delta': float(g.offline_abs_delta.max())})
        table = pd.DataFrame(summary).sort_values(['pipeline_p95_ms', 'pipeline_median_ms', 'chunk'])
        table.to_csv(OUT / 'summary.csv', index=False)
        write_json(OUT / 'complete.json', {'protocol_hash': canonical_hash(spec),
                    'selected_chunk': int(table.iloc[0]['chunk']), 'trials': len(frame),
                    'all_class_predictions_preserved': True, 'deployment_engine_changed': False,
                    'max_probability_delta': float(frame.offline_abs_delta.max())})
        print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
