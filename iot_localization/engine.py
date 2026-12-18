"""Inference adapter for the frozen V14 CNN-only and Random Forest artifacts.

No training, threshold selection, resampling, or artifact writes happen here.
Whole-record noncausal preprocessing deliberately matches the offline protocol.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from src.data import LEADS, segment_windows
from research_v2.data import denoise
from research_v14_ablation.models import build
from research_v11.morphology import columns_for, measure_record

ROOT = Path(__file__).resolve().parents[1]
CNN_RUN = ROOT / 'results/research_v14/20261018_audit_cnn_v14'
RF_RUN = ROOT / 'results/research_v14/20261015_non_cnn_baselines_v14'
CACHE = ROOT / 'results/research_v2/20260930_anatomy_fs2000_v2/data'
SAMPLE_RATE = 2000
WINDOW = 5000
MAX_SAMPLES = SAMPLE_RATE * 120
CLASSES = ['LVOT', 'RVOT']
UNIT = 'dataset_native'
# PyTorch CPU Conv1d slows ~20x at batch >= 16 on this build; batches of 8 keep outputs identical (per-window eval).
# Measured: results/agers_revision/20261022_cpu_window_chunks_v1.
INFERENCE_CHUNK = 8


class InputError(ValueError):
    pass


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def validate_metadata(sample_rate, leads, signal_unit):
    if isinstance(sample_rate, bool) or sample_rate != SAMPLE_RATE:
        raise InputError('This model requires ECG recorded at 2000 Hz; automatic resampling is not supported.')
    if not isinstance(leads, list) or len(leads) != 12 or set(leads) != set(LEADS):
        raise InputError('Exactly 12 unique leads are required: ' + ', '.join(LEADS))
    if signal_unit != UNIT:
        raise InputError('Use native dataset amplitudes (dataset_native), rather than normalized data.')


def validate_samples(samples, leads, minimum=1, maximum=MAX_SAMPLES):
    try:
        values = np.asarray(samples, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise InputError('ECG data must be a numeric matrix with shape [time, 12 leads].') from exc
    if values.ndim != 2 or values.shape[1] != 12 or not minimum <= len(values) <= maximum:
        raise InputError(f'A [time, 12] matrix with {minimum} to {maximum} data points is required.')
    if not np.isfinite(values).all():
        raise InputError('NaN and Infinity values cannot be processed.')
    return np.ascontiguousarray(values[:, [leads.index(name) for name in LEADS]])


def probability_result(values):
    values = np.asarray(values, dtype=np.float64)
    return {'label': CLASSES[int(values[1] > .5)],
            'probabilities': dict(zip(CLASSES, values.tolist())),
            'probability_note': 'Model probability; not diagnostic certainty.'}


@dataclass
class InferenceEngine:
    seeds: tuple = (42, 43, 44, 45, 46)

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(s not in range(42, 47) for s in self.seeds):
            raise ValueError('Supported seeds: 42, 43, 44, 45, 46, without duplicates.')
        self.lock = Lock()
        torch.set_num_threads(4)
        self.config = json.loads((CNN_RUN / 'protocol.json').read_text())['model_config']
        scaler_path = CNN_RUN / 'scalers/final/scaler.joblib'
        provenance = json.loads((scaler_path.parent / 'provenance.json').read_text())
        if digest(scaler_path) != provenance['sha256']:
            raise RuntimeError('The scaler checksum does not match the experiment provenance.')
        scaler = joblib.load(scaler_path)
        self.mean = np.asarray(scaler.mean_, dtype=np.float32)[:, None]
        self.scale = np.asarray(scaler.scale_, dtype=np.float32)[:, None]
        self.preprocessing = json.loads((CACHE / 'development/manifest.json').read_text())['preprocessing']
        self.rf_params = yaml.safe_load((ROOT / 'research_v11/protocol.yaml').read_text())
        self.rf_columns = columns_for('morphology_rr')
        self.models, self.forests, artifacts = [], [], []
        for seed in self.seeds:
            path = CNN_RUN / f'ablfinal/cnn_only/seed_{seed}/model.pth'
            actual = digest(path)
            expected = json.loads((path.parent / 'metrics.json').read_text())['model_sha256']
            if actual != expected:
                raise RuntimeError(f'The CNN checksum for seed {seed} does not match.')
            model = build('cnn_only', self.config).eval()
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            self.models.append(model)
            rf_path = RF_RUN / f'final/random_forest/seed_{seed}/model.joblib'
            forest = joblib.load(rf_path)
            if forest.classes_.tolist() != [0, 1]:
                raise RuntimeError('The Random Forest class order does not match.')
            forest.named_steps['forest'].n_jobs = 1
            self.forests.append(forest)
            artifacts.append({'seed': seed, 'cnn_sha256': actual, 'rf_sha256': digest(rf_path)})
        self.metadata = {
            'name': '1D CNN', 'architecture': 'cnn_only', 'scenario': 'G04',
            'seeds': list(self.seeds), 'model_count': len(self.seeds),
            'parameters_per_model': sum(p.numel() for p in self.models[0].parameters()),
            'sample_rate': SAMPLE_RATE, 'leads': LEADS, 'window_samples': WINDOW,
            'window_seconds': WINDOW / SAMPLE_RATE, 'overlap': .5,
            'signal_unit': UNIT, 'device': 'CPU',
            'aggregation': 'mean probabilities over complete windows, then over seeds',
            'prediction_scope': 'record_level_LVOT_vs_RVOT',
            'preprocessing_mode': 'whole_record_noncausal',
            'training_augmentation': 'GAN; inference uses CNN only',
            'artifacts': artifacts, 'scaler_sha256': digest(scaler_path),
        }
        self.model_id = sha256(json.dumps(self.metadata, sort_keys=True).encode()).hexdigest()[:16]
        self.metadata['model_id'] = self.model_id

    def predict(self, raw, *, compare_rf=True):
        raw = validate_samples(raw, LEADS, minimum=WINDOW)
        # A single inference lock also keeps timings free of competing model calls.
        with self.lock, torch.inference_mode():
            start = perf_counter()
            clean = denoise(raw, SAMPLE_RATE, self.preprocessing)
            windows = np.stack([block for _, valid, block in segment_windows(clean, WINDOW, .5) if valid == WINDOW])
            normalized = (windows - self.mean) / self.scale
            if not np.isfinite(normalized).all():
                raise InputError('The input amplitude produces non-finite normalized values.')
            tensor = torch.from_numpy(normalized)
            preprocessed = perf_counter()
            per_seed = [m.all_segments(tensor, INFERENCE_CHUNK)[0].numpy() for m in self.models]
            cnn_probability = np.mean(per_seed, axis=0)
            cnn_done = perf_counter()
            rf_result = None
            rf_feature_ms, rf_predict_ms = 0., 0.
            if compare_rf:
                summary, _, _, _ = measure_record(raw, SAMPLE_RATE, self.rf_params)
                frame = pd.DataFrame([summary])[self.rf_columns]
                features_done = perf_counter()
                rf_probability = np.mean([f.predict_proba(frame)[0] for f in self.forests], axis=0)
                rf_result = probability_result(rf_probability)
                rf_feature_ms = (features_done - cnn_done) * 1000
                rf_predict_ms = (perf_counter() - features_done) * 1000
            end = perf_counter()
        return {
            'model_id': self.model_id, 'seeds': list(self.seeds),
            'sample_rate': SAMPLE_RATE, 'samples': len(raw), 'duration_s': len(raw) / SAMPLE_RATE,
            'windows': len(windows), 'unused_tail_samples': (len(raw) - WINDOW) % (WINDOW // 2),
            'cnn': probability_result(cnn_probability), 'random_forest': rf_result,
            'agreement': None if rf_result is None else rf_result['label'] == probability_result(cnn_probability)['label'],
            'timing_ms': {'preprocessing': (preprocessed - start) * 1000,
                          'cnn_inference': (cnn_done - preprocessed) * 1000,
                          'rf_features': rf_feature_ms, 'rf_inference': rf_predict_ms,
                          'server_processing': (end - start) * 1000},
            'protocol': {'scope': 'record-level', 'preprocessing': self.preprocessing,
                         'window_samples': WINDOW, 'overlap': .5, 'signal_unit': UNIT,
                         'probabilities_calibrated': False},
        }


class DatasetCatalog:
    """Complete source catalog, retaining cohort boundaries and supported labels."""
    def __init__(self):
        metadata = json.loads((CACHE / 'patients.json').read_text())
        # Keep the original development aliases stable when adding other cohorts.
        records = [p for pool in ['development', 'test', 'summit', 'unknown']
                   for p in sorted(metadata, key=lambda p: p['hospital_id']) if p['pool'] == pool]
        self.records = {f'ECG-{i + 1:03}': p for i, p in enumerate(records)}
        segments = pd.concat([pd.read_csv(CACHE / pool / 'segments.csv', dtype={'hospital_id': str})
                              for pool in ['development', 'test']])
        self.window_counts = segments.groupby('hospital_id').size().to_dict()
        raw_ids = {p.stem for p in (ROOT / 'PVCVTRawECGData').glob('*.csv')}
        if raw_ids != {p['hospital_id'] for p in records}:
            raise RuntimeError('The metadata catalog and raw dataset files do not match.')

    def summary(self):
        counts = {pool: sum(p['pool'] == pool for p in self.records.values())
                  for pool in ['development', 'test', 'summit', 'unknown']}
        return {'total': len(self.records), 'eligible': counts['development'] + counts['test'], **counts}

    def load(self, code):
        if code not in self.records:
            raise InputError('Dataset recording not found.')
        record = self.records[code]
        if record['pool'] == 'summit':
            raise InputError('Summit recordings are outside the historical model cohort.')
        if record['pool'] == 'unknown':
            raise InputError('The fine sublocation is missing; this recording is outside the historical model cohort.')
        hid = record['hospital_id']
        return pd.read_csv(ROOT / f'PVCVTRawECGData/{hid}.csv', usecols=LEADS)[LEADS].to_numpy(float)

    def listing(self):
        return [{'id': code, 'title': f'ECG recording {i + 1:03}',
                 'cohort': p['pool'], 'eligible': p['pool'] in ['development', 'test'],
                 'reason': {'summit': 'Summit: outside the historical model cohort', 'unknown': 'Fine sublocation missing; outside the historical model cohort'}.get(p['pool']),
                 'windows': int(self.window_counts[p['hospital_id']]) if p['hospital_id'] in self.window_counts else None}
                for i, (code, p) in enumerate(self.records.items())]
