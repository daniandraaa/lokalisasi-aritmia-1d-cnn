"""Full-cohort deployment adapter, gated on completed nested and final fits.

The historical inference engine remains available and unchanged.
"""
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from src.artifacts import ROOT, canonical_hash, read_json, sha256_file
from src.data import segment_windows
from research_v2.data import denoise
from research_v11.morphology import measure_record
from research_v14_ablation.models import build
from research_agers2026.run import verify
from .engine import CACHE, LEADS, SAMPLE_RATE, WINDOW, UNIT, probability_result, validate_samples
from .benchmark import BenchmarkService, METRIC_LABELS, scores


class RevisionInferenceEngine:
    def __init__(self, run, seeds=None):
        self.run = Path(run).resolve()
        completion = self.run / 'deployment/complete.json'
        if not completion.exists() or not (self.run / 'reports/complete.json').exists():
            raise RuntimeError('The revised model is not ready: complete nested evaluation and deployment fits first.')
        verify(self.run)
        done = read_json(completion)
        manifest_path = self.run / 'deployment/manifest.json'
        if sha256_file(manifest_path) != done['manifest_sha256']:
            raise RuntimeError('The revised model manifest checksum has changed.')
        m = read_json(manifest_path); identity = {k: v for k, v in m.items() if k != 'model_id'}
        if canonical_hash(identity)[:16] != m['model_id']:
            raise RuntimeError('The revised model identity has changed.')
        self.seeds = tuple(m['seeds'])
        if seeds is not None and tuple(seeds) != self.seeds:
            raise ValueError('The revised model uses all five evaluated seeds.')
        self.lock = Lock(); self.window_chunk = m['inference']['window_chunk']
        torch.set_num_threads(m['inference']['cnn_threads'])
        scaler_path = self.run / m['scaler']['path']
        if sha256_file(scaler_path) != m['scaler']['sha256']:
            raise RuntimeError('The revised scaler checksum has changed.')
        scaler = joblib.load(scaler_path)
        self.mean = np.asarray(scaler.mean_, np.float32)[:, None]
        self.scale = np.asarray(scaler.scale_, np.float32)[:, None]
        self.preprocessing = m['signal']['preprocessing']
        self.rf_params = yaml.safe_load((ROOT / 'research_v11/protocol.yaml').read_text())
        self.rf_columns = m['feature_columns']; self.models, self.forests = [], []
        for artifact in m['artifacts']:
            path = self.run / artifact['path']
            if sha256_file(path) != artifact['sha256']:
                raise RuntimeError('The revised model checksum has changed.')
            if artifact['family'] == 'cnn':
                model = build('cnn_only', m['cnn_config']).eval()
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); self.models.append(model)
            else:
                model = joblib.load(path)
                if model.classes_.tolist() != [0, 1]:
                    raise RuntimeError('The revised RF class order has changed.')
                model.named_steps['forest'].n_jobs = 1; self.forests.append(model)
        if len(self.models) != 5 or len(self.forests) != 5:
            raise RuntimeError('The revised ensemble must contain five CNNs and five Random Forests.')
        self.model_id = m['model_id']
        self.metadata = {'name': '1D CNN', 'architecture': 'cnn_only', 'model_id': self.model_id,
                         'scenario': m['selection']['cnn']['candidate']['id'],
                         'seeds': list(self.seeds), 'model_count': len(self.models),
                         'parameters_per_model': sum(p.numel() for p in self.models[0].parameters()),
                         'sample_rate': SAMPLE_RATE, 'leads': LEADS, 'window_samples': WINDOW,
                         'signal_unit': UNIT, 'training_patients': m['cohort_patients'],
                         'evaluation': 'nested_5_outer_3_inner_full334', 'window_chunk': self.window_chunk,
                         'preprocessing_mode': 'whole_record_noncausal', 'artifacts': m['artifacts'],
                         'probabilities_calibrated': False}
        self.manifest = m

    def predict(self, raw, *, compare_rf=True):
        raw = validate_samples(raw, LEADS, minimum=WINDOW)
        with self.lock, torch.inference_mode():
            start = perf_counter()
            clean = denoise(raw, SAMPLE_RATE, self.preprocessing)
            windows = np.stack([b for _, valid, b in segment_windows(clean, WINDOW, .5) if valid == WINDOW])
            normalized = (windows-self.mean)/self.scale
            if not np.isfinite(normalized).all():
                raise ValueError('The revised normalized input contains non-finite values.')
            tensor = torch.from_numpy(normalized); ready = perf_counter()
            pc = np.mean([m.all_segments(tensor, self.window_chunk)[0].numpy() for m in self.models], axis=0)
            cnn_done = perf_counter(); rf_result = None; rf_feature_ms = rf_predict_ms = 0.
            if compare_rf:
                row, _, _, _ = measure_record(raw, SAMPLE_RATE, self.rf_params)
                frame = pd.DataFrame([row])[self.rf_columns]; features_done = perf_counter()
                pr = np.mean([f.predict_proba(frame)[0] for f in self.forests], axis=0)
                rf_result = probability_result(pr)
                rf_feature_ms = 1000*(features_done-cnn_done); rf_predict_ms = 1000*(perf_counter()-features_done)
            end = perf_counter()
        return {'model_id': self.model_id, 'seeds': list(self.seeds), 'sample_rate': SAMPLE_RATE,
                'samples': len(raw), 'duration_s': len(raw)/SAMPLE_RATE, 'windows': len(windows),
                'unused_tail_samples': (len(raw)-WINDOW) % (WINDOW//2),
                'cnn': probability_result(pc), 'random_forest': rf_result,
                'agreement': None if rf_result is None else rf_result['label'] == probability_result(pc)['label'],
                'timing_ms': {'preprocessing': 1000*(ready-start), 'cnn_inference': 1000*(cnn_done-ready),
                              'rf_features': rf_feature_ms, 'rf_inference': rf_predict_ms,
                              'server_processing': 1000*(end-start)},
                'protocol': {'scope': 'record-level', 'preprocessing': self.preprocessing, 'window_samples': WINDOW,
                             'overlap': .5, 'signal_unit': UNIT, 'window_chunk': self.window_chunk,
                             'probabilities_calibrated': False}}


class RevisionDatasetCatalog:
    def __init__(self, run):
        self.run = Path(run)
        patients = pd.read_csv(self.run / 'patients.csv', dtype={'hospital_id': str}).set_index('hospital_id')
        legacy = read_json(CACHE / 'patients.json')
        ordered = [r for pool in ['development', 'test', 'summit', 'unknown']
                   for r in sorted(legacy, key=lambda r: r['hospital_id']) if r['pool'] == pool]
        if set(patients.index) != {r['hospital_id'] for r in ordered} or len(patients) != 334:
            raise RuntimeError('The revised catalog coverage has changed.')
        self.records = {f'ECG-{i+1:03}': {'hospital_id': r['hospital_id'], 'pool': 'nested',
                         'historical_pool': r['pool'], 'label': int(patients.loc[r['hospital_id'], 'label'])}
                        for i, r in enumerate(ordered)}
        segments = pd.read_csv(self.run / 'data/segments.csv', dtype={'hospital_id': str})
        self.window_counts = segments.groupby('hospital_id').size().to_dict()

    def summary(self):
        return {'total': len(self.records), 'eligible': len(self.records), 'evaluation': 'nested',
                'development': len(self.records), 'test': 0, 'summit': 0, 'unknown': 0}

    def listing(self):
        return [{'id': code, 'title': f'ECG recording {i+1:03}', 'cohort': 'nested', 'eligible': True,
                 'reason': None, 'windows': int(self.window_counts[r['hospital_id']])}
                for i, (code, r) in enumerate(self.records.items())]

    def load(self, code):
        if code not in self.records:
            from .engine import InputError
            raise InputError('Dataset recording not found.')
        hid = self.records[code]['hospital_id']
        return pd.read_csv(ROOT / f'PVCVTRawECGData/{hid}.csv', usecols=LEADS)[LEADS].to_numpy(float)


class RevisionBenchmarkService(BenchmarkService):
    @lru_cache(maxsize=1)
    def evaluation(self):
        run = self.engine.run
        if not (run / 'reports/complete.json').exists():
            raise RuntimeError('The nested evaluation summary is incomplete.')
        frame = pd.read_csv(run / 'reports/outer_oof.csv', dtype={'hospital_id': str})
        if len(frame) != 334 or frame.hospital_id.duplicated().any():
            raise RuntimeError('OOF coverage has changed.')
        from sklearn.metrics import confusion_matrix
        models = {}
        for name, family in [('cnn', 'cnn'), ('random_forest', 'rf')]:
            probability = frame[f'{family}_probability_RVOT'].to_numpy()
            models[name] = {'metrics': {k: {'value': v, 'sd': None} for k, v in scores(frame.true_label, probability).items()},
                             'confusion_matrix': confusion_matrix(frame.true_label, probability>.5, labels=[0, 1]).tolist(),
                             'confusion_observations': len(frame)}
        artifacts = self.engine.manifest['artifacts']
        return {'model_id': self.engine.model_id, 'metric_labels': METRIC_LABELS, 'class_order': ['LVOT', 'RVOT'],
                'ensemble_seeds': list(self.engine.seeds), 'holdout_seeds': list(self.engine.seeds),
                'model_info': {'cnn': {'label': '1D CNN', 'parameters_per_model': self.engine.metadata['parameters_per_model'],
                                       'artifact_bytes': sum(a['bytes'] for a in artifacts if a['family']=='cnn')},
                               'random_forest': {'label': 'Random Forest', 'trees_per_model': 500, 'features': len(self.engine.rf_columns),
                                                'artifact_bytes': sum(a['bytes'] for a in artifacts if a['family']=='rf')}},
                'scopes': {'cv': {'label': 'Nested cross-validation', 'patients': len(frame), 'models': models,
                                  'description': '334 patients; 5 outer folds and 3 inner folds for configuration selection. Scores use one OOF ensemble prediction per patient, with five seeds per ensemble.',
                                  'confusion_note': 'Rows = source labels; columns = predictions. There are 334 unique patients, with one OOF prediction per patient.'}},
                'limitations': 'Single-center internal evaluation. The deployed model was trained on all 334 recordings; predictions on selected recordings are not an independent evaluation.',
                'source_artifacts': [{'file': str((run / name).relative_to(ROOT)), 'sha256': sha256_file(run / name)}
                                     for name in ['reports/outer_oof.csv', 'reports/complete.json', 'deployment/manifest.json']]}
