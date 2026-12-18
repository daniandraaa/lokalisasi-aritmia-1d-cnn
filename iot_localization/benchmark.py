"""Read frozen patient-level evaluations and measure the running inference stack."""
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import platform
from threading import Lock
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from .engine import CNN_RUN, RF_RUN, ROOT, InputError, digest

# CV with early stopping on an inner validation split (outer fold scored only); the GAN of each fold saw inner-training patients only.
NESTED_RUN = ROOT / 'results/agers_revision/nested_cv_innergan'
# Reviewer revision (docs/revisi/PRAREGISTRASI_REVISI_REVIEWER_AGERS_20261112.md): tuned XGBoost on the RF features,
# and the deployed CNN configuration trained without GAN augmentation under the same inner-validation protocol.
XGB_RUN = ROOT / 'results/agers_revision/xgb_tuned'
NO_GAN_RUNS = {'cnn_nogan': ROOT / 'results/agers_revision/nested_cv_g04_nogan',
               'cnn_g00': ROOT / 'results/agers_revision/nested_cv_g00'}

METRIC_LABELS = {
    'accuracy': 'Accuracy', 'f1': 'Macro-F1', 'auc': 'ROC-AUC',
    'balanced_accuracy': 'Balanced accuracy', 'precision_macro': 'Macro-precision',
    'recall_macro': 'Macro-recall', 'sensitivity_LVOT': 'LVOT sensitivity',
    'sensitivity_RVOT': 'RVOT sensitivity',
}


def scores(truth, probability):
    prediction = (np.asarray(probability) > .5).astype(int)
    return {'accuracy': float(accuracy_score(truth, prediction)),
            'f1': float(f1_score(truth, prediction, average='macro', labels=[0, 1], zero_division=0)),
            'auc': float(roc_auc_score(truth, probability)),
            'balanced_accuracy': float(balanced_accuracy_score(truth, prediction)),
            'precision_macro': float(precision_score(truth, prediction, average='macro', labels=[0, 1], zero_division=0)),
            'recall_macro': float(recall_score(truth, prediction, average='macro', labels=[0, 1], zero_division=0)),
            'sensitivity_LVOT': float(recall_score(truth, prediction, pos_label=0, zero_division=0)),
            'sensitivity_RVOT': float(recall_score(truth, prediction, pos_label=1, zero_division=0))}


def read_predictions(path):
    frame = pd.read_csv(path, dtype={'hospital_id': str}).sort_values('hospital_id').set_index('hospital_id')
    if frame.index.has_duplicates or set(frame.true_label.unique()) != {0, 1}:
        raise RuntimeError('Invalid patient identifiers or classes in the evaluation predictions.')
    values = frame.probability_RVOT.to_numpy()
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise RuntimeError('Invalid probabilities in the evaluation artifact.')
    return frame


class BenchmarkService:
    def __init__(self, engine, catalog, output):
        self.engine, self.catalog, self.output = engine, catalog, Path(output)
        self.measurement_lock = Lock()
        self.latest = None

    @lru_cache(maxsize=1)
    def evaluation(self):
        choices = json.loads((CNN_RUN / 'reports/ablation_selection.json').read_text())['choices']['cnn_only']
        scenario = choices['scenario']
        # G04 is the frozen selected CNN configuration; fail if the source changes.
        if scenario != 'G04':
            raise RuntimeError('The evaluation CNN configuration differs from the application model.')
        source_files = []
        rf_cv = lambda fold, seed: RF_RUN / f'cv/random_forest/standar/fold_{fold}/seed_{seed}/validation_predictions.csv'
        xgb_cv = lambda fold, seed: XGB_RUN / f'cv/fold_{fold}/seed_{seed}/validation_predictions.csv'
        nested_cnn = lambda fold, seed: NESTED_RUN / f'fold_{fold}/seed_{seed}/outer_predictions.csv'
        nested = self.cross_validation({'cnn': nested_cnn, 'random_forest': rf_cv, 'xgboost': xgb_cv}, source_files)
        screening = self.cross_validation({'cnn': lambda fold, seed: CNN_RUN / f'ablgrid/cnn_only/{scenario}/fold_{fold}/seed_{seed}/validation_predictions.csv',
                                           'random_forest': rf_cv, 'xgboost': xgb_cv}, source_files)
        ablation = self.cross_validation({'cnn': nested_cnn, **{name: (lambda fold, seed, run=run: run / f'fold_{fold}/seed_{seed}/outer_predictions.csv')
                                                                 for name, run in NO_GAN_RUNS.items()}, 'random_forest': rf_cv}, source_files)

        holdout = {}
        reference = None
        holdout_paths = {'cnn': lambda seed: CNN_RUN / f'abltest/cnn_only/seed_{seed}/patient_predictions.csv',
                         'random_forest': lambda seed: RF_RUN / f'test/random_forest/seed_{seed}/patient_predictions.csv',
                         'xgboost': lambda seed: XGB_RUN / f'holdout/seed_{seed}/patient_predictions.csv'}
        for name, holdout_path in holdout_paths.items():
            frames = []
            for seed in self.engine.seeds:
                path = holdout_path(seed)
                frame = read_predictions(path)
                if reference is None:
                    reference = frame
                if not frame.index.equals(reference.index) or not frame.true_label.equals(reference.true_label):
                    raise RuntimeError('Hold-out patients or labels differ across models or seeds.')
                frames.append(frame)
                source_files.append(path)
            probability = np.mean([frame.probability_RVOT.to_numpy() for frame in frames], axis=0)
            matrix = confusion_matrix(reference.true_label, probability > .5, labels=[0, 1])
            holdout[name] = {'metrics': {key: {'value': value, 'sd': None} for key, value in scores(reference.true_label, probability).items()},
                             'confusion_matrix': matrix.tolist(), 'confusion_observations': int(matrix.sum())}
        if len(reference) != 59:
            raise RuntimeError('The hold-out no longer contains 59 patients.')
        forests = self.engine.forests
        payload = {
            'model_id': self.engine.model_id, 'metric_labels': METRIC_LABELS, 'class_order': ['LVOT', 'RVOT'],
            'holdout_seeds': list(self.engine.seeds),
            'model_info': {'cnn': {'label': '1D CNN', 'scenario': scenario,
                                   'parameters_per_model': self.engine.metadata['parameters_per_model'],
                                   'artifact_bytes': sum((CNN_RUN / f'ablfinal/cnn_only/seed_{s}/model.pth').stat().st_size for s in self.engine.seeds)},
                           'random_forest': {'label': 'Random Forest', 'trees_per_model': len(forests[0].named_steps['forest'].estimators_),
                                             'features': len(self.engine.rf_columns),
                                             'artifact_bytes': sum((RF_RUN / f'final/random_forest/seed_{s}/model.joblib').stat().st_size for s in self.engine.seeds)},
                           'xgboost': {'label': 'XGBoost (tuned)', 'features': len(self.engine.rf_columns),
                                       'artifact_bytes': sum((XGB_RUN / f'final/seed_{s}.json').stat().st_size for s in self.engine.seeds)},
                           'cnn_nogan': {'label': '1D CNN · G04 without GAN', 'artifact_bytes': None},
                           'cnn_g00': {'label': '1D CNN · G00 without GAN', 'artifact_bytes': None}},
            'scopes': {
                'holdout': {'label': 'Historical hold-out', 'patients': 59, 'models': holdout,
                            'description': f'The same 59 patients; probabilities are averaged across {len(self.engine.seeds)} seeds per model. Saved results, without retraining.',
                            'confusion_note': 'Rows = true labels; columns = predictions. One prediction per patient.'},
                'cv': {'label': 'Development CV · inner-validation early stopping', 'patients': 230, 'models': nested,
                       'description': '230 patients; 5 folds × 3 seeds. Mean ± SD across 15 fits. Early stopping used an inner validation split of each training fold; the outer fold was scored only. Configuration selection was non-nested.',
                       'confusion_note': 'Rows = true labels; columns = predictions. There are 690 OOF observations: 230 patients × 3 seeds, representing 230 unique patients.'},
                'cv_screening': {'label': 'Development CV · screening run (optimistic)', 'patients': 230, 'models': screening,
                                 'description': 'Configuration screening only: early stopping and checkpoint selection used the scored outer fold, so these CNN values are optimistic. Not the reported CV result.',
                                 'confusion_note': 'Rows = true labels; columns = predictions. There are 690 OOF observations: 230 patients × 3 seeds, representing 230 unique patients.'},
                'cv_augmentation': {'label': 'Development CV · GAN augmentation ablation', 'patients': 230, 'models': ablation,
                                    'description': 'Same inner-validation protocol, splits, and seeds; only the synthetic training windows differ. G04 with GAN is the deployed configuration; it was selected before this ablation and is not replaced. GAN augmentation showed no consistent or significant improvement.',
                                    'confusion_note': 'Rows = true labels; columns = predictions. There are 690 OOF observations: 230 patients × 3 seeds, representing 230 unique patients.'},
            },
            'limitations': 'The CNN configuration was chosen in a non-nested screening run; Random Forest uses a standard configuration and XGBoost was tuned inside each training fold on the same 132 features. Differences in macro-F1 are not statistically significant; the CNN advantage is limited to AUC and Brier score.',
            'source_artifacts': [{'file': str(path.relative_to(CNN_RUN.parents[2])), 'sha256': digest(path)} for path in dict.fromkeys(source_files)],
        }
        return payload

    @staticmethod
    def cross_validation(model_paths, source_files):
        """model_paths: {name: (fold, seed) -> prediction CSV}; all models must score the same patients per fold."""
        cv_rows, cv_truth, cv_probs = {name: [] for name in model_paths}, {}, {}
        all_cv_ids = set()
        for fold in range(1, 6):
            for seed in [42, 43, 44]:
                paths = {name: path(fold, seed) for name, path in model_paths.items()}
                frames = {name: read_predictions(path) for name, path in paths.items()}
                reference = next(iter(frames.values()))
                if any(not f.index.equals(reference.index) or not f.true_label.equals(reference.true_label) for f in frames.values()):
                    raise RuntimeError('The cross-validation patients and labels are not paired across models.')
                all_cv_ids.update(reference.index)
                for name, frame in frames.items():
                    cv_rows[name].append(scores(frame.true_label, frame.probability_RVOT))
                    cv_truth.setdefault((name, seed), []).extend(frame.true_label.tolist())
                    cv_probs.setdefault((name, seed), []).extend(frame.probability_RVOT.tolist())
                    source_files.append(paths[name])
        if len(all_cv_ids) != 230:
            raise RuntimeError('Cross-validation coverage is no longer 230 patients.')
        cv_models = {}
        for name, rows in cv_rows.items():
            matrix = sum((confusion_matrix(cv_truth[name, seed], np.asarray(cv_probs[name, seed]) > .5, labels=[0, 1])
                          for seed in [42, 43, 44]), np.zeros((2, 2), dtype=int))
            cv_models[name] = {'metrics': {key: {'value': float(np.mean([r[key] for r in rows])),
                                               'sd': float(np.std([r[key] for r in rows], ddof=1))}
                                           for key in METRIC_LABELS},
                               'confusion_matrix': matrix.tolist(), 'confusion_observations': int(matrix.sum())}
        return cv_models

    def measure(self, spec):
        code, repeats = spec.get('recording_id'), spec.get('repeats', 10)
        if type(repeats) is not int or not 3 <= repeats <= 20:
            raise InputError('Use 3 to 20 measurement repetitions.')
        if not isinstance(code, str):
            raise InputError('Select a dataset recording to measure processing efficiency.')
        # Reject concurrent benchmarks rather than silently queuing two workloads.
        if not self.measurement_lock.acquire(blocking=False):
            raise InputError('Another efficiency measurement is already running.')
        try:
            raw = self.catalog.load(code)
            self.engine.predict(raw, compare_rf=True)  # one unreported warm-up
            rows = []
            for _ in range(repeats):
                times = self.engine.predict(raw, compare_rf=True)['timing_ms']
                rows.append({**times, 'cnn_pipeline': times['preprocessing'] + times['cnn_inference'],
                             'rf_pipeline': times['rf_features'] + times['rf_inference']})
            keys = ['preprocessing', 'cnn_inference', 'rf_features', 'rf_inference', 'cnn_pipeline', 'rf_pipeline', 'server_processing']
            aggregates = {key: {'mean_ms': float(np.mean([r[key] for r in rows])),
                                'p50_ms': float(np.median([r[key] for r in rows])),
                                'p95_ms': float(np.percentile([r[key] for r in rows], 95))} for key in keys}
            cnn_ms, rf_ms = aggregates['cnn_pipeline']['p50_ms'], aggregates['rf_pipeline']['p50_ms']
            result = {'id': uuid4().hex, 'created_at': datetime.now(timezone.utc).isoformat(),
                      'recording_id': code, 'model_id': self.engine.model_id, 'seeds': list(self.engine.seeds),
                      'repeats': repeats, 'warmups': 1, 'samples': len(raw), 'duration_s': len(raw) / 2000,
                      'device': 'CPU', 'machine': platform.machine(), 'timing_ms': aggregates,
                      'rf_over_cnn_pipeline_ratio': rf_ms / cnn_ms,
                      'cnn_recordings_per_second': 1000 / cnn_ms, 'rf_recordings_per_second': 1000 / rf_ms,
                      'scope': 'Local processing of the selected recording; excludes CSV reading, acquisition, serialization, network transfer, and dashboard rendering.',
                      'raw_timings_ms': rows, 'model_manifest': self.engine.metadata}
            self.output.mkdir(parents=True, exist_ok=True)
            path = self.output / f"{result['id']}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False))
            self.latest = result
            return result
        finally:
            self.measurement_lock.release()
