"""Check source/cache identity, patient isolation, and recompute all OOF scores.

CPU chunk-four replay independently checks the GPU-generated CNN probabilities.
No fitting, model selection, or threshold changes occur here.
"""
import json
import joblib
import numpy as np
import pandas as pd
import torch

from src.artifacts import read_json, sha256_file, write_json
from research_v4.data import PatientBags
from research_v4.training import predict
from research_v14_ablation.models import build
from research_v11.morphology import columns_for
from .run import DEFAULT, data, directory, protocol, scores, validate_splits, verify


def main():
    run = directory(DEFAULT); verify(run); p = protocol()
    patients = pd.read_csv(run / 'patients.csv', dtype={'hospital_id': str})
    splits = read_json(run / 'splits.json')
    validate_splits(splits, patients.hospital_id)
    for name, digest in read_json(run / 'data/manifest.json')['files'].items():
        if sha256_file(run / 'data' / name) != digest:
            raise RuntimeError('Prepared cache changed')
    checked = 0
    for path in run.glob('outer_*/**/scaler/provenance.json'):
        provenance = read_json(path); case = read_json(path.parent.parent / 'identity.json')
        assert provenance['spec']['fit_patient_ids'] == case['train']
        assert not set(case['train']) & set(case['validation'])
        outer = next(s for s in splits if 'outer_' + str(s['outer']) == path.relative_to(run).parts[0])
        assert not set(case['train']) & set(outer['test_ids'])
        assert sha256_file(path.parent / 'scaler.joblib') == provenance['sha256']
        checked += 1
    frame = pd.read_csv(run / 'reports/outer_oof.csv', dtype={'hospital_id': str})
    assert len(frame) == 334 and not frame.hospital_id.duplicated().any()
    assert set(frame.hospital_id) == set(patients.hospital_id)
    summary = pd.read_csv(run / 'reports/metrics.csv')
    for family in ['cnn', 'rf']:
        mean = frame[[f'{family}_seed_{s}' for s in range(42, 47)]].mean(axis=1)
        # Original CNN aggregation is float32; CSV parsing/this mean are float64.
        # Require class parity as well as a tolerance at float32 rounding scale.
        tolerance = 2e-7 if family == 'cnn' else 1e-12
        np.testing.assert_allclose(mean, frame[f'{family}_probability_RVOT'], atol=tolerance, rtol=0)
        assert np.array_equal(mean > .5, frame[f'{family}_probability_RVOT'] > .5)
        recomputed = scores(frame.true_label, frame[f'{family}_probability_RVOT'])
        stored = summary[(summary['subset'] == 'all') & (summary.model == family)].iloc[0]
        assert all(abs(v-stored[k]) < 1e-12 for k, v in recomputed.items())
    X, table, features = data(run)
    torch.set_num_threads(4)
    max_cnn, max_rf, class_matches = 0., 0., 0
    with torch.inference_mode():
        for outer in splits:
            base = run / f'outer_{outer["outer"]}'
            reference = pd.read_csv(base / 'test_predictions.csv', dtype={'hospital_id': str}).set_index('hospital_id')
            cnn_probs, rf_probs = [], []
            for seed in p['training']['outer_seeds']:
                folder = base / 'refit/cnn' / f'seed_{seed}'
                scaler = joblib.load(folder / 'scaler/scaler.joblib')
                model = build('cnn_only', p['cnn']).eval()
                model.load_state_dict(torch.load(folder / 'model.pth', map_location='cpu', weights_only=True))
                ids, y, probability, _ = predict(model, PatientBags(X, table, outer['test_ids'], scaler),
                                                torch.device('cpu'), 4)
                target = reference.loc[ids, f'cnn_seed_{seed}'].to_numpy()
                np.testing.assert_allclose(probability[:, 1], target, atol=2e-6, rtol=0)
                max_cnn = max(max_cnn, float(np.max(np.abs(probability[:, 1]-target))))
                cnn_probs.append(probability[:, 1])
                rf = joblib.load(base / 'refit/rf' / f'seed_{seed}/model.joblib')
                rf.named_steps['forest'].n_jobs = 1
                rprob = rf.predict_proba(features.loc[ids, columns_for('morphology_rr')])[:, 1]
                rtarget = reference.loc[ids, f'rf_seed_{seed}'].to_numpy()
                np.testing.assert_allclose(rprob, rtarget, atol=1e-12, rtol=0)
                max_rf = max(max_rf, float(np.max(np.abs(rprob-rtarget))))
                rf_probs.append(rprob)
                assert np.array_equal(y, reference.loc[ids, 'true_label'])
            for family, values in [('cnn', cnn_probs), ('rf', rf_probs)]:
                predicted = np.mean(values, axis=0) > .5
                expected = reference.loc[ids, f'{family}_probability_RVOT'].to_numpy() > .5
                assert np.array_equal(predicted, expected)
            class_matches += len(ids)
            print(f'AUDIT CPU outer={outer["outer"]}: model and label parity passed', flush=True)
    result = {'passed': True, 'scalers_checked': checked, 'unique_patients': len(frame),
              'cache_and_source_hashes_verified': True, 'patient_partitions_verified': True,
              'metrics_recomputed': True, 'ensemble_means_verified': True,
              'cnn_serialized_mean_rounding_tolerance': 2e-7,
              'cpu_replay_patients': class_matches, 'cnn_max_probability_delta': max_cnn,
              'rf_max_probability_delta': max_rf, 'class_parity_both_models': True}
    write_json(run / 'reports/independent_audit.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
