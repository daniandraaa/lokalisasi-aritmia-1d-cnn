"""Independent provenance and optional CPU-replay audit of the GAN follow-up."""
import argparse
import gc
import json
import joblib
import numpy as np
import pandas as pd
import torch
from src.artifacts import read_json, sha256_file, write_json
from research_v4.data import PatientBags
from research_v4.training import predict
from research_v14_ablation.models import build
from . import run as baseline
from . import gan


def audit(run, replay=False):
    frozen = gan.verify(run); plans = read_json(run / 'plans.json')
    splits = read_json(gan.source() / 'splits.json')
    X, table, _, patients, _ = gan.get_data()
    # Derive condition membership again from source columns, without scope_plan.
    mapping = {}
    for row in patients.itertuples():
        if row.LeftRight == 'Left': value = 0
        elif pd.isna(row.Sublocation): value = -1
        elif row.Sublocation in {'LC','AC','RC'}: value = 1
        elif row.Sublocation in {'PosteriorSeptal','AnteriorSeptal','FreeWall','RVOTOther'}: value = 2
        else: raise AssertionError('Unknown source condition')
        mapping[row.hospital_id] = value
    checked, trained, passed = 0, 0, 0; quality_scopes = {}
    for name, plan in plans.items():
        outer = splits[plan['outer']-1]
        if plan['inner']:
            inner = outer['inners'][plan['inner']-1]
            expected_train = set(inner['train_ids']); blocked = set(inner['validation_ids']) | set(outer['test_ids'])
        else:
            expected_train = set(outer['train_ids']); blocked = set(outer['test_ids'])
        fit, reference = set(plan['gan_fit_ids']), set(plan['gan_reference_ids'])
        excluded = {h for h in expected_train if mapping[h] < 0}
        assert set(plan['classifier_training_ids']) == expected_train
        assert set(plan['blocked_ids']) == blocked
        assert not fit & reference and not (fit | reference) & blocked
        assert (fit | reference | excluded) == expected_train
        assert set(plan['ineligible_missing_fine_RVOT_ids']) == excluded
        assert all(mapping[h] >= 0 for h in fit | reference)
        folder = run / name; prepared = read_json(folder / 'prepared.json')
        gan.check_files(folder, prepared)
        assert prepared['experiment_hash'] == frozen['experiment_hash']
        assert prepared['scope'] == plan
        scale = read_json(folder / 'scale.json')
        assert set(scale['fit_patient_ids']) == fit and not scale['reference_patients_used_for_scale']
        rms = []
        for prefix, ids in [('fit',fit), ('reference',reference)]:
            rows = pd.read_csv(folder / f'{prefix}_rows.csv', dtype={'hospital_id': str})
            assert set(rows.hospital_id) == ids
            assert np.array_equal(table.iloc[rows.segment_index].hospital_id.to_numpy(), rows.hospital_id)
            assert np.array_equal(rows.label, rows.hospital_id.map(mapping))
            assert np.allclose(rows.groupby('hospital_id').weight.sum(), 1.)
            assert rows.groupby('hospital_id').size().le(3).all()
            if prefix == 'fit':
                for _, group in rows.groupby('hospital_id'):
                    values = np.asarray(X[group.segment_index.to_numpy()], dtype=np.float64)
                    rms.append(float(np.sqrt(np.mean(values*values))))
        assert np.isclose(scale['scale'], np.median(rms), atol=0, rtol=1e-12)
        if (folder / 'trained.json').exists():
            marker = read_json(folder / 'trained.json'); gan.check_files(folder, marker)
            assert marker['epochs'] == gan.recipe()['training']['epochs']; trained += 1
        if (folder / 'quality.json').exists():
            quality = read_json(folder / 'quality.json'); gan.check_files(folder, quality)
            quality_scopes[sha256_file(folder / 'quality.json')] = plan
            passed += int(quality['passed'])
            if quality['passed']:
                assert quality['numerical_screen']['passed'] and not quality['failed_families']
        checked += 1
    fit_count = 0; replayed = 0; max_delta = 0.; moments = {}
    for marker in sorted(run.glob('outer_*/**/cnn_gan/**/complete.json')):
        folder = marker.parent; result = read_json(marker); gan.check_files(folder, result)
        spec = read_json(folder / 'identity.json'); fit_ids = set(spec['train']); val = set(spec['validation'])
        scope = quality_scopes[spec['GAN_quality_sha256']]
        assert set(scope['classifier_training_ids']) == fit_ids
        assert not val & (set(scope['gan_fit_ids']) | set(scope['gan_reference_ids']))
        outer = splits[int(folder.relative_to(run).parts[0].split('_')[1])-1]
        assert not fit_ids & val and not (fit_ids | val) & set(outer['test_ids'])
        prov = read_json(folder / 'scaler/provenance.json')
        assert set(prov['spec']['fit_patient_ids']) == fit_ids
        assert prov['sha256'] == sha256_file(folder / 'scaler/scaler.joblib')
        scaler = joblib.load(folder / 'scaler/scaler.joblib')
        key = tuple(sorted(fit_ids))
        if key not in moments:
            indices = np.flatnonzero(table.hospital_id.isin(fit_ids).to_numpy())
            total = np.zeros(12); squared = np.zeros(12); count = 0
            for start in range(0, len(indices), 8):
                block = np.asarray(X[indices[start:start+8]], dtype=np.float64)
                total += block.sum(axis=(0,2)); squared += np.square(block).sum(axis=(0,2))
                count += len(block) * block.shape[2]
            mean = total / count; variance = squared / count - mean*mean
            moments[key] = mean, variance, count
        mean, variance, count = moments[key]
        np.testing.assert_allclose(scaler.mean_, mean, atol=1e-8, rtol=1e-7)
        np.testing.assert_allclose(scaler.var_, variance, atol=1e-8, rtol=1e-7)
        assert scaler.n_samples_seen_ == count
        histories = pd.read_csv(folder / 'history.csv')
        assert histories.synthetic_window_replacements.gt(0).all()
        fit_count += 1
    if (run / 'reports/complete.json').exists():
        assert checked == 20 and trained == 20 and passed == 20 and fit_count == 70
        gan.check_files(run / 'reports', read_json(run / 'reports/complete.json'))
        oof = pd.read_csv(run / 'reports/outer_oof.csv', dtype={'hospital_id': str}).set_index('hospital_id')
        assert len(oof) == 334 and oof.index.is_unique
        metrics = pd.read_csv(run / 'reports/metrics.csv')
        for family in ['cnn','cnn_gan','rf']:
            expected = baseline.scores(oof.true_label, oof[f'{family}_probability_RVOT'])
            recorded = metrics[(metrics.subset == 'all') & (metrics.model == family)].iloc[0]
            for key, value in expected.items(): assert np.isclose(value, recorded[key], atol=1e-12)
        if replay:
            torch.set_num_threads(4)
            for outer in splits:
                values = []
                for seed in baseline.protocol()['training']['outer_seeds']:
                    folder = run / f'outer_{outer["outer"]}/refit/cnn_gan/seed_{seed}'
                    scaler = joblib.load(folder / 'scaler/scaler.joblib')
                    model = build('cnn_only', baseline.protocol()['cnn'])
                    model.load_state_dict(torch.load(folder / 'model.pth', map_location='cpu', weights_only=True))
                    ids, y, probs, _ = predict(model, PatientBags(X, table, outer['test_ids'], scaler), torch.device('cpu'), 4)
                    saved = oof.loc[ids, f'cnn_gan_seed_{seed}'].to_numpy()
                    delta = float(np.max(np.abs(saved - probs[:,1])))
                    assert delta < 2e-5
                    assert np.array_equal(saved > .5, probs[:,1] > .5)
                    assert np.array_equal(y, oof.loc[ids,'true_label'])
                    max_delta = max(max_delta, delta); values.append(probs[:,1])
                    del model; gc.collect()
                average = np.mean(values, axis=0)
                assert np.array_equal(average > .5, oof.loc[ids,'cnn_gan_probability_RVOT'].to_numpy() > .5)
                replayed += len(ids)
    elif replay:
        raise RuntimeError('CPU replay requires all outer results')
    result = {'experiment_hash': frozen['experiment_hash'], 'passed': True, 'GAN_scopes_checked': checked,
              'GAN_trained': trained, 'GAN_QC_passed': passed, 'CNN_fits_checked': fit_count,
              'CPU_replayed_patients': replayed, 'CPU_MPS_max_probability_delta': max_delta,
              'all_results_complete': (run / 'reports/complete.json').exists(),
              'interpretation': 'provenance_audit_not_external_clinical_validation'}
    write_json(run / 'audit' / ('complete.json' if replay else 'preparation_progress.json'), result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=gan.DEFAULT); parser.add_argument('--replay', action='store_true')
    args = parser.parse_args(); audit(baseline.directory(args.run_id), args.replay)
