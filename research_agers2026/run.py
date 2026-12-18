"""Reproducible 5x3 patient-nested CNN/RF evaluation, without historical GAN reuse.

python -m research_agers2026.run prepare|smoke|run|status|report
Every fit can resume at a completed epoch. Outer labels never choose a model.
"""
import argparse
import gc
import importlib.metadata
import json
import platform
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader

from src.artifacts import (ROOT, canonical_hash, cpu_weights, lock, read_json, restore_rng,
                           rng_state, save_torch, seed_everything, sha256_file, write_json)
from src.preprocessing import fit_training_scaler
from research_v2.data import denoise
from research_v4.data import PatientBags, collate_bags
from research_v4.training import predict, train_epoch
from research_v11.morphology import columns_for, measure_record
from research_v14_ablation.models import build

PACKAGE = Path(__file__).resolve().parent
DEFAULT = '20261022_full334_nested_v1'


def protocol():
    return yaml.safe_load((PACKAGE / 'protocol.yaml').read_text())


def directory(name):
    if not name or Path(name).name != name or name in {'.', '..'}:
        raise ValueError('Run ID must be one directory name')
    return ROOT / 'results/agers_revision' / name


def identity(p):
    paths = [PACKAGE / 'protocol.yaml', PACKAGE / 'run.py', ROOT / 'src/artifacts.py',
             ROOT / 'src/preprocessing.py', ROOT / 'src/models/cnn.py',
             ROOT / 'research_v2/data.py', ROOT / 'research_v4/data.py',
             ROOT / 'research_v4/training.py', ROOT / 'research_v4/models.py',
             ROOT / 'research_v14_ablation/models.py', ROOT / 'research_v11/morphology.py',
             ROOT / 'research_v11/protocol.yaml', ROOT / 'research_v3/candidates.py',
             ROOT / 'research_v3/protocol.yaml']
    sources = sorted((ROOT / p['cohort']['signals']).glob('*.csv'))
    return {'protocol': p, 'metadata_sha256': sha256_file(ROOT / p['cohort']['metadata']),
            'raw_sha256': {q.stem: sha256_file(q) for q in sources},
            'code': {str(q.relative_to(ROOT)): sha256_file(q) for q in paths},
            'runtime': {'python': platform.python_version(), 'platform': platform.platform(),
                        'packages': {n: importlib.metadata.version(n) for n in
                                     ['torch', 'numpy', 'pandas', 'scikit-learn', 'scipy', 'PyWavelets']}}}


def verify(run):
    saved = read_json(run / 'protocol.json')
    actual = identity(protocol())
    if saved['identity'] != actual or saved['experiment_hash'] != canonical_hash(actual):
        raise RuntimeError('Frozen code/data/protocol/runtime changed; use a new run ID')
    return saved


def make_splits(patients, p):
    ids, y = patients.hospital_id.to_numpy(), patients.label.to_numpy()
    result = []
    for f, (train, test) in enumerate(StratifiedKFold(
            p['split']['outer_folds'], shuffle=True, random_state=p['split']['seed']).split(ids, y), 1):
        inners = []
        for k, (fit, val) in enumerate(StratifiedKFold(
                p['split']['inner_folds'], shuffle=True,
                random_state=p['split']['seed'] + f).split(ids[train], y[train]), 1):
            inners.append({'inner': k, 'train_ids': sorted(ids[train][fit].tolist()),
                           'validation_ids': sorted(ids[train][val].tolist())})
        result.append({'outer': f, 'train_ids': sorted(ids[train].tolist()),
                       'test_ids': sorted(ids[test].tolist()), 'inners': inners})
    validate_splits(result, ids)
    return result


def validate_splits(splits, ids):
    universe = set(ids)
    tested = []
    for outer in splits:
        train, test = set(outer['train_ids']), set(outer['test_ids'])
        if train & test or train | test != universe:
            raise ValueError('Outer patient leakage or incomplete partition')
        tested.extend(outer['test_ids'])
        validated = []
        for inner in outer['inners']:
            fit, val = set(inner['train_ids']), set(inner['validation_ids'])
            if fit & val or (fit | val) != train or (fit | val) & test:
                raise ValueError('Inner patient leakage or incomplete partition')
            validated.extend(inner['validation_ids'])
        if sorted(validated) != sorted(train):
            raise ValueError('Each outer training patient needs exactly one inner validation')
    if sorted(tested) != sorted(universe):
        raise ValueError('Each patient needs exactly one outer test prediction')


def prepare(run):
    p = protocol()
    with lock(run / '.prepare.lock'):
        spec = identity(p)
        frozen = {'identity': spec, 'experiment_hash': canonical_hash(spec)}
        if (run / 'protocol.json').exists():
            if read_json(run / 'protocol.json') != frozen:
                raise RuntimeError('Run identity changed; preserve the old run and use a new ID')
        else:
            write_json(run / 'protocol.json', frozen)
        d = pd.read_excel(ROOT / p['cohort']['metadata'])
        d['hospital_id'] = d.HospitalID.map(lambda v: str(int(v)))
        d['label'] = d.LeftRight.map(p['cohort']['label_map'])
        if d.hospital_id.duplicated().any() or d.label.isna().any():
            raise ValueError('Duplicate patients or missing binary source labels')
        d.label = d.label.astype(int)
        d = d.sort_values('hospital_id').reset_index(drop=True)
        if len(d) != p['cohort']['expected_patients'] or d.label.value_counts().sort_index().tolist() != p['cohort']['expected_class_counts']:
            raise ValueError('Source cohort count changed')
        if set(d.hospital_id) != set(spec['raw_sha256']):
            raise ValueError('Metadata and raw recording IDs differ')
        historical = {r['hospital_id']: r['pool'] for r in read_json(ROOT / p['historical']['old_data'])}
        d['historical_pool'] = d.hospital_id.map(historical)
        if d.historical_pool.isna().any():
            raise ValueError('Historical cohort coverage changed')
        d.to_csv(run / 'patients.csv', index=False)
        splits = make_splits(d, p)
        if (run / 'splits.json').exists() and read_json(run / 'splits.json') != splits:
            raise RuntimeError('Frozen splits changed')
        write_json(run / 'splits.json', splits)
        s = p['signal']; params = yaml.safe_load((ROOT / 'research_v11/protocol.yaml').read_text())
        cache = run / 'data'; cache.mkdir(exist_ok=True)
        if (cache / 'manifest.json').exists():
            m = read_json(cache / 'manifest.json')
            if m['experiment_hash'] != frozen['experiment_hash']:
                raise RuntimeError('Cache identity changed')
            for name, digest in m['files'].items():
                if sha256_file(cache / name) != digest:
                    raise RuntimeError(f'Cache content changed: {name}')
            print('PREPARED CACHE VERIFIED', flush=True)
            return
        if shutil.disk_usage(run).free < 3 * 2**30:
            raise RuntimeError('Need at least 3 GiB free before preparing')
        segments, features, quality = [], [], []
        for i, row in enumerate(d.itertuples(), 1):
            folder = cache / 'patients' / row.hospital_id
            folder.mkdir(parents=True, exist_ok=True)
            marker = folder / 'prepared.json'
            if marker.exists():
                record = read_json(marker)
                if record['raw_sha256'] != spec['raw_sha256'][row.hospital_id] or record['experiment_hash'] != frozen['experiment_hash']:
                    raise RuntimeError('Per-patient cache identity changed')
                if sha256_file(folder / 'windows.npy') != record['windows_sha256']:
                    raise RuntimeError('Per-patient signal cache changed')
            else:
                path = ROOT / p['cohort']['signals'] / f'{row.hospital_id}.csv'
                raw = pd.read_csv(path, usecols=s['leads'])[s['leads']].to_numpy(float)
                if raw.ndim != 2 or raw.shape[1] != 12 or len(raw) < s['window'] or not np.isfinite(raw).all():
                    raise ValueError(f'Invalid recording; resolve before proceeding: {row.hospital_id}')
                clean = denoise(raw, s['sampling_rate'], s['preprocessing'])
                starts = list(range(0, len(raw) - s['window'] + 1, s['step']))
                windows = np.stack([clean[t:t+s['window']].T for t in starts])
                np.save(folder / 'windows.npy', windows)
                summary, qa, _, _ = measure_record(raw, s['sampling_rate'], params)
                record = {'experiment_hash': frozen['experiment_hash'],
                          'raw_sha256': spec['raw_sha256'][row.hospital_id],
                          'windows_sha256': sha256_file(folder / 'windows.npy'),
                          'samples': len(raw), 'starts': starts,
                          'features': {k: float(v) if np.isfinite(v) else None for k, v in summary.items()},
                          'quality': qa}
                write_json(marker, record)
            segments.extend({'hospital_id': row.hospital_id, 'label': row.label,
                             'start_sample': t, 'valid_samples': s['window']} for t in record['starts'])
            features.append({'hospital_id': row.hospital_id, 'label': row.label, **record['features']})
            quality.append({'hospital_id': row.hospital_id, 'samples': record['samples'], **record['quality']})
            if i % 25 == 0 or i == len(d):
                print(f'PREPARE {i}/{len(d)} patients', flush=True)
        x = np.lib.format.open_memmap(cache / 'X.tmp.npy', mode='w+', dtype='float32',
                                     shape=(len(segments), 12, s['window']))
        offset = 0
        for hid in d.hospital_id:
            part = np.load(cache / 'patients' / hid / 'windows.npy', mmap_mode='r')
            x[offset:offset+len(part)] = part
            offset += len(part)
        x.flush(); del x
        (cache / 'X.tmp.npy').replace(cache / 'X.npy')
        pd.DataFrame(segments).to_csv(cache / 'segments.csv', index=False)
        pd.DataFrame(features).to_csv(cache / 'features.csv', index=False)
        pd.DataFrame(quality).to_csv(cache / 'quality.csv', index=False)
        write_json(cache / 'manifest.json', {'experiment_hash': frozen['experiment_hash'],
                    'patients': len(d), 'windows': len(segments),
                    'files': {n: sha256_file(cache / n) for n in ['X.npy', 'segments.csv', 'features.csv', 'quality.csv']}})
        write_json(run / 'cohort_audit.json', {'included': len(d), 'class_counts': d.LeftRight.value_counts().to_dict(),
                   'type_counts_local_file': d.Type.value_counts().to_dict(),
                   'gender_counts_local_file': d.Gender.value_counts().to_dict(),
                   'missing_sublocation_retained': int(d.Sublocation.isna().sum()),
                   'summit_retained_as_source_lvot': int(d.Sublocation.eq('Summit').sum()),
                   'historical_pool': d.historical_pool.value_counts().to_dict(),
                   'exclusions': [], 'primary_labels': 'Diagnosis.xlsx LeftRight',
                   'source': p['cohort']['source'],
                   'source_type_count_discrepancy': 'Article Table 1 reports 325 PVC/9 VT; local Diagnosis.xlsx reports 329 PVC/5 VT. Use local file counts and disclose discrepancy; no relabeling.'})


def data(run):
    cache = run / 'data'
    return (np.load(cache / 'X.npy', mmap_mode='r'),
            pd.read_csv(cache / 'segments.csv', dtype={'hospital_id': str}),
            pd.read_csv(cache / 'features.csv', dtype={'hospital_id': str}).set_index('hospital_id'))


def training_scaler(X, table, ids, path):
    ids = sorted(ids)
    rows = np.flatnonzero(table.hospital_id.isin(ids).to_numpy())
    if sorted(table.iloc[rows].hospital_id.unique()) != ids:
        raise ValueError('Scaler patients mismatch')
    expected = {'fit_patient_ids': ids, 'rows_hash': canonical_hash(rows.tolist())}
    if (path / 'provenance.json').exists():
        saved = read_json(path / 'provenance.json')
        if saved['spec'] != expected or saved['sha256'] != sha256_file(path / 'scaler.joblib'):
            raise RuntimeError('Scaler provenance mismatch')
        return joblib.load(path / 'scaler.joblib')
    path.mkdir(parents=True, exist_ok=True)
    scaler = fit_training_scaler(X, rows)
    joblib.dump(scaler, path / 'scaler.joblib')
    write_json(path / 'provenance.json', {'spec': expected, 'sha256': sha256_file(path / 'scaler.joblib')})
    return scaler


def scores(y, probability):
    y, probability = np.asarray(y), np.asarray(probability)
    pred = (probability > .5).astype(int)
    return {'macro_f1': float(f1_score(y, pred, average='macro', labels=[0, 1], zero_division=0)),
            'auc': float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
            'accuracy': float(accuracy_score(y, pred)), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'sensitivity_LVOT': float(recall_score(y, pred, pos_label=0, zero_division=0)),
            'sensitivity_RVOT': float(recall_score(y, pred, pos_label=1, zero_division=0))}


def loader(X, table, ids, scaler, candidate, seed, p):
    bags = PatientBags(X, table, ids, scaler, p['training']['windows_per_patient_bag'], seed + 10000)
    return DataLoader(bags, batch_size=candidate['batch_size'] // p['training']['windows_per_patient_bag'],
                      shuffle=True, num_workers=0, collate_fn=collate_bags,
                      generator=torch.Generator().manual_seed(seed))


def bind(folder, spec):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'identity.json').exists() and read_json(folder / 'identity.json') != spec:
        raise RuntimeError('Fit identity changed')
    write_json(folder / 'identity.json', spec)


def fit_cnn(run, X, table, train, validation, candidate, seed, device, folder, epochs=None):
    p = protocol(); settings = p['training']
    bind(folder, {'experiment_hash': read_json(run / 'protocol.json')['experiment_hash'],
                  'train': sorted(train), 'validation': sorted(validation), 'candidate': candidate,
                  'seed': seed, 'device': str(device), 'epochs': epochs})
    if (folder / 'complete.json').exists():
        return read_json(folder / 'complete.json')
    scaler = training_scaler(X, table, train, folder / 'scaler')
    seed_everything(seed)
    train_loader = loader(X, table, train, scaler, candidate, seed, p)
    dataset = PatientBags(X, table, validation, scaler) if validation else None
    model = build('cnn_only', p['cnn']).to(device)
    seed_everything(seed + 20000)
    opt = torch.optim.AdamW(model.parameters(), lr=candidate['learning_rate'], weight_decay=settings['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=settings['scheduler_t_max'], eta_min=settings['minimum_lr'])
    labels = table[table.hospital_id.isin(train)].drop_duplicates('hospital_id').label
    counts = np.bincount(labels, minlength=2)
    weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)
    history, start_epoch, best, best_epoch, stale, elapsed_before = [], 0, -1., 0, 0, 0.
    state_path = folder / 'last.pt'
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']); restore_rng(state['rng'])
        train_loader.generator.set_state(state['loader_rng'])
        train_loader.dataset.generator.set_state(state['dataset_rng'])
        history, start_epoch, best, best_epoch, stale = state['history'], state['epoch'], state['best'], state['best_epoch'], state['stale']
        elapsed_before = state['elapsed_seconds']
    began = time.monotonic()
    limit = settings['epochs'] if dataset is not None else epochs
    if limit is None or limit < 1:
        raise ValueError('A fixed positive epoch budget is required for outer refit')
    for epoch in range(start_epoch, limit):
        if dataset is not None and stale >= settings['patience']:
            break
        t = time.monotonic()
        row = {'epoch': epoch + 1, **train_epoch(model, train_loader, opt, device, weights.to(device), settings['gradient_clip'], 'bag')}
        if dataset is not None:
            ids, y, prob, _ = predict(model, dataset, device, settings['evaluation_segment_chunk'])
            metric = scores(y, prob[:, 1])['macro_f1']; row['inner_validation_macro_f1'] = metric
            if metric > best:
                best, best_epoch, stale = metric, epoch + 1, 0
                save_torch(folder / 'selected.pth', cpu_weights(model))
            else:
                stale += 1
        else:
            best_epoch = epoch + 1
        scheduler.step()
        row['seconds'] = time.monotonic() - t; history.append(row)
        save_torch(state_path, {'model': cpu_weights(model), 'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict(),
                   'rng': rng_state(), 'loader_rng': train_loader.generator.get_state(),
                   'dataset_rng': train_loader.dataset.generator.get_state(), 'history': history,
                   'epoch': epoch + 1, 'best': best, 'best_epoch': best_epoch, 'stale': stale,
                   'elapsed_seconds': elapsed_before + time.monotonic() - began})
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        print(f'{folder.relative_to(run)} epoch={epoch+1} seconds={row["seconds"]:.1f}' +
              (f' inner_F1={metric:.4f}' if dataset is not None else ''), flush=True)
    if dataset is not None:
        model.load_state_dict(torch.load(folder / 'selected.pth', map_location='cpu', weights_only=True))
        ids, y, prob, _ = predict(model, dataset, device, settings['evaluation_segment_chunk'])
        pd.DataFrame({'hospital_id': ids, 'true_label': y, 'probability_RVOT': prob[:, 1]}).to_csv(folder / 'validation_predictions.csv', index=False)
        result = scores(y, prob[:, 1])
    else:
        save_torch(folder / 'model.pth', cpu_weights(model)); result = {'fit_complete': True}
    result.update(best_epoch=best_epoch, epochs_run=len(history), elapsed_seconds=elapsed_before+time.monotonic()-began)
    write_json(folder / 'complete.json', result)
    # Completed fits need no optimizer state; retained weights are only used for this fit's role.
    save_torch(state_path, {'completed': True, 'best_epoch': best_epoch})
    del model, train_loader, opt, scheduler; gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    return result


def forest(candidate, seed, p):
    return Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                     ('forest', RandomForestClassifier(n_estimators=p['rf']['n_estimators'],
                        max_depth=candidate['max_depth'], min_samples_leaf=candidate['min_samples_leaf'],
                        max_features=p['rf']['max_features'], class_weight=p['rf']['class_weight'],
                        n_jobs=p['rf']['n_jobs'], random_state=seed))])


def fit_rf(run, features, train, validation, candidate, seed, folder):
    bind(folder, {'experiment_hash': read_json(run / 'protocol.json')['experiment_hash'],
                  'train': sorted(train), 'validation': sorted(validation), 'candidate': candidate, 'seed': seed})
    if (folder / 'complete.json').exists():
        return read_json(folder / 'complete.json')
    p = protocol(); names = columns_for('morphology_rr'); started = time.monotonic()
    model = forest(candidate, seed, p).fit(features.loc[train, names], features.loc[train, 'label'])
    joblib.dump(model, folder / 'model.joblib')
    if validation:
        prob = model.predict_proba(features.loc[validation, names])[:, 1]
        y = features.loc[validation, 'label'].to_numpy()
        pd.DataFrame({'hospital_id': validation, 'true_label': y, 'probability_RVOT': prob}).to_csv(folder / 'validation_predictions.csv', index=False)
        result = scores(y, prob)
    else:
        result = {'fit_complete': True}
    result['elapsed_seconds'] = time.monotonic() - started
    write_json(folder / 'complete.json', result)
    return result


def select(rows):
    table = pd.DataFrame(rows)
    summary = table.groupby('candidate', sort=True).agg(mean=('macro_f1', 'mean'), sd=('macro_f1', 'std')).reset_index()
    return summary.sort_values(['mean', 'sd', 'candidate'], ascending=[False, True, True]).iloc[0]['candidate'], summary


def run_nested(run, device):
    verify(run); p = protocol()
    smoke_marker = read_json(run / 'smoke.json')
    if not smoke_marker['passed'] or smoke_marker['device'] != str(device) or smoke_marker['experiment_hash'] != read_json(run / 'protocol.json')['experiment_hash']:
        raise RuntimeError('Run smoke on this frozen experiment and device first')
    X, table, features = data(run)
    splits = read_json(run / 'splits.json')
    with lock(run / '.training.lock'):
        for outer in splits:
            base = run / f'outer_{outer["outer"]}'
            selection = {}; selections = {}
            for family in ['rf', 'cnn']:
                rows = []
                for candidate in p[family]['candidates']:
                    for inner in outer['inners']:
                        seed = p['training']['inner_seed'] + outer['outer']*100 + inner['inner']*1000
                        folder = base / 'inner' / family / candidate['id'] / f'inner_{inner["inner"]}'
                        if family == 'cnn':
                            result = fit_cnn(run, X, table, inner['train_ids'], inner['validation_ids'], candidate, seed, device, folder)
                        else:
                            result = fit_rf(run, features, inner['train_ids'], inner['validation_ids'], candidate, seed, folder)
                        rows.append({'candidate': candidate['id'], 'inner': inner['inner'], **result})
                choice, summary = select(rows)
                summary.to_csv(base / f'{family}_inner_summary.csv', index=False)
                candidate = next(c for c in p[family]['candidates'] if c['id'] == choice)
                selections[family] = candidate
                selection[family] = {'candidate': candidate, 'selection_uses': 'inner validation only'}
                if family == 'cnn':
                    chosen = [r for r in rows if r['candidate'] == choice]
                    selection[family]['refit_epochs'] = int(np.median([r['best_epoch'] for r in chosen]))
            if (base / 'selection.json').exists() and read_json(base / 'selection.json') != selection:
                raise RuntimeError('Outer selection changed')
            write_json(base / 'selection.json', selection)
            for seed in p['training']['outer_seeds']:
                effective = seed + 100*outer['outer']
                fit_cnn(run, X, table, outer['train_ids'], [], selections['cnn'], effective, device,
                        base / 'refit' / 'cnn' / f'seed_{seed}', selection['cnn']['refit_epochs'])
                fit_rf(run, features, outer['train_ids'], [], selections['rf'], effective,
                       base / 'refit' / 'rf' / f'seed_{seed}')
            # Prediction is separate from selection/refit and never early-stops a model.
            cnn_p, rf_p = [], []
            for seed in p['training']['outer_seeds']:
                folder = base / 'refit' / 'cnn' / f'seed_{seed}'
                scaler = joblib.load(folder / 'scaler/scaler.joblib')
                model = build('cnn_only', p['cnn']).to(device)
                model.load_state_dict(torch.load(folder / 'model.pth', map_location='cpu', weights_only=True))
                dataset = PatientBags(X, table, outer['test_ids'], scaler)
                ids, y, probs, _ = predict(model, dataset, device, p['training']['evaluation_segment_chunk'])
                cnn_p.append(probs[:, 1]); del model, dataset; gc.collect()
                rf_model = joblib.load(base / 'refit' / 'rf' / f'seed_{seed}' / 'model.joblib')
                rf_p.append(rf_model.predict_proba(features.loc[ids, columns_for('morphology_rr')])[:, 1])
                if not np.array_equal(y, features.loc[ids, 'label'].to_numpy()):
                    raise RuntimeError('Outer prediction labels do not match')
            output = {'hospital_id': ids, 'true_label': y, 'outer_fold': outer['outer'],
                      'cnn_probability_RVOT': np.mean(cnn_p, axis=0), 'rf_probability_RVOT': np.mean(rf_p, axis=0)}
            for j, seed in enumerate(p['training']['outer_seeds']):
                output[f'cnn_seed_{seed}'] = cnn_p[j]; output[f'rf_seed_{seed}'] = rf_p[j]
            pd.DataFrame(output).to_csv(base / 'test_predictions.csv', index=False)
            print(f'OUTER {outer["outer"]} predictions saved; aggregate performance waits for all folds', flush=True)
        report(run)


def smoke(run, device):
    saved = verify(run); p = protocol(); X, table, features = data(run)
    outer = read_json(run / 'splits.json')[0]; inner = outer['inners'][0]
    labels = table.drop_duplicates('hospital_id').set_index('hospital_id').label
    train = sum(([h for h in inner['train_ids'] if labels[h] == c][:2] for c in [0, 1]), [])
    validation = sum(([h for h in inner['validation_ids'] if labels[h] == c][:2] for c in [0, 1]), [])
    if (set(train) | set(validation)) & set(outer['test_ids']):
        raise RuntimeError('Smoke accessed outer test patients')
    scaler = training_scaler(X, table, train, run / 'smoke/scaler')
    seed_everything(20261022)
    network = build('cnn_only', p['cnn']).to(device)
    opt = torch.optim.AdamW(network.parameters(), lr=.0005)
    batches = loader(X, table, train, scaler, p['cnn']['candidates'][1], 20261022, p)
    began = time.monotonic()
    row = train_epoch(network, batches, opt, device, torch.ones(2, device=device), 1., 'bag')
    ids, y, prob, _ = predict(network, PatientBags(X, table, validation, scaler), device, 16)
    rf = forest(p['rf']['candidates'][0], 42, p).fit(features.loc[train, columns_for('morphology_rr')], features.loc[train, 'label'])
    rf_p = rf.predict_proba(features.loc[validation, columns_for('morphology_rr')])
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(1), 1, atol=1e-6) or not np.isfinite(rf_p).all():
        raise RuntimeError('Nonfinite/invalid smoke prediction')
    # Confirm training scaler is unaffected by validation/test values using provenance IDs.
    provenance = read_json(run / 'smoke/scaler/provenance.json')['spec']['fit_patient_ids']
    if sorted(provenance) != sorted(train) or set(provenance) & (set(validation) | set(outer['test_ids'])):
        raise RuntimeError('Smoke scaler leakage')
    write_json(run / 'smoke.json', {'passed': True, 'experiment_hash': saved['experiment_hash'],
               'device': str(device), 'train_patients': len(train), 'validation_patients': len(validation),
               'outer_test_accessed': False, 'parameters_per_cnn': sum(v.numel() for v in network.parameters()),
               'feature_count': len(columns_for('morphology_rr')), 'seconds': time.monotonic()-began,
               'finite_training_loss': bool(np.isfinite(row['train_loss_minibatch_weighted_mean'])),
               'weights_discarded': True})
    print(json.dumps(read_json(run / 'smoke.json'), indent=2), flush=True)


def report(run):
    verify(run); p = protocol(); paths = [run / f'outer_{i}/test_predictions.csv' for i in range(1, p['split']['outer_folds']+1)]
    if not all(q.exists() for q in paths):
        raise RuntimeError('Performance report locked until every outer fold is complete')
    predictions = pd.concat([pd.read_csv(q, dtype={'hospital_id': str}) for q in paths], ignore_index=True)
    patients = pd.read_csv(run / 'patients.csv', dtype={'hospital_id': str})
    if predictions.hospital_id.duplicated().any() or set(predictions.hospital_id) != set(patients.hospital_id):
        raise RuntimeError('OOF patient coverage mismatch')
    frame = predictions.merge(patients, on='hospital_id', validate='one_to_one')
    if not np.array_equal(frame.true_label, frame.label):
        raise RuntimeError('OOF truth mismatch')
    out = run / 'reports'; out.mkdir(exist_ok=True)
    frame.to_csv(out / 'outer_oof.csv', index=False)
    subsets = {'all': np.ones(len(frame), bool), 'pvc_only': frame.Type.eq('PVC'),
               'no_summit': ~frame.Sublocation.eq('Summit'), 'historical_289': frame.historical_pool.isin(['development', 'test'])}
    rows = []
    for subset, mask in subsets.items():
        group = frame[mask]
        for family in ['cnn', 'rf']:
            prob = group[f'{family}_probability_RVOT'].to_numpy(); y = group.true_label.to_numpy()
            rows.append({'subset': subset, 'model': family, 'patients': len(group),
                         **scores(y, prob), 'confusion_matrix': json.dumps(confusion_matrix(y, prob > .5, labels=[0, 1]).tolist())})
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    fold_rows = []
    for fold, group in frame.groupby('outer_fold'):
        for family in ['cnn', 'rf']:
            fold_rows.append({'outer_fold': fold, 'model': family, **scores(group.true_label, group[f'{family}_probability_RVOT'])})
    pd.DataFrame(fold_rows).to_csv(out / 'fold_metrics.csv', index=False)
    seed_rows = []
    for family in ['cnn', 'rf']:
        for seed in p['training']['outer_seeds']:
            seed_rows.append({'model': family, 'seed': seed, **scores(frame.true_label, frame[f'{family}_seed_{seed}'])})
    pd.DataFrame(seed_rows).to_csv(out / 'single_seed_oof_metrics.csv', index=False)
    rng = np.random.default_rng(p['evaluation']['bootstrap_seed']); y = frame.true_label.to_numpy()
    groups = [np.flatnonzero(y == c) for c in [0, 1]]; draws = []
    for _ in range(p['evaluation']['bootstrap_resamples']):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        a = scores(y[idx], frame.rf_probability_RVOT.to_numpy()[idx])
        b = scores(y[idx], frame.cnn_probability_RVOT.to_numpy()[idx])
        draws.append({k: b[k]-a[k] for k in a})
    bootstrap = pd.DataFrame(draws)
    write_json(out / 'paired_intervals.json', {'scope': p['evaluation']['bootstrap_scope'],
              'resamples': p['evaluation']['bootstrap_resamples'],
              'cnn_minus_rf_ci95': {k: [float(bootstrap[k].quantile(.025)), float(bootstrap[k].quantile(.975))] for k in bootstrap},
              'confirmatory_significance_claim': False})
    write_json(out / 'complete.json', {'experiment_hash': read_json(run / 'protocol.json')['experiment_hash'],
               'outer_folds_complete': len(paths), 'patients': len(frame), 'primary': p['evaluation']['primary'],
               'interpretation': p['interpretation']})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def status(run):
    paths = list(run.rglob('complete.json')) if run.exists() else []
    current = []
    for path in sorted(run.glob('outer_*/**/history.csv')):
        if not (path.parent / 'complete.json').exists():
            f = pd.read_csv(path)
            current.append({'case': str(path.parent.relative_to(run)), 'epochs': len(f),
                            'elapsed_seconds_in_epochs': float(f.seconds.sum())})
    print(json.dumps({'run': str(run), 'prepared': (run / 'data/manifest.json').exists(),
                      'smoke_passed': (run / 'smoke.json').exists(),
                      'fits_complete': sum('/inner/' in str(q) or '/refit/' in str(q) for q in paths),
                      'cnn_fits_expected': 5*3*3+5*5, 'rf_fits_expected': 5*3*3+5*5,
                      'outer_folds_complete': len(list(run.glob('outer_*/test_predictions.csv'))),
                      'all_results_complete': (run / 'reports/complete.json').exists(), 'incomplete_cases': current}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'smoke', 'run', 'status', 'report'])
    parser.add_argument('--run-id', default=DEFAULT)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    args = parser.parse_args(); run = directory(args.run_id)
    p = protocol(); torch.set_num_threads(p['training']['cpu_threads'])
    device_name = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device_name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable in this process')
    device = torch.device(device_name)
    if args.stage == 'prepare': prepare(run)
    elif args.stage == 'smoke': smoke(run, device)
    elif args.stage == 'run': run_nested(run, device)
    elif args.stage == 'status': status(run)
    else: report(run)


if __name__ == '__main__':
    main()
