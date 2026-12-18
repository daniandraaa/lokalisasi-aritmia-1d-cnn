"""Final full-cohort fits after nested evaluation, with a separately frozen protocol.

python -m research_agers2026.deploy --device mps
The final selection CV is for deployment only; it never replaces outer OOF scores.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedKFold

from src.artifacts import (ROOT, canonical_hash, lock, read_json, sha256_file, write_json)
from src.data import LEADS, segment_windows
from research_v2.data import denoise
from research_v11.morphology import columns_for, measure_record
from research_v14_ablation.models import build
from .run import (DEFAULT, PACKAGE, data, directory, fit_cnn, fit_rf,
                  protocol, select, verify)


def prepare(run):
    verify(run)
    if not (run / 'reports/complete.json').exists():
        raise RuntimeError('Final deployment fits require all nested outer results to be complete')
    p = yaml.safe_load((PACKAGE / 'deployment_protocol.yaml').read_text())
    expected = {'protocol': p, 'script_sha256': sha256_file(Path(__file__)),
                'primary_experiment_hash': read_json(run / 'protocol.json')['experiment_hash'],
                'nested_completion_sha256': sha256_file(run / 'reports/complete.json')}
    out = run / 'deployment'; out.mkdir(exist_ok=True)
    if (out / 'protocol.json').exists() and read_json(out / 'protocol.json') != expected:
        raise RuntimeError('Deployment protocol changed; preserve the previous deployment')
    write_json(out / 'protocol.json', expected)
    patients = pd.read_csv(run / 'patients.csv', dtype={'hospital_id': str})
    ids, y = patients.hospital_id.to_numpy(), patients.label.to_numpy()
    splits = [{'inner': i, 'train_ids': sorted(ids[train].tolist()), 'validation_ids': sorted(ids[val].tolist())}
              for i, (train, val) in enumerate(StratifiedKFold(p['selection']['folds'], shuffle=True,
                                 random_state=p['selection']['seed']).split(ids, y), 1)]
    validated = [h for s in splits for h in s['validation_ids']]
    if sorted(validated) != sorted(ids) or any(set(s['train_ids']) & set(s['validation_ids']) for s in splits):
        raise RuntimeError('Invalid final-selection patient split')
    if (out / 'splits.json').exists() and read_json(out / 'splits.json') != splits:
        raise RuntimeError('Final-selection split changed')
    write_json(out / 'splits.json', splits)
    return p, patients, splits


def train(run, device):
    deployment, patients, splits = prepare(run)
    p = protocol(); X, table, features = data(run); out = run / 'deployment'
    with lock(out / '.training.lock'):
        selected = {}; choices = {}
        for family in ['rf', 'cnn']:
            rows = []
            for candidate in p[family]['candidates']:
                for split in splits:
                    folder = out / 'selection' / family / candidate['id'] / f'inner_{split["inner"]}'
                    seed = 1042 + split['inner']*1000
                    if family == 'cnn':
                        result = fit_cnn(run, X, table, split['train_ids'], split['validation_ids'],
                                         candidate, seed, device, folder)
                    else:
                        result = fit_rf(run, features, split['train_ids'], split['validation_ids'], candidate, seed, folder)
                    rows.append({'candidate': candidate['id'], 'inner': split['inner'], **result})
            choice, summary = select(rows)
            summary.to_csv(out / f'{family}_selection_summary.csv', index=False)
            selected[family] = next(c for c in p[family]['candidates'] if c['id'] == choice)
            choices[family] = {'candidate': selected[family]}
            if family == 'cnn':
                choices[family]['epochs'] = int(np.median([r['best_epoch'] for r in rows if r['candidate'] == choice]))
        if (out / 'selection.json').exists() and read_json(out / 'selection.json') != choices:
            raise RuntimeError('Final configuration changed')
        write_json(out / 'selection.json', choices)
        ids = sorted(patients.hospital_id)
        for seed in deployment['seeds']:
            fit_cnn(run, X, table, ids, [], selected['cnn'], seed, device,
                    out / 'final' / 'cnn' / f'seed_{seed}', choices['cnn']['epochs'])
            fit_rf(run, features, ids, [], selected['rf'], seed, out / 'final' / 'rf' / f'seed_{seed}')
        artifacts = []
        for seed in deployment['seeds']:
            for family, filename in [('cnn', 'model.pth'), ('rf', 'model.joblib')]:
                folder = out / 'final' / family / f'seed_{seed}'
                artifacts.append({'family': family, 'seed': seed, 'path': str((folder / filename).relative_to(run)),
                                  'sha256': sha256_file(folder / filename), 'bytes': (folder / filename).stat().st_size})
        scaler = out / 'final/cnn/seed_42/scaler/scaler.joblib'
        manifest = {'experiment_hash': read_json(run / 'protocol.json')['experiment_hash'],
                    'deployment_protocol_hash': canonical_hash(read_json(out / 'protocol.json')),
                    'cohort_patients': len(ids), 'seeds': deployment['seeds'], 'cnn_config': p['cnn'],
                    'selection': choices, 'scaler': {'path': str(scaler.relative_to(run)), 'sha256': sha256_file(scaler)},
                    'signal': p['signal'], 'inference': deployment['inference'], 'artifacts': artifacts,
                    'parameters_per_cnn': sum(v.numel() for v in build('cnn_only', p['cnn']).parameters()),
                    'feature_columns': columns_for('morphology_rr'),
                    'diagnostic_evidence': 'reports/outer_oof.csv',
                    'new_test_accuracy_from_full_cohort_fit': False}
        manifest['model_id'] = canonical_hash(manifest)[:16]
        write_json(out / 'manifest.json', manifest)
        reference(run, manifest)
        print(json.dumps({'deployment_complete': True, 'model_id': manifest['model_id'],
                          'training_patients': len(ids), 'selection': choices}, indent=2), flush=True)


def reference(run, manifest):
    """CPU reference probabilities for HTTP parity; no training-set accuracy computed."""
    out = run / 'deployment'
    torch.set_num_threads(manifest['inference']['cnn_threads'])
    scaler = joblib.load(run / manifest['scaler']['path'])
    mean = np.asarray(scaler.mean_, np.float32)[:, None]
    scale = np.asarray(scaler.scale_, np.float32)[:, None]
    models, forests = [], []
    for artifact in manifest['artifacts']:
        path = run / artifact['path']
        if sha256_file(path) != artifact['sha256']:
            raise RuntimeError('Final model checksum mismatch')
        if artifact['family'] == 'cnn':
            model = build('cnn_only', manifest['cnn_config']).eval()
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); models.append(model)
        else:
            model = joblib.load(path); model.named_steps['forest'].n_jobs = 1; forests.append(model)
    patients = pd.read_csv(run / 'patients.csv', dtype={'hospital_id': str})
    params = yaml.safe_load((ROOT / 'research_v11/protocol.yaml').read_text())
    rows = []
    with torch.inference_mode():
        for i, hid in enumerate(patients.hospital_id, 1):
            raw = pd.read_csv(ROOT / f'PVCVTRawECGData/{hid}.csv', usecols=LEADS)[LEADS].to_numpy(float)
            clean = denoise(raw, 2000, manifest['signal']['preprocessing'])
            windows = np.stack([b for _, valid, b in segment_windows(clean, 5000, .5) if valid == 5000])
            tensor = torch.from_numpy((windows-mean)/scale)
            pc = np.mean([m.all_segments(tensor, manifest['inference']['window_chunk'])[0].numpy() for m in models], axis=0)
            summary, _, _, _ = measure_record(raw, 2000, params)
            features = pd.DataFrame([summary])[manifest['feature_columns']]
            pr = np.mean([f.predict_proba(features)[0] for f in forests], axis=0)
            rows.append({'hospital_id': hid, 'cnn_prob_rvot': float(pc[1]), 'rf_prob_rvot': float(pr[1])})
            if i % 50 == 0 or i == len(patients):
                print(f'FINAL CPU REFERENCE {i}/{len(patients)}; implementation parity only', flush=True)
    pd.DataFrame(rows).to_csv(out / 'offline_reference.csv', index=False)
    write_json(out / 'complete.json', {'model_id': manifest['model_id'], 'patients': len(rows),
               'manifest_sha256': sha256_file(out / 'manifest.json'),
               'offline_reference_sha256': sha256_file(out / 'offline_reference.csv'),
               'reference_is_independent_accuracy_test': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=DEFAULT)
    parser.add_argument('--device', choices=['cpu', 'mps', 'auto'], default='auto')
    args = parser.parse_args()
    name = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable in this process')
    torch.set_num_threads(protocol()['training']['cpu_threads'])
    train(directory(args.run_id), torch.device(name))


if __name__ == '__main__':
    main()
