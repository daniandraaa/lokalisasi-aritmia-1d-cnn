"""Fresh, training-partition-only conditional GANs for the 334-patient follow-up.

python -m research_agers2026.gan prepare|smoke|run|status|report --device mps
Frozen before new training; stopped by a failed QC gate. No historical GAN reuse.
"""
import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from src.artifacts import (ROOT, canonical_hash, choose_device, cpu_weights, lock, read_json,
                           restore_rng, rng_state, save_torch, seed_everything, sha256_file, write_json)
from research_v4.data import PatientBags, collate_bags
from research_v4.training import predict, train_epoch
from research_v6.data import BalancedPatients, global_scale, reference_rows
from research_v6.models import Generator, Discriminator
from research_v6.quality import collect_features, compare_features, features, numerical_screen
from research_v7.fidelity import FidelityLoss, build_bank
from research_v7.training import fit as train_gan, optimizers, step
from research_v14_ablation.models import build
from . import run as baseline
from .gan_data import BinaryGanBags, conditions, scope_plan, validate_scope

PACKAGE = Path(__file__).resolve().parent
DEFAULT = '20261023_full334_nested_gan_v2'


def protocol():
    return yaml.safe_load((PACKAGE / 'gan_protocol.yaml').read_text())


def recipe():
    p = protocol()
    source = yaml.safe_load((ROOT / p['gan']['recipe']).read_text())
    return {k: source[k] for k in p['gan']['recipe_fields']}


def source():
    return baseline.directory(protocol()['baseline_run'])


def identity():
    p = protocol(); saved = baseline.verify(source())
    if saved['experiment_hash'] != p['baseline_hash']:
        raise RuntimeError('Baseline identity mismatch')
    paths = [PACKAGE / 'gan.py', PACKAGE / 'gan_data.py', PACKAGE / 'gan_protocol.yaml',
             ROOT / p['gan']['recipe'], ROOT / 'research_v6/data.py', ROOT / 'research_v6/models.py',
             ROOT / 'research_v6/quality.py', ROOT / 'research_v7/fidelity.py', ROOT / 'research_v7/training.py',
             ROOT / 'src/data.py']
    baseline_files = ['protocol.json', 'patients.csv', 'splits.json', 'data/manifest.json',
                      'reports/complete.json', 'reports/outer_oof.csv']
    result = {'protocol': p, 'gan_recipe': recipe(), 'baseline_identity': saved,
              'baseline_files': {n: sha256_file(source() / n) for n in baseline_files},
              'code': {str(q.relative_to(ROOT)): sha256_file(q) for q in paths}}
    manifest = read_json(source() / 'data/manifest.json')
    for name, digest in manifest['files'].items():
        if sha256_file(source() / 'data' / name) != digest:
            raise RuntimeError(f'Baseline cache changed: {name}')
    return result


def verify(run):
    saved = read_json(run / 'protocol.json'); actual = identity()
    if saved['identity'] != actual or saved['experiment_hash'] != canonical_hash(actual):
        raise RuntimeError('Frozen follow-up code/data/protocol changed; use a new run ID')
    return saved


def file_manifest(folder, names):
    return {n: sha256_file(folder / n) for n in names}


def check_files(folder, marker):
    for name, digest in marker['files'].items():
        if sha256_file(folder / name) != digest:
            raise RuntimeError(f'Artifact changed: {folder / name}')


def save_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=False); temp.replace(path)


def get_data():
    X, table, _ = baseline.data(source())
    patients = pd.read_csv(source() / 'patients.csv', dtype={'hospital_id': str})
    mapping = conditions(patients, protocol()['gan'])
    gan_table = table.copy(); gan_table.label = gan_table.hospital_id.map(mapping).astype(int)
    return X, table, gan_table, patients, mapping


def build_plans(splits, mapping, p):
    plans = {}
    for outer in splits:
        f = outer['outer']
        for inner in outer['inners']:
            plans[f'outer_{f}/gan/inner_{inner["inner"]}'] = scope_plan(
                inner['train_ids'], outer['test_ids'] + inner['validation_ids'], mapping, f, inner['inner'], p['gan'])
        plans[f'outer_{f}/gan/refit'] = scope_plan(outer['train_ids'], outer['test_ids'], mapping, f, 0, p['gan'])
    return plans


def prepare(run):
    p, cfg = protocol(), recipe()
    with lock(run / '.prepare.lock'):
        actual = identity(); saved = {'identity': actual, 'experiment_hash': canonical_hash(actual)}
        if (run / 'protocol.json').exists() and read_json(run / 'protocol.json') != saved:
            raise RuntimeError('Frozen identity changed; use a new run ID')
        write_json(run / 'protocol.json', saved)
        X, table, gan_table, patients, mapping = get_data()
        counts = pd.Series([v for v in mapping.values() if v >= 0]).value_counts().sort_index().tolist()
        if counts != p['gan']['expected_condition_counts'] or sum(counts) != p['gan']['expected_eligible']:
            raise RuntimeError('GAN conditioning population changed')
        splits = read_json(source() / 'splits.json')
        baseline.validate_splits(splits, patients.hospital_id)
        plans = build_plans(splits, mapping, p)
        if (run / 'plans.json').exists() and read_json(run / 'plans.json') != plans:
            raise RuntimeError('Frozen GAN scopes changed')
        write_json(run / 'plans.json', plans)
        save_csv(run / 'patients.csv', patients.assign(gan_condition=patients.hospital_id.map(mapping)))
        write_json(run / 'cohort_audit.json', {'classifier_patients': len(patients), 'GAN_eligible': sum(counts),
            'conditional_counts': counts, 'GAN_only_missing_fine_RVOT': sum(v == -1 for v in mapping.values()),
            'classifier_exclusions': [], 'conditions_are_patient_origin_not_verified_window_rhythm': True,
            'study_designed_after_baseline_results_viewed': True})
        for name, plan in plans.items():
            folder = run / name; folder.mkdir(parents=True, exist_ok=True)
            expected = {'experiment_hash': saved['experiment_hash'], 'scope': plan}
            baseline.bind(folder, expected)
            if (folder / 'prepared.json').exists():
                check_files(folder, read_json(folder / 'prepared.json')); continue
            if shutil.disk_usage(run).free < p['execution']['minimum_free_gib'] * 2**30:
                raise RuntimeError('Insufficient disk space')
            fit_rows = reference_rows(gan_table, plan['gan_fit_ids'], p['gan']['reference_max_windows_per_patient'])
            ref_rows = reference_rows(gan_table, plan['gan_reference_ids'], p['gan']['reference_max_windows_per_patient'])
            scale = global_scale(X, fit_rows)
            write_json(folder / 'scale.json', {'scale': scale, 'fit_patient_ids': plan['gan_fit_ids'],
                'reference_patients_used_for_scale': False, 'native_units_not_verified_mV': True})
            for prefix, rows in [('fit', fit_rows), ('reference', ref_rows)]:
                save_csv(folder / f'{prefix}_rows.csv', rows)
                frame, families = collect_features(X, rows, scale)
                save_csv(folder / f'{prefix}_features.csv', frame)
            write_json(folder / 'feature_families.json', families)
            bank = build_bank(X, fit_rows, scale, cfg['fidelity'])
            with (folder / 'target_bank.npz').open('wb') as stream:
                np.savez(stream, **bank)
            files = ['identity.json', 'scale.json', 'fit_rows.csv', 'reference_rows.csv',
                     'fit_features.csv', 'reference_features.csv', 'feature_families.json', 'target_bank.npz']
            write_json(folder / 'prepared.json', {**expected, 'files': file_manifest(folder, files)})
            print(f'PREPARED {name} GAN-fit={len(plan["gan_fit_ids"])} reference={len(plan["gan_reference_ids"])}', flush=True)
        write_json(run / 'prepared.json', {'experiment_hash': saved['experiment_hash'], 'scopes': len(plans),
                   'plans_sha256': sha256_file(run / 'plans.json')})


def networks(device):
    p = recipe()['generator']
    return (Generator(p['latent_dim'], p['embedding_dim'], p['base_channels']).to(device), Discriminator().to(device))


def objective(folder):
    with np.load(folder / 'target_bank.npz', allow_pickle=False) as values:
        bank = {key: values[key].copy() for key in values.files}
    return FidelityLoss(bank, recipe()['fidelity'])


def gan_loader(X, table, plan, folder):
    scale = read_json(folder / 'scale.json')['scale']; cfg = recipe()['training']; seed = plan['seed']
    bags = BalancedPatients(X, table, plan['gan_fit_ids'], scale, cfg['draws_per_fit_patient_per_epoch'], seed + 10000)
    return DataLoader(bags, batch_size=cfg['batch_size'], num_workers=0, shuffle=False,
                      generator=torch.Generator().manual_seed(seed + 11000))


def smoke(run, device):
    saved = verify(run); X, table, gan_table, _, _ = get_data()
    name, plan = next(iter(read_json(run / 'plans.json').items())); folder = run / name
    check_files(folder, read_json(folder / 'prepared.json'))
    seed_everything(plan['seed'])
    generator, discriminator = networks(device)
    loss = objective(folder)
    opt_g, opt_d = optimizers(generator, discriminator, recipe()['training'])
    real, labels, _ = next(iter(gan_loader(X, gan_table, plan, folder)))
    row = step(generator, discriminator, opt_g, opt_d, real.to(device), labels.to(device),
               torch.Generator().manual_seed(plan['seed'] + 20000), recipe()['training'], loss)
    opt_g.zero_grad(set_to_none=True)
    fake = generator(torch.randn(len(real), generator.latent).to(device), labels.to(device))
    auxiliary, _ = loss(fake, labels.to(device)); auxiliary.backward()
    gradients = [p.grad for p in generator.parameters() if p.grad is not None]
    bridge = bool(gradients and all(torch.isfinite(v).all() for v in gradients)
                  and sum(float(v.abs().sum().cpu()) for v in gradients) > 0)
    if not bridge or not np.isfinite(list(row.values())).all():
        raise RuntimeError('Fidelity gradient smoke failed')
    # Exercise the actual augmented classifier with disposable generated windows.
    with torch.no_grad():
        fake_labels = torch.arange(3).repeat_interleave(2)
        synthetic = generator(torch.randn(6, generator.latent).to(device), fake_labels.to(device)).cpu().numpy()
    synthetic *= read_json(folder / 'scale.json')['scale']
    truth = table.drop_duplicates('hospital_id').set_index('hospital_id').label
    ids = sum(([h for h in plan['classifier_training_ids'] if truth[h] == c][:2] for c in [0, 1]), [])
    scaler = baseline.training_scaler(X, table, ids, run / 'smoke/scaler')
    bags = BinaryGanBags(X, table, ids, scaler, synthetic, fake_labels.numpy(), 4, 42)
    batches = DataLoader(bags, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_bags,
                         generator=torch.Generator().manual_seed(42))
    classifier = build('cnn_only', baseline.protocol()['cnn']).to(device)
    opt = torch.optim.AdamW(classifier.parameters(), lr=.0005)
    diagnostics = train_epoch(classifier, batches, opt, device, torch.ones(2, device=device), 1., 'bag')
    if not all(np.isfinite(v) for v in diagnostics.values() if isinstance(v, (int, float))):
        raise RuntimeError('Augmented classifier smoke failed')
    write_json(run / 'smoke.json', {'experiment_hash': saved['experiment_hash'], 'device': str(device),
        'passed': True, 'fidelity_gradient_bridge_passed': bridge, 'GAN_step': row,
        'classifier_step': diagnostics, 'training_patients_only': True, 'weights_discarded': True})
    print('SMOKE passed: conditional GAN, CPU fidelity gradients, augmented CNN; disposable weights discarded', flush=True)
    del generator, discriminator, classifier, opt_g, opt_d, opt, loss, fake, auxiliary, gradients
    gc.collect()
    if device.type == 'mps': torch.mps.empty_cache()


def require_quality(folder):
    result = read_json(folder / 'quality.json'); check_files(folder, result)
    if not result['passed']:
        raise RuntimeError(f'GAN quality gate FAILED: {folder}. No retry, fallback, or threshold relaxation permitted.')
    return result


def fit_generate_qc(run, name, plan, X, gan_table, device):
    folder = run / name; cfg = recipe(); saved = read_json(run / 'protocol.json')
    check_files(folder, read_json(folder / 'prepared.json'))
    if (folder / 'quality.json').exists():
        return require_quality(folder)
    case = {'experiment_hash': saved['experiment_hash'], 'scope': plan, 'device': str(device),
            'prepared_sha256': sha256_file(folder / 'prepared.json')}
    case_hash = canonical_hash(case)
    if (folder / 'case.json').exists() and read_json(folder / 'case.json') != case:
        raise RuntimeError('GAN case/device changed')
    write_json(folder / 'case.json', case)
    seed_everything(plan['seed']); generator, discriminator = networks(device)
    if (folder / 'trained.json').exists():
        check_files(folder, read_json(folder / 'trained.json'))
        generator.load_state_dict(torch.load(folder / 'generator.pth', map_location='cpu', weights_only=True))
    else:
        loss = objective(folder)
        history = train_gan(generator, discriminator, gan_loader(X, gan_table, plan, folder), device,
                            cfg['training'], folder, case_hash, plan['seed'], loss)
        if len(history) != cfg['training']['epochs']:
            raise RuntimeError('GAN fixed epoch budget incomplete')
        save_torch(folder / 'generator.pth', cpu_weights(generator))
        save_torch(folder / 'discriminator.pth', cpu_weights(discriminator))
        write_json(folder / 'trained.json', {'case_hash': case_hash, 'epochs': len(history),
            'checkpoint_selection': 'fixed_last_epoch', 'files': file_manifest(folder,
                ['case.json', 'generator.pth', 'discriminator.pth', 'history.csv'])})
        del loss
    marker = folder / 'generated.json'
    if marker.exists():
        check_files(folder, read_json(marker))
    else:
        generator.eval(); generation = cfg['generation']
        labels = np.repeat(np.arange(3), generation['per_class'])
        rng = torch.Generator().manual_seed(plan['seed'] + generation['seed_offset'])
        synthetic = np.empty((len(labels), 12, 5000), dtype=np.float32)
        scale = read_json(folder / 'scale.json')['scale']
        with torch.no_grad():
            for offset in range(0, len(labels), generation['batch_size']):
                group = labels[offset:offset + generation['batch_size']]
                noise = torch.randn(len(group), generator.latent, generator=rng).to(device)
                synthetic[offset:offset+len(group)] = generator(noise, torch.as_tensor(group, device=device)).cpu().numpy() * scale
        np.save(folder / 'synthetic.npy', synthetic)
        save_csv(folder / 'synthetic_labels.csv', pd.DataFrame({'sample_index': np.arange(len(labels)), 'label': labels}))
        write_json(marker, {'case_hash': case_hash, 'generator_sha256': sha256_file(folder / 'generator.pth'),
            'files': file_manifest(folder, ['synthetic.npy', 'synthetic_labels.csv'])})
    del generator, discriminator; gc.collect()
    if device.type == 'mps': torch.mps.empty_cache()
    scale = read_json(folder / 'scale.json')['scale']
    synthetic = np.load(folder / 'synthetic.npy', mmap_mode='r')
    labels = pd.read_csv(folder / 'synthetic_labels.csv').label.to_numpy()
    print(f'QC {name}: full-native copy/diversity and fit/reference feature screens', flush=True)
    numeric, neighbours = numerical_screen(synthetic, labels, X, gan_table, plan['gan_fit_ids'], scale, cfg['quality_gate'])
    files = ['prepared.json', 'trained.json', 'generated.json', 'synthetic.npy', 'synthetic_labels.csv']
    if neighbours is not None:
        save_csv(folder / 'nearest_fit.csv', neighbours); files.append('nearest_fit.csv')
    failed = []
    if numeric['finite']:
        fake = pd.concat([features(np.asarray(synthetic[o:o+16], dtype=np.float64) / scale)[0]
                          for o in range(0, len(synthetic), 16)], ignore_index=True)
        fake.insert(0, 'label', labels); fake.insert(1, 'weight', 1.)
        save_csv(folder / 'synthetic_features.csv', fake)
        distances, failed = compare_features(pd.read_csv(folder / 'fit_features.csv'),
            pd.read_csv(folder / 'reference_features.csv'), fake,
            read_json(folder / 'feature_families.json'), cfg['quality_gate'])
        save_csv(folder / 'feature_distances.csv', distances)
        files += ['synthetic_features.csv', 'feature_distances.csv']
    result = {'experiment_hash': saved['experiment_hash'], 'case_hash': case_hash,
              'passed': bool(numeric['passed'] and not failed), 'numerical_screen': numeric,
              'failed_families': failed, 'role': 'engineering_screen_not_clinical_validation',
              'classifier_or_outer_evaluation_accessed': False, 'files': file_manifest(folder, files)}
    write_json(folder / 'quality.json', result)
    print(f'QC {name}: passed={result["passed"]} errors={numeric["errors"]} failed_families={failed}', flush=True)
    if not result['passed']:
        write_json(run / 'stopped_quality.json', {'case': name, 'quality_sha256': sha256_file(folder / 'quality.json'),
                   'reason': 'prespecified_quality_failure', 'scores_not_used_for_gate': True,
                   'action': 'stop_run_no_gate_relaxation_no_retry_no_silent_fallback'})
    return require_quality(folder)


def fit_cnn(run, X, table, train, validation, candidate, seed, device, folder, gan_folder, epochs=None):
    p = baseline.protocol(); settings = p['training']
    require_quality(gan_folder)
    plan = read_json(gan_folder / 'identity.json')['scope']
    if sorted(train) != plan['classifier_training_ids'] or set(validation) & (set(plan['gan_fit_ids']) | set(plan['gan_reference_ids'])):
        raise RuntimeError('Classifier and synthetic training scope mismatch')
    spec = {'experiment_hash': read_json(run / 'protocol.json')['experiment_hash'],
            'train': sorted(train), 'validation': sorted(validation), 'candidate': candidate,
            'seed': seed, 'device': str(device), 'epochs': epochs, 'GAN_quality_sha256': sha256_file(gan_folder / 'quality.json')}
    baseline.bind(folder, spec)
    if (folder / 'complete.json').exists():
        result = read_json(folder / 'complete.json'); check_files(folder, result); return result
    scaler = baseline.training_scaler(X, table, train, folder / 'scaler')
    seed_everything(seed)
    synthetic = np.load(gan_folder / 'synthetic.npy', mmap_mode='r')
    labels = pd.read_csv(gan_folder / 'synthetic_labels.csv').label.to_numpy()
    bags = BinaryGanBags(X, table, train, scaler, synthetic, labels, settings['windows_per_patient_bag'], seed)
    batches = DataLoader(bags, batch_size=candidate['batch_size'] // settings['windows_per_patient_bag'],
                         shuffle=True, num_workers=0, collate_fn=collate_bags,
                         generator=torch.Generator().manual_seed(seed))
    dataset = PatientBags(X, table, validation, scaler) if validation else None
    model = build('cnn_only', p['cnn']).to(device)
    seed_everything(seed + 20000)
    opt = torch.optim.AdamW(model.parameters(), lr=candidate['learning_rate'], weight_decay=settings['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=settings['scheduler_t_max'], eta_min=settings['minimum_lr'])
    real_labels = table[table.hospital_id.isin(train)].drop_duplicates('hospital_id').label
    counts = np.bincount(real_labels, minlength=2)
    weights = torch.tensor(len(real_labels) / (2 * counts), dtype=torch.float32, device=device)
    history, start_epoch, best, best_epoch, stale, elapsed_before = [], 0, -1., 0, 0, 0.
    state_path = folder / 'last.pt'
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['identity_hash'] != canonical_hash(spec):
            raise RuntimeError('CNN resume identity mismatch')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']); restore_rng(state['rng'])
        batches.generator.set_state(state['loader_rng']); bags.generator.set_state(state['dataset_rng'])
        bags.augmentation_generator.set_state(state['augmentation_rng'])
        history, start_epoch, best, best_epoch, stale = state['history'], state['epoch'], state['best'], state['best_epoch'], state['stale']
        elapsed_before = state['elapsed_seconds']
    began = time.monotonic(); limit = settings['epochs'] if dataset is not None else epochs
    if limit is None or limit < 1: raise ValueError('Positive fixed refit epoch budget required')
    for epoch in range(start_epoch, limit):
        if dataset is not None and stale >= settings['patience']: break
        t = time.monotonic(); bags.replacements = 0
        row = {'epoch': epoch+1, **train_epoch(model, batches, opt, device, weights, settings['gradient_clip'], 'bag'),
               'synthetic_window_replacements': bags.replacements}
        if dataset is not None:
            ids, y, prob, _ = predict(model, dataset, device, settings['evaluation_segment_chunk'])
            metric = baseline.scores(y, prob[:, 1])['macro_f1']; row['inner_validation_macro_f1'] = metric
            if metric > best:
                best, best_epoch, stale = metric, epoch+1, 0
                save_torch(folder / 'selected.pth', cpu_weights(model))
            else: stale += 1
        else: best_epoch = epoch+1
        scheduler.step(); row['seconds'] = time.monotonic()-t; history.append(row)
        save_torch(state_path, {'identity_hash': canonical_hash(spec), 'model': cpu_weights(model),
            'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict(), 'rng': rng_state(),
            'loader_rng': batches.generator.get_state(), 'dataset_rng': bags.generator.get_state(),
            'augmentation_rng': bags.augmentation_generator.get_state(), 'history': history,
            'epoch': epoch+1, 'best': best, 'best_epoch': best_epoch, 'stale': stale,
            'elapsed_seconds': elapsed_before + time.monotonic()-began})
        save_csv(folder / 'history.csv', pd.DataFrame(history))
        print(f'{folder.relative_to(run)} epoch={epoch+1} seconds={row["seconds"]:.1f}' +
              (f' inner_F1={metric:.4f}' if dataset is not None else ''), flush=True)
    files = ['identity.json', 'history.csv', 'scaler/provenance.json', 'scaler/scaler.joblib']
    if dataset is not None:
        model.load_state_dict(torch.load(folder / 'selected.pth', map_location='cpu', weights_only=True))
        ids, y, prob, _ = predict(model, dataset, device, settings['evaluation_segment_chunk'])
        save_csv(folder / 'validation_predictions.csv', pd.DataFrame({'hospital_id': ids, 'true_label': y, 'probability_RVOT': prob[:, 1]}))
        result = baseline.scores(y, prob[:, 1]); files += ['selected.pth', 'validation_predictions.csv']
    else:
        save_torch(folder / 'model.pth', cpu_weights(model)); result = {'fit_complete': True}; files += ['model.pth']
    result.update(best_epoch=best_epoch, epochs_run=len(history), elapsed_seconds=elapsed_before+time.monotonic()-began,
                  files=file_manifest(folder, files))
    write_json(folder / 'complete.json', result)
    save_torch(state_path, {'completed': True, 'best_epoch': best_epoch})
    del model, batches, bags, opt, scheduler; gc.collect()
    if device.type == 'mps': torch.mps.empty_cache()
    return result


def run_nested(run, device):
    saved = verify(run); smoke_result = read_json(run / 'smoke.json')
    if not smoke_result['passed'] or smoke_result['device'] != str(device) or smoke_result['experiment_hash'] != saved['experiment_hash']:
        raise RuntimeError('Smoke must pass on the frozen experiment and selected device')
    p = baseline.protocol(); X, table, gan_table, _, _ = get_data()
    plans = read_json(run / 'plans.json'); splits = read_json(source() / 'splits.json')
    with lock(run / '.training.lock'):
        for outer in splits:
            f = outer['outer']; base = run / f'outer_{f}'
            # Exactly three inner training generators, shared across the fixed candidate grid.
            for inner in outer['inners']:
                name = f'outer_{f}/gan/inner_{inner["inner"]}'
                write_json(run / 'progress.json', {'stage': 'GAN', 'case': name})
                fit_generate_qc(run, name, plans[name], X, gan_table, device)
            rows = []
            for candidate in p['cnn']['candidates']:
                for inner in outer['inners']:
                    k = inner['inner']; seed = p['training']['inner_seed'] + f*100 + k*1000
                    folder = base / 'inner/cnn_gan' / candidate['id'] / f'inner_{k}'
                    write_json(run / 'progress.json', {'stage': 'CNN_inner', 'case': str(folder.relative_to(run))})
                    result = fit_cnn(run, X, table, inner['train_ids'], inner['validation_ids'], candidate,
                                     seed, device, folder, base / f'gan/inner_{k}')
                    rows.append({'candidate': candidate['id'], 'inner': k,
                                 **{k: v for k, v in result.items() if k != 'files'}})
            choice, summary = baseline.select(rows); save_csv(base / 'cnn_inner_summary.csv', summary)
            selected = next(c for c in p['cnn']['candidates'] if c['id'] == choice)
            epochs = int(np.median([r['best_epoch'] for r in rows if r['candidate'] == choice]))
            selection = {'candidate': selected, 'refit_epochs': epochs, 'selection_uses': 'inner validation only'}
            if (base / 'selection.json').exists() and read_json(base / 'selection.json') != selection:
                raise RuntimeError('Frozen classifier selection changed')
            write_json(base / 'selection.json', selection)
            name = f'outer_{f}/gan/refit'; write_json(run / 'progress.json', {'stage': 'GAN', 'case': name})
            fit_generate_qc(run, name, plans[name], X, gan_table, device)
            probabilities = []
            for seed in p['training']['outer_seeds']:
                folder = base / 'refit/cnn_gan' / f'seed_{seed}'
                write_json(run / 'progress.json', {'stage': 'CNN_refit', 'case': str(folder.relative_to(run))})
                fit_cnn(run, X, table, outer['train_ids'], [], selected, seed+100*f,
                        device, folder, base / 'gan/refit', epochs)
                scaler = joblib.load(folder / 'scaler/scaler.joblib')
                network = build('cnn_only', p['cnn']).to(device)
                network.load_state_dict(torch.load(folder / 'model.pth', map_location='cpu', weights_only=True))
                ids, y, prob, _ = predict(network, PatientBags(X, table, outer['test_ids'], scaler),
                                         device, p['training']['evaluation_segment_chunk'])
                probabilities.append(prob[:, 1]); del network; gc.collect()
                if device.type == 'mps': torch.mps.empty_cache()
            output = {'hospital_id': ids, 'true_label': y, 'outer_fold': f,
                      'cnn_gan_probability_RVOT': np.mean(probabilities, axis=0)}
            for i, seed in enumerate(p['training']['outer_seeds']): output[f'cnn_gan_seed_{seed}'] = probabilities[i]
            save_csv(base / 'test_predictions.csv', pd.DataFrame(output))
            print(f'OUTER {f} saved; no performance-driven changes allowed', flush=True)
        report(run)
        write_json(run / 'progress.json', {'stage': 'complete', 'case': 'reports/complete.json'})


def report(run):
    saved = verify(run); p = baseline.protocol()
    paths = [run / f'outer_{i}/test_predictions.csv' for i in range(1, 6)]
    if not all(q.exists() for q in paths):
        raise RuntimeError('Aggregate report locked until all five folds complete')
    values = pd.concat([pd.read_csv(q, dtype={'hospital_id': str}) for q in paths], ignore_index=True)
    old = pd.read_csv(source() / 'reports/outer_oof.csv', dtype={'hospital_id': str})
    frame = old.merge(values, on=['hospital_id', 'true_label', 'outer_fold'], validate='one_to_one')
    if len(frame) != 334 or frame.hospital_id.duplicated().any(): raise RuntimeError('OOF coverage mismatch')
    out = run / 'reports'; out.mkdir(exist_ok=True); save_csv(out / 'outer_oof.csv', frame)
    subsets = {'all': np.ones(len(frame), bool), 'pvc_only': frame.Type.eq('PVC'),
               'no_summit': ~frame.Sublocation.eq('Summit'), 'historical_289': frame.historical_pool.isin(['development', 'test'])}
    rows = []
    for subset, mask in subsets.items():
        group = frame[mask]
        for family in ['cnn', 'cnn_gan', 'rf']:
            prob = group[f'{family}_probability_RVOT'].to_numpy(); y = group.true_label.to_numpy()
            rows.append({'subset': subset, 'model': family, 'patients': len(group), **baseline.scores(y, prob),
                         'confusion_matrix': json.dumps(confusion_matrix(y, prob > .5, labels=[0, 1]).tolist())})
    save_csv(out / 'metrics.csv', pd.DataFrame(rows))
    folds, seeds = [], []
    for family in ['cnn', 'cnn_gan', 'rf']:
        for fold, group in frame.groupby('outer_fold'):
            folds.append({'model': family, 'outer_fold': fold, **baseline.scores(group.true_label, group[f'{family}_probability_RVOT'])})
        for seed in p['training']['outer_seeds']:
            seeds.append({'model': family, 'seed': seed, **baseline.scores(frame.true_label, frame[f'{family}_seed_{seed}'])})
    save_csv(out / 'fold_metrics.csv', pd.DataFrame(folds)); save_csv(out / 'single_seed_oof_metrics.csv', pd.DataFrame(seeds))
    y = frame.true_label.to_numpy(); groups = [np.flatnonzero(y == c) for c in [0, 1]]
    rng = np.random.default_rng(p['evaluation']['bootstrap_seed']); draws = {'cnn': [], 'rf': []}
    for _ in range(p['evaluation']['bootstrap_resamples']):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        augmented = baseline.scores(y[idx], frame.cnn_gan_probability_RVOT.to_numpy()[idx])
        for family in draws:
            comparison = baseline.scores(y[idx], frame[f'{family}_probability_RVOT'].to_numpy()[idx])
            draws[family].append({k: augmented[k] - comparison[k] for k in augmented})
    intervals = {}
    for family, records in draws.items():
        boot = pd.DataFrame(records)
        intervals[f'cnn_gan_minus_{family}'] = {k: [float(boot[k].quantile(.025)), float(boot[k].quantile(.975))] for k in boot}
    write_json(out / 'paired_intervals.json', {'scope': p['evaluation']['bootstrap_scope'], 'ci95': intervals,
               'exploratory_followup': True, 'confirmatory_significance_claim': False})
    files = ['outer_oof.csv', 'metrics.csv', 'fold_metrics.csv', 'single_seed_oof_metrics.csv', 'paired_intervals.json']
    write_json(out / 'complete.json', {'experiment_hash': saved['experiment_hash'], 'patients': len(frame),
               'GAN_fits': 20, 'CNN_fits': 70, 'primary': protocol()['comparison']['primary'],
               'interpretation': protocol()['interpretation'], 'files': file_manifest(out, files)})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def status(run):
    current = []
    for path in sorted(run.glob('outer_*/**/history.csv')):
        done = 'trained.json' if '/gan/' in str(path) else 'complete.json'
        if not (path.parent / done).exists():
            f = pd.read_csv(path)
            current.append({'case': str(path.parent.relative_to(run)), 'epochs': len(f), 'epoch_seconds': float(f.seconds.sum())})
    print(json.dumps({'run': str(run), 'prepared': (run / 'prepared.json').exists(),
        'smoke': (run / 'smoke.json').exists(), 'GAN_trained': len(list(run.glob('outer_*/gan/*/trained.json'))),
        'GAN_quality_passed': sum(read_json(q)['passed'] for q in run.glob('outer_*/gan/*/quality.json')),
        'CNN_complete': len(list(run.glob('outer_*/inner/cnn_gan/*/*/complete.json'))) + len(list(run.glob('outer_*/refit/cnn_gan/*/complete.json'))),
        'outer_folds_complete': len(list(run.glob('outer_*/test_predictions.csv'))),
        'all_complete': (run / 'reports/complete.json').exists(), 'stopped_quality': (run / 'stopped_quality.json').exists(),
        'progress': read_json(run / 'progress.json') if (run / 'progress.json').exists() else None,
        'incomplete_cases': current}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'smoke', 'run', 'status', 'report'])
    parser.add_argument('--run-id', default=DEFAULT); parser.add_argument('--device', default='mps')
    args = parser.parse_args(); run = baseline.directory(args.run_id)
    torch.set_num_threads(protocol()['execution']['cpu_threads']); torch.set_num_interop_threads(1)
    if args.stage in ['smoke', 'run']:
        device = choose_device(args.device)
        if args.stage == 'smoke': smoke(run, device)
        else: run_nested(run, device)
    else: {'prepare': prepare, 'status': status, 'report': report}[args.stage](run)


if __name__ == '__main__': main()
