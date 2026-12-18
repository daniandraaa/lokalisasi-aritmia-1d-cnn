"""Tahap ablasi V14 biner (lihat PRAREGISTRASI_ABLASI_CNN_PATCHTST_V14).

CV: CNN saja dan PatchTST saja, arm baseline (LR 1e-3, batch 32, tanpa GAN) dan fine-tuning (konfigurasi
CNN-PatchTST V14: G02, LR 1e-4, batch 32, GAN), 5 fold x 3 seed, berpasangan dengan fit CNN-PatchTST V14.
Final/test: arm fine-tuning, seed 42-46, epoch = median best epoch CV arm tersebut; test hanya setelah
semua final selesai. Seleksi apa pun tidak memakai test.
"""
import argparse
import gc
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode
from src.artifacts import ROOT, canonical_hash, choose_device, lock, read_json, seed_everything, sha256_file, write_json
from src.evaluation import prediction_table
from src.experiment import bind_case
from src.splits import fold_indices
from research_v3.sampling import patient_class_weights
from research_v4.data import scaler_for
from research_v4.training import fit, predict
from research_v13 import gan_final
from research_v13.analysis import bootstrap_difference, holm, mcnemar_exact, wilcoxon
from research_v13.data import PatientBags, load_pool as v13_load_pool
from research_v14.common import context as v14_context, cv_directory as v14_cv_directory
from research_v14.experiment import binary_scores, binary_table, load_development, make_loader, report, settings_for
from analysis_v14.efficiency import timed
from .models import ARCHITECTURES, build, cnn_stride

RUN = ROOT / 'results/research_v14/20261015_ablation_cnn_patchtst_v14'
V14_FINAL = ROOT / 'results/research_v14/20261008_binary_patchtst_final_test_v14'
PREREGISTRATION = ROOT / 'docs/revisi/PRAREGISTRASI_ABLASI_CNN_PATCHTST_V14_20261015.md'
NEW = ['cnn_only', 'patchtst_only']
ARMS = ['baseline', 'finetune']
FINAL_SEEDS = [42, 43, 44, 45, 46]


def code_hashes():
    return {p.name: sha256_file(p) for p in sorted((ROOT / 'research_v14_ablation').glob('*.py'))}


def require_preregistered():
    text = PREREGISTRATION.read_text()
    for name, digest in code_hashes().items():
        if f'{name}: {digest}' not in text:
            raise RuntimeError(f'Kode {name} berubah setelah pra-registrasi')


def scenario(study, arm):
    return study.scenarios['patchtst'][arm]


def prepare(study):
    require_preregistered()
    expected = json.loads(json.dumps({'v14_cv_hash': study.signature, 'scenarios': {a: scenario(study, a) for a in ARMS},
                                      'model_config': study.model_config, 'development_cache': study.identity['development_cache'],
                                      'final_seeds': FINAL_SEEDS, 'code': code_hashes()}))
    path = RUN / 'protocol.json'
    if path.exists() and read_json(path) != expected:
        raise RuntimeError('Identitas ablasi berubah; gunakan folder run baru')
    RUN.mkdir(parents=True, exist_ok=True); write_json(path, expected)
    return expected


def cv_directory(name, arm, fold, seed):
    if name == 'cnn_patchtst':
        raise ValueError('CNN-PatchTST memakai hasil V14')
    return RUN / 'cv' / name / arm / f'fold_{fold}' / f'seed_{seed}'


def smoke(study, device):
    prepare(study)
    X, table = load_development(study)
    manifest = study.v13.folds[0]; train, _ = fold_indices(table, manifest)
    scaler = scaler_for(RUN, 'fold_1', X, table, train, manifest['train_ids'])
    for name in NEW:
        for arm in ARMS:
            seed_everything(1542)
            loader = make_loader(study, X, table, manifest['train_ids'], scaler, scenario(study, arm), 1542, study.v13.gan.folder(1))
            values, labels, mask, _ = next(iter(loader))
            network = build(name, study.model_config).to(device).train()
            optimizer = torch.optim.AdamW(network.parameters(), lr=scenario(study, arm)['learning_rate'])
            logp = network(values.to(device), mask.to(device))
            loss = F.nll_loss(logp, labels.to(device), weight=patient_class_weights(table.iloc[train], 2).to(device))
            loss.backward(); optimizer.step()
            if logp.shape[1] != 2 or not torch.isfinite(loss):
                raise RuntimeError(f'Smoke gagal {name}/{arm}')
            print(f'SMOKE PASS {name}/{arm} batch={list(values.shape)} keluaran={logp.shape[1]} kelas', flush=True)
            del network, optimizer, loader; gc.collect()
    write_json(RUN / 'smoke.json', {'device': str(device), 'passed': True, 'protocol_hash': canonical_hash(read_json(RUN / 'protocol.json'))})


def cv(study, device):
    protocol = prepare(study)
    if not (RUN / 'smoke.json').exists():
        raise RuntimeError('Jalankan smoke dahulu')
    X, table = load_development(study)
    for name in NEW:
        for arm in ARMS:
            sc = scenario(study, arm); s = settings_for(study, sc)
            for fold in study.protocol['folds']:
                manifest = study.v13.folds[fold - 1]; train, _ = fold_indices(table, manifest)
                synthetic = study.v13.gan.folder(fold) if sc['augmentation'] == 'gan' else None
                for seed in study.protocol['cv_seeds']:
                    folder = cv_directory(name, arm, fold, seed); effective = seed + 100 * fold
                    with lock(folder / '.lock'):
                        bind_case(folder, {'protocol_hash': canonical_hash(protocol), 'device': str(device), 'model': name,
                                           'arm': arm, 'scenario': sc, 'fold': fold, 'seed': seed, 'effective_seed': effective})
                        if (folder / 'metrics.json').exists():
                            continue
                        scaler = scaler_for(RUN, f'fold_{fold}', X, table, train, manifest['train_ids'])
                        seed_everything(effective)
                        loader = make_loader(study, X, table, manifest['train_ids'], scaler, sc, effective, synthetic)
                        validation = PatientBags(X, table, manifest['validation_ids'], scaler)
                        network = build(name, study.model_config).to(device)
                        seed_everything(effective + 20000)
                        print(f'ABLASI CV {name}/{arm} ({sc["id"]}) fold{fold} seed={seed}', flush=True)
                        try:
                            fit(network, loader, validation, device, s, folder, study.class_names,
                                patient_class_weights(table.iloc[train], 2), study.protocol['evaluation_segment_chunk'])
                        finally:
                            del network, loader, validation; gc.collect()
                            if device.type == 'mps': torch.mps.empty_cache()


def validation_scores(folder):
    frame = pd.read_csv(folder / 'validation_predictions.csv', dtype={'hospital_id': str}).sort_values('hospital_id')
    return frame.hospital_id.tolist(), binary_scores(frame.true_label.to_numpy(), frame.probability_RVOT.to_numpy())


def cv_table(study):
    rows = []
    for name in ARCHITECTURES:
        for arm in ARMS:
            for fold in study.protocol['folds']:
                for seed in study.protocol['cv_seeds']:
                    folder = v14_cv_directory(study, 'patchtst', arm, fold, seed) if name == 'cnn_patchtst' else cv_directory(name, arm, fold, seed)
                    if not (folder / 'metrics.json').exists():
                        raise RuntimeError(f'CV belum lengkap: {folder}')
                    ids, m = validation_scores(folder)
                    rows.append({'model': name, 'arm': arm, 'fold': fold, 'seed': seed, 'patients': ','.join(ids),
                                 'best_epoch': read_json(folder / 'metrics.json')['best_epoch'],
                                 'minutes': read_json(folder / 'metrics.json')['elapsed_seconds'] / 60, **m})
    frame = pd.DataFrame(rows)
    if frame.groupby(['arm', 'fold', 'seed']).patients.nunique().max() != 1:
        raise RuntimeError('Pasien validasi antar-model tidak identik')
    return frame.drop(columns='patients')


def compare(study):
    require_preregistered()
    cases = cv_table(study)
    summary = cases.groupby(['model', 'arm'], sort=False).agg(
        f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'), auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'),
        balanced_accuracy_mean=('balanced_accuracy', 'mean'), sensitivity_LVOT_mean=('sensitivity_LVOT', 'mean'),
        sensitivity_RVOT_mean=('sensitivity_RVOT', 'mean'), median_best_epoch=('best_epoch', 'median'),
        minutes_per_fit=('minutes', 'mean')).reset_index()
    tests = []
    for arm in ARMS:
        ref = cases[(cases.model == 'cnn_patchtst') & (cases.arm == arm)].set_index(['fold', 'seed'])
        for name in NEW:
            other = cases[(cases.model == name) & (cases.arm == arm)].set_index(['fold', 'seed']).loc[ref.index]
            for metric in ('f1', 'auc'):
                w = wilcoxon(other[metric], ref[metric])
                tests.append({'arm': arm, 'pembanding': name, 'metric': metric, 'ablasi_mean': float(other[metric].mean()),
                              'cnn_patchtst_mean': float(ref[metric].mean()), 'delta_cnn_patchtst_minus_ablasi': w['mean_difference'],
                              'p_value': w['p_value']})
    tests = pd.DataFrame(tests)
    for (arm, metric), g in tests.groupby(['arm', 'metric']):
        tests.loc[g.index, 'p_holm'] = holm(g.p_value)
    out = RUN / 'reports'; out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(out / 'cv_cases.csv', index=False); summary.to_csv(out / 'cv_summary.csv', index=False)
    tests.to_csv(out / 'cv_wilcoxon.csv', index=False)
    plot_cv(cases, out)
    pd.set_option('display.width', 220)
    print(summary.round(3).to_string(index=False)); print(tests.round(4).to_string(index=False))


def plot_cv(cases, out):
    from src.reports import plotting
    plt = plotting(RUN); fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    order = list(ARCHITECTURES)
    for ax, arm in zip(axes, ARMS):
        g = cases[cases.arm == arm]
        pivot = g.pivot_table(index=['fold', 'seed'], columns='model', values='f1')[order]
        for _, row in pivot.iterrows():
            ax.plot(range(3), row.values, color='gray', alpha=.3, lw=.8)
        ax.boxplot([pivot[c] for c in order], positions=range(3), widths=.35)
        ax.set_xticks(range(3)); ax.set_xticklabels([ARCHITECTURES[c] for c in order])
        ax.set_title(f'{arm} — 15 pasangan fold × seed'); ax.set_ylabel('Macro-F1 LVOT vs RVOT (CV)')
    fig.tight_layout(); fig.savefig(out / 'cv_ablasi_f1.png', dpi=170); plt.close(fig)


def final(study, device):
    require_preregistered(); protocol = prepare(study)
    summary = pd.read_csv(RUN / 'reports/cv_summary.csv')
    X, table = load_development(study)
    ids = table.hospital_id.unique().tolist(); train = np.arange(len(X))
    sc = scenario(study, 'finetune'); synthetic = gan_final.require_quality(study.v13)
    for name in NEW:
        epochs = int(round(summary[(summary.model == name) & (summary.arm == 'finetune')].median_best_epoch.iloc[0]))
        s = {**settings_for(study, sc), 'epochs': epochs}
        for seed in FINAL_SEEDS:
            folder = RUN / 'final' / name / f'seed_{seed}'
            with lock(folder / '.lock'):
                bind_case(folder, {'protocol_hash': canonical_hash(protocol), 'device': str(device), 'model': name,
                                   'scenario': sc, 'seed': seed, 'epochs': epochs})
                if (folder / 'metrics.json').exists():
                    continue
                scaler = scaler_for(RUN, 'final', X, table, train, ids)
                seed_everything(seed)
                loader = make_loader(study, X, table, ids, scaler, sc, seed, synthetic)
                network = build(name, study.model_config).to(device)
                seed_everything(seed + 20000)
                print(f'ABLASI FINAL {name} seed={seed} epoch={epochs}', flush=True)
                try:
                    fit(network, loader, None, device, s, folder, study.class_names, patient_class_weights(table, 2),
                        study.protocol['evaluation_segment_chunk'])
                finally:
                    del network, loader; gc.collect()
                    if device.type == 'mps': torch.mps.empty_cache()


def final_folder(name, seed):
    return V14_FINAL / 'final' / f'seed_{seed}' if name == 'cnn_patchtst' else RUN / 'final' / name / f'seed_{seed}'


def test(study, device):
    require_preregistered()
    if not all((final_folder(n, s) / 'metrics.json').exists() for n in ARCHITECTURES for s in FINAL_SEEDS):
        raise RuntimeError('Test terkunci: semua model final ablasi harus lengkap')
    X, table = v13_load_pool(study.v13, 'test'); table = binary_table(study, table)
    dataset = PatientBags(X, table, table.hospital_id.unique(), joblib.load(RUN / 'scalers/final/scaler.joblib'))
    for name in NEW:
        for seed in FINAL_SEEDS:
            trained = final_folder(name, seed); folder = RUN / 'test' / name / f'seed_{seed}'
            with lock(folder / '.lock'):
                bind_case(folder, {'final_model_sha256': sha256_file(trained / 'model.pth')})
                if (folder / 'metrics.json').exists():
                    continue
                network = build(name, study.model_config).to(device)
                network.load_state_dict(torch.load(trained / 'model.pth', map_location='cpu', weights_only=True))
                pids, truth, probability, _ = predict(network, dataset, device, study.protocol['evaluation_segment_chunk'])
                prediction_table(pids, truth, probability, study.class_names).to_csv(folder / 'patient_predictions.csv', index=False)
                result = {**report(truth, probability, study.class_names), 'test_role': 'historical_holdout_previously_observed'}
                write_json(folder / 'metrics.json', result)
                print(f'TEST {name} seed={seed} F1={result["metrics"]["f1"]:.4f} AUC={result["metrics"]["auc"]:.4f}', flush=True)
                del network; gc.collect()


def test_predictions(name):
    folder = (lambda s: V14_FINAL / 'test' / f'seed_{s}') if name == 'cnn_patchtst' else (lambda s: RUN / 'test' / name / f'seed_{s}')
    frames = [pd.read_csv(folder(s) / 'patient_predictions.csv', dtype={'hospital_id': str}).sort_values('hospital_id') for s in FINAL_SEEDS]
    return frames[0].hospital_id.tolist(), frames[0].true_label.to_numpy(), [f.probability_RVOT.to_numpy() for f in frames]


def flops_per_window(network):
    with FlopCounterMode(display=False) as counter, torch.enable_grad():
        network.backbone(torch.randn(1, 12, 5000))
    return counter.get_total_flops()


def analyze(study):
    require_preregistered()
    rows, ensembles = [], {}
    ids0 = None
    for name in ARCHITECTURES:
        ids, y, probs = test_predictions(name)
        if ids0 is not None and ids != ids0:
            raise RuntimeError('Pasien test antar-model tidak identik')
        ids0 = ids
        per_seed = [binary_scores(y, p) for p in probs]; ens = np.mean(probs, axis=0); ensembles[name] = ens
        e = binary_scores(y, ens)
        rows.append({'model': name, 'f1_mean_5seed': np.mean([m['f1'] for m in per_seed]), 'f1_sd_5seed': np.std([m['f1'] for m in per_seed], ddof=1),
                     'auc_mean_5seed': np.mean([m['auc'] for m in per_seed]), **{f'{k}_ensemble': v for k, v in e.items()}})
    test_table = pd.DataFrame(rows)
    pairs = []
    for name in NEW:
        a, b = ensembles[name], ensembles['cnn_patchtst']
        pairs.append({'pembanding': name, **mcnemar_exact((a > .5).astype(int) == y, (b > .5).astype(int) == y),
                      **bootstrap_difference(y, np.column_stack([1 - a, a]), np.column_stack([1 - b, b]), 5000, 20261008)})
    pairs = pd.DataFrame(pairs)
    X, table = load_development(study)
    scaler = joblib.load(RUN / 'scalers/final/scaler.joblib')
    dataset = PatientBags(X, table, sorted(table.hospital_id.unique())[:30], scaler)
    compute = []
    for name in ARCHITECTURES:
        network = build(name, study.model_config)
        network.load_state_dict(torch.load(final_folder(name, 42) / 'model.pth', map_location='cpu', weights_only=True)); network.eval()
        row = {'model': name, 'parameter': sum(p.numel() for p in network.parameters()),
               'ukuran_bobot_mb': sum(t.numel() * t.element_size() for t in network.state_dict().values()) / 1024**2,
               'gflops_per_window': flops_per_window(network) / 1e9}
        for device_name in ('cpu', 'mps'):
            if device_name == 'mps' and not torch.backends.mps.is_available():
                continue
            device = torch.device(device_name); network.to(device)
            row[f'inferensi_ms_per_pasien_{device_name}'] = timed(network, dataset, device, len(dataset), study.protocol['evaluation_segment_chunk'])[0]
        compute.append(row); network.cpu(); del network; gc.collect()
    compute = pd.DataFrame(compute)
    stride = cnn_stride(study.model_config); patch = stride * study.model_config['patch_size']
    info = pd.DataFrame([
        {'model': 'cnn_only', 'ekstraksi_fitur_lokal': 'CNN 4 lapisan (receptive field ±27 ms)', 'token': '312 fitur × 8 ms',
         'interaksi_antar_bagian_sinyal': 'tidak ada (rata-rata global)', 'konteks': 'lokal ±27 ms per fitur'},
        {'model': 'patchtst_only', 'ekstraksi_fitur_lokal': 'tidak ada (proyeksi linear sampel mentah)',
         'token': f'20 patch × {patch / 2000 * 1000:.0f} ms ({patch} sampel × 12 sadapan)',
         'interaksi_antar_bagian_sinyal': 'self-attention antar-patch', 'konteks': 'seluruh window 2,5 s'},
        {'model': 'cnn_patchtst', 'ekstraksi_fitur_lokal': 'CNN 4 lapisan (receptive field ±27 ms)',
         'token': f'20 patch × {patch / 2000 * 1000:.0f} ms (16 fitur CNN per patch)',
         'interaksi_antar_bagian_sinyal': 'self-attention antar-patch', 'konteks': 'seluruh window 2,5 s'}])
    out = RUN / 'reports'; out.mkdir(parents=True, exist_ok=True)
    test_table.to_csv(out / 'test_summary.csv', index=False); pairs.to_csv(out / 'test_vs_cnn_patchtst.csv', index=False)
    compute.to_csv(out / 'komputasi.csv', index=False); info.to_csv(out / 'detail_informasi.csv', index=False)
    write_json(out / 'manifest.json', {'code': code_hashes(), 'preregistration_sha256': sha256_file(PREREGISTRATION),
                                       'test_used_for_selection': False})
    pd.set_option('display.width', 220)
    for t in (test_table, pairs, compute): print(t.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['smoke', 'cv', 'compare', 'final', 'test', 'analyze'])
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    args = parser.parse_args()
    study = v14_context()
    stage = {'smoke': smoke, 'cv': cv, 'final': final, 'test': test}
    if args.stage in stage: stage[args.stage](study, choose_device(args.device))
    elif args.stage == 'compare': compare(study)
    else: analyze(study)
