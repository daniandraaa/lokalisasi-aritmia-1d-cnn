"""Reviewer comment 7: training uses bags of 4 windows, inference averages all complete windows.

Uses the saved nested outer refit CNNs (5 outer folds x 5 seeds, no retraining) on their own outer-test patients.
Patient probability = mean of window RVOT probabilities (mean pooling), then mean over seeds; this reproduces
test_predictions.csv, which is checked before any analysis.

Conditions, fixed before computing results:
- all: every complete window (deployed rule, reference).
- random k in {1, 2, 4}: 200 draws per patient of k windows without replacement (same subset for all seeds);
  patients with <= k windows keep all windows and are counted separately.
- first k in {1, 2, 4}: the first k consecutive windows, i.e. a shorter acquisition (k windows = 1.25 * (k + 1) s).
Metrics on all 334 patients, threshold 0.5. Output: results/agers_revision/20261026_window_count_v1/.
"""
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score

from src.artifacts import ROOT, read_json, write_json
from research_v14_ablation.models import build
from .run import data, protocol

RUN = ROOT / 'results/agers_revision/20261022_full334_nested_v1'
OUT = ROOT / 'results/agers_revision/20261026_window_count_v1'
KS, DRAWS, SEED = [1, 2, 4], 200, 20261026


def window_probabilities(p, X, table):
    """{hospital_id: array(seeds, windows)} of RVOT probability, CPU, eval mode."""
    rows, out = table.groupby('hospital_id').indices, {}
    for outer in read_json(RUN / 'splits.json'):
        base = RUN / f"outer_{outer['outer']}" / 'refit' / 'cnn'
        per_seed = []
        for seed in p['training']['outer_seeds']:
            scaler = joblib.load(base / f'seed_{seed}' / 'scaler/scaler.joblib')
            model = build('cnn_only', p['cnn']).eval()
            model.load_state_dict(torch.load(base / f'seed_{seed}' / 'model.pth', map_location='cpu', weights_only=True))
            mean, scale = np.asarray(scaler.mean_, np.float32)[:, None], np.asarray(scaler.scale_, np.float32)[:, None]
            probs = {}
            with torch.inference_mode():
                for hid in outer['test_ids']:
                    x = torch.from_numpy((np.asarray(X[np.sort(rows[hid])], np.float32) - mean) / scale)
                    probs[hid] = torch.cat([model.segment_outputs(b)[0] for b in x.split(8)]).exp()[:, 1].numpy()
            per_seed.append(probs)
        for hid in outer['test_ids']:
            out[hid] = np.stack([s[hid] for s in per_seed])
    return out


def scores(y, prob):
    pred = (prob > .5).astype(int)
    return {'macro_f1': f1_score(y, pred, average='macro'), 'auc': roc_auc_score(y, prob),
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'sensitivity_LVOT': recall_score(y, pred, pos_label=0), 'sensitivity_RVOT': recall_score(y, pred, pos_label=1)}


def run():
    OUT.mkdir(parents=True, exist_ok=True); p = protocol(); X, table, _ = data(RUN)
    ref = pd.concat([pd.read_csv(RUN / f'outer_{o}/test_predictions.csv', dtype={'hospital_id': str}) for o in range(1, 6)]).set_index('hospital_id').sort_index()
    wp = window_probabilities(p, X, table); ids = ref.index.tolist(); y = ref.true_label.to_numpy()
    full = np.array([wp[h].mean(1).mean() for h in ids])
    delta = float(np.abs(full - ref.cnn_probability_RVOT.to_numpy()).max())
    if delta > 1e-5:
        raise RuntimeError(f'Window probabilities do not reproduce stored outer predictions (max delta {delta})')
    n = np.array([wp[h].shape[1] for h in ids])
    rows, cons = [{'condition': 'all', 'k': int(n.max()), **scores(y, full), 'draws': 1, 'patients_using_all_windows': len(ids)}], []
    rng = np.random.default_rng(SEED)
    for k in KS:
        first = np.array([wp[h][:, :k].mean(1).mean() for h in ids])
        rows.append({'condition': 'first', 'k': k, **scores(y, first), 'draws': 1, 'patients_using_all_windows': int((n <= k).sum())})
        draws = []
        for _ in range(DRAWS):
            draws.append(np.array([wp[h][:, rng.choice(wp[h].shape[1], k, replace=False)].mean(1).mean() if wp[h].shape[1] > k else full[i]
                                   for i, h in enumerate(ids)]))
        draws = np.stack(draws); per = pd.DataFrame([scores(y, d) for d in draws])
        rows.append({'condition': 'random', 'k': k, **per.mean().to_dict(), **{f'{c}_p2_5': per[c].quantile(.025) for c in per},
                     **{f'{c}_p97_5': per[c].quantile(.975) for c in per}, 'draws': DRAWS, 'patients_using_all_windows': int((n <= k).sum())})
        agree = ((draws > .5) == (full > .5)).mean(0)
        cons.append({'k': k, 'mean_class_agreement_with_all': agree.mean(), 'patients_always_same_class': int((agree == 1).sum()),
                     'patients_flip_in_any_draw': int((agree < 1).sum()), 'mean_abs_probability_change': np.abs(draws - full).mean(),
                     'lvot_mean_class_agreement': agree[y == 0].mean(), 'rvot_mean_class_agreement': agree[y == 1].mean()})
    pd.DataFrame(rows).to_csv(OUT / 'window_count_metrics.csv', index=False)
    pd.DataFrame(cons).to_csv(OUT / 'window_count_consistency.csv', index=False)
    pd.DataFrame({'hospital_id': ids, 'windows': n, 'true_label': y}).to_csv(OUT / 'windows_per_patient.csv', index=False)
    write_json(OUT / 'complete.json', {'source_run': str(RUN.relative_to(ROOT)), 'reproduction_max_abs_delta': delta, 'draws': DRAWS,
                                      'seed': SEED, 'patients': len(ids), 'windows_min': int(n.min()), 'windows_median': float(np.median(n)),
                                      'windows_max': int(n.max()), 'training_bag_windows': p['training']['windows_per_patient_bag'],
                                      'threshold': .5, 'retraining': False})
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows)[['condition', 'k', 'macro_f1', 'auc', 'balanced_accuracy', 'sensitivity_LVOT', 'patients_using_all_windows']].round(3).to_string(index=False))
    print(pd.DataFrame(cons).round(3).to_string(index=False)); print('windows per patient', n.min(), np.median(n), n.max(), 'delta', delta)


if __name__ == '__main__':
    run()
