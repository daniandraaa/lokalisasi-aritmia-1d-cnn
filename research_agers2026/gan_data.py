"""Follow-up GAN conditioning and augmentation; never guess missing fine labels."""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from research_v4.data import PatientBags


def conditions(patients, config):
    labels = []
    for row in patients.itertuples():
        if row.LeftRight == 'Left':
            labels.append(0)
        elif row.LeftRight == 'Right' and pd.isna(row.Sublocation):
            labels.append(-1)
        elif row.LeftRight == 'Right' and row.Sublocation in config['cusp']:
            labels.append(1)
        elif row.LeftRight == 'Right' and row.Sublocation in config['other']:
            labels.append(2)
        else:
            raise ValueError(f'Unexpected source label: {row.hospital_id}')
    return dict(zip(patients.hospital_id, labels))


def scope_plan(train, blocked, mapping, outer, inner, config):
    train, blocked = sorted(train), sorted(blocked)
    if len(set(train)) != len(train) or set(train) & set(blocked):
        raise ValueError('GAN training scope overlaps blocked patients')
    eligible = [h for h in train if mapping[h] >= 0]
    labels = [mapping[h] for h in eligible]
    seed = config['seed'] + 100 * outer + 1000 * inner
    fit, reference = train_test_split(eligible, test_size=config['reference_fraction'],
        stratify=labels, random_state=config['reference_split_seed'] + 100 * outer + 1000 * inner)
    result = {'outer': outer, 'inner': inner, 'seed': seed,
              'classifier_training_ids': train, 'blocked_ids': blocked,
              'gan_fit_ids': sorted(fit), 'gan_reference_ids': sorted(reference),
              'ineligible_missing_fine_RVOT_ids': sorted(set(train) - set(eligible))}
    validate_scope(result, mapping)
    return result


def validate_scope(scope, mapping):
    fit, reference = set(scope['gan_fit_ids']), set(scope['gan_reference_ids'])
    train, blocked = set(scope['classifier_training_ids']), set(scope['blocked_ids'])
    excluded = set(scope['ineligible_missing_fine_RVOT_ids'])
    if fit & reference or (fit | reference) & blocked or fit | reference | excluded != train:
        raise ValueError('Invalid GAN patient partition')
    if excluded & (fit | reference) or any(mapping[h] != -1 for h in excluded):
        raise ValueError('Invalid GAN-only exclusion')
    for ids in [fit, reference]:
        if {mapping[h] for h in ids} != {0, 1, 2}:
            raise ValueError('Each GAN fit/reference must have all three conditions')


class BinaryGanBags(PatientBags):
    """Independent augmentation RNG preserves baseline real-window sampling."""
    def __init__(self, X, table, ids, scaler, synthetic, labels, size, seed):
        super().__init__(X, table, ids, scaler, size, seed + 10000)
        labels = np.asarray(labels)
        if len(labels) != len(synthetic) or set(labels.tolist()) != {0, 1, 2}:
            raise ValueError('Synthetic pool must have three complete conditions')
        if synthetic.shape[1:] != X.shape[1:]:
            raise ValueError('Synthetic shape mismatch')
        self.synthetic, self.size = synthetic, size
        self.groups = {0: np.flatnonzero(labels == 0), 1: np.flatnonzero(labels != 0)}
        self.augmentation_generator = torch.Generator().manual_seed(seed + 40000)
        self.replacements = 0

    def __getitem__(self, item):
        value, label, hid = super().__getitem__(item)
        if len(value) == self.size:
            slot = int(torch.randint(self.size, (), generator=self.augmentation_generator))
            group = self.groups[label]
            index = int(group[int(torch.randint(len(group), (), generator=self.augmentation_generator))])
            fake = (np.array(self.synthetic[index], dtype=np.float32, copy=True) - self.mean) / self.scale
            if not np.isfinite(fake).all():
                raise ValueError('Nonfinite synthetic window')
            value[slot] = torch.from_numpy(fake)
            self.replacements += 1
        return value, label, hid
